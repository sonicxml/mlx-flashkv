"""Versioned, 16-KiB-aligned snapshots with shared MLX slab backing storage.

All backing storage is preserved, including ring physical order and spare rows.
Payload SHA hashes tensor bytes in manifest order (alignment padding excluded).
F_NOCACHE is mandatory on both paths; there is no implicit warm-read fallback.
"""

import hashlib
import json
import os
import struct
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from bench.io_utils import F_FULLFSYNC, _set_nocache
from inkling_kv.cache import GlobalKVCache, GlobalQuantizedKVCache, SlidingRingKVCache
from inkling_kv.slab_io import ReadConfig, read_slab, reader_pool

ALIGN = 16384
HEADER_SIZE = 1024 * 1024
MAGIC = b"INKKV001"


class SnapshotError(ValueError):
    """Invalid or incompatible snapshot."""


class SnapshotMismatchError(SnapshotError):
    """Snapshot identity does not match the requested session."""


class SnapshotIntegrityError(SnapshotError):
    """Malformed, truncated or corrupted snapshot."""


def _align(n):
    return (n + ALIGN - 1) // ALIGN * ALIGN


def _bytes(a):
    mx.eval(a)
    if a.dtype == mx.bfloat16:
        a = a.view(mx.uint16)
    return memoryview(np.ascontiguousarray(np.array(a, copy=False))).cast("B")


def _write(f, data):
    view = memoryview(data)
    while view:
        n = f.write(view)
        if not n:
            raise OSError("short snapshot write")
        view = view[n:]


def save(path, cache, last, identity):
    """Atomically save complete single-sequence state with uncached I/O."""
    t0 = time.perf_counter()
    arrays = {"pending_token": last}
    visits = []
    for i, cl in enumerate(cache):
        kv, conv = cl.caches
        visit = {
            "kind": type(kv).__name__,
            "offset": kv.offset,
            "capacity": getattr(kv, "capacity", None),
            "window": getattr(kv, "window", None),
            "end": getattr(kv, "_end", None),
            "written": getattr(kv, "_written", None),
            "conv": [a is not None for a in conv.cache],
        }
        visits.append(visit)
        for name in ("keys", "values"):
            value = getattr(kv, name)
            for j, a in enumerate(value if isinstance(value, tuple) else (value,)):
                if a is not None:
                    arrays[f"{i}/{name}/{j}"] = a
        for j, a in enumerate(conv.cache):
            if a is not None:
                arrays[f"{i}/conv/{j}"] = a
    header = {"version": 1, **identity, "offset": cache[0].caches[0].offset, "visits": visits}
    manifest = []
    payload = hashlib.sha256()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    try:
        with open(temp, "w+b", buffering=0) as f:
            _set_nocache(f.fileno())
            f.seek(HEADER_SIZE)
            for name, a in arrays.items():
                raw = _bytes(a)
                pos = _align(f.tell())
                _write(f, bytes(pos - f.tell()))
                _write(f, raw)
                manifest.append(
                    {
                        "name": name,
                        "dtype": str(a.dtype).removeprefix("mlx.core."),
                        "shape": list(a.shape),
                        "byte_offset": pos,
                        "byte_length": len(raw),
                        "sha256": hashlib.sha256(raw).hexdigest(),
                    }
                )
                payload.update(raw)
                del raw
            header.update(tensors=manifest, payload_sha256=payload.hexdigest(), file_size=f.tell())
            encoded = json.dumps(header, sort_keys=True).encode()
            if len(encoded) + 16 > HEADER_SIZE:
                raise SnapshotError("snapshot header exceeds reserved region")
            f.seek(0)
            _write(f, MAGIC + struct.pack("<Q", len(encoded)) + encoded)
            f.flush()
            import fcntl

            fcntl.fcntl(f.fileno(), F_FULLFSYNC)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)
    return _stats(header, time.perf_counter() - t0)


def _stats(header, seconds):
    return {
        "seconds": seconds,
        "bytes": header["file_size"],
        "file_gib": header["file_size"] / 1024**3,
        "gbps": header["file_size"] / seconds / 1e9,
        "payload_sha256": header["payload_sha256"],
        "io_mode": "cold_f_nocache",
    }


def load(path, identity, *, verify=True, config=None):
    """Restore state; validate identity/layout and optionally both v1 SHA checks."""
    from mlx_vlm.models.cache import ArraysCache, CacheList

    t0 = time.perf_counter()
    config = config or ReadConfig()
    phases = dict(
        open_and_header_s=0.0,
        raw_read_s=0.0,
        verify_s=0.0,
        mlx_convert_s=0.0,
        tensor_sha256_s=0.0,
        read_verify_wall_s=0.0,
    )
    try:
        with open(path, "rb", buffering=0) as f, reader_pool(config) as pool:
            _set_nocache(f.fileno())
            prefix = f.read(16)
            if len(prefix) != 16 or prefix[:8] != MAGIC:
                raise SnapshotIntegrityError("invalid snapshot magic or truncated prefix")
            length = struct.unpack("<Q", prefix[8:])[0]
            if length > HEADER_SIZE - 16:
                raise SnapshotIntegrityError("invalid header length")
            header = json.loads(f.read(length))
            if header["version"] != 1:
                raise SnapshotMismatchError("unsupported snapshot version")
            for key, value in identity.items():
                if header.get(key) != value:
                    raise SnapshotMismatchError(f"snapshot {key} mismatch")
            if os.fstat(f.fileno()).st_size != header["file_size"]:
                raise SnapshotIntegrityError("truncated snapshot or trailing bytes")
            phases["open_and_header_s"] = time.perf_counter() - t0
            arrays = {}
            payload = hashlib.sha256() if verify else None
            end = HEADER_SIZE
            for item in header["tensors"]:
                pos, size = item["byte_offset"], item["byte_length"]
                dtype = getattr(mx, item["dtype"])
                npdtype = np.uint16 if dtype == mx.bfloat16 else np.dtype(item["dtype"])
                if (
                    pos % ALIGN
                    or pos < end
                    or size != np.prod(item["shape"]) * np.dtype(npdtype).itemsize
                    or pos + size > header["file_size"]
                    or item["name"] in arrays
                ):
                    raise SnapshotIntegrityError("invalid tensor manifest")
                try:
                    raw, timings = read_slab(
                        f.fileno(),
                        pos,
                        size,
                        config,
                        pool,
                        payload=payload,
                        expected=item["sha256"],
                    )
                except (EOFError, ValueError) as e:
                    raise SnapshotIntegrityError(f"{e}: {item['name']}") from e
                for key, value in timings.items():
                    phases[key] += value
                phase_start = time.perf_counter()
                # DLPack owns the NumPy view and anonymous mapping for the MLX
                # array's lifetime. No explicit close while it is exported.
                np_array = np.frombuffer(
                    raw, dtype=npdtype, count=size // np.dtype(npdtype).itemsize
                )
                a = (
                    mx.asarray(np_array.reshape(item["shape"]), copy=False)
                    if size
                    else mx.array(np_array.reshape(item["shape"]))
                )
                if dtype == mx.bfloat16:
                    a = a.view(mx.bfloat16)
                mx.eval(a)
                phases["mlx_convert_s"] += time.perf_counter() - phase_start
                arrays[item["name"]] = a
                end = pos + size
                del np_array, raw
            if payload is not None and payload.hexdigest() != header["payload_sha256"]:
                raise SnapshotIntegrityError("payload SHA-256 mismatch")
        cache = []
        for i, visit in enumerate(header["visits"]):
            kind = visit["kind"]
            if kind == "SlidingRingKVCache":
                kv = SlidingRingKVCache(visit["window"])
            elif kind == "GlobalKVCache":
                kv = GlobalKVCache(visit["capacity"])
            elif kind == "GlobalQuantizedKVCache":
                kv = GlobalQuantizedKVCache(visit["capacity"], header["kv_group_size"])
            else:
                raise SnapshotIntegrityError(f"unknown cache kind {kind}")
            for name in ("keys", "values"):
                parts = [
                    arrays[f"{i}/{name}/{j}"]
                    for j in range(3 if kind == "GlobalQuantizedKVCache" else 1)
                ]
                setattr(kv, name, tuple(parts) if len(parts) == 3 else parts[0])
            kv.offset = visit["offset"]
            if isinstance(kv, (SlidingRingKVCache, GlobalKVCache)):
                kv._end, kv._written = visit["end"], visit["written"]
            conv = ArraysCache(len(visit["conv"]))
            conv.cache = [
                arrays[f"{i}/conv/{j}"] if present else None
                for j, present in enumerate(visit["conv"])
            ]
            cache.append(CacheList(kv, conv))
        stats = _stats(header, time.perf_counter() - t0)
        phases["total_load_s"] = stats["seconds"]
        payload_bytes = sum(item["byte_length"] for item in header["tensors"])
        stats.update(
            phases=phases,
            payload_bytes=payload_bytes,
            verified=verify,
            read_config={"threads": config.threads, "chunk_bytes": config.chunk_bytes},
            conversion_mode="dlpack_zero_copy",
        )
        stats["phase_bytes"] = {key: payload_bytes for key in phases}
        stats["phase_bytes"]["open_and_header_s"] = length + 16
        stats["phase_bytes"]["total_load_s"] = header["file_size"]
        stats["phase_gbps"] = {
            key: stats["phase_bytes"][key] / seconds / 1e9 if seconds else None
            for key, seconds in phases.items()
        }
        return cache, arrays["pending_token"], stats
    except SnapshotError:
        raise
    except (KeyError, TypeError, AttributeError, ValueError, struct.error) as e:
        raise SnapshotIntegrityError(f"malformed snapshot: {e}") from e
