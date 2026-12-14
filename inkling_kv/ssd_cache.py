"""Versioned, 16-KiB-aligned snapshots with shared MLX slab backing storage.

All backing storage is preserved, including ring physical order and spare rows.
Payload SHA hashes tensor bytes in manifest order (alignment padding excluded).
F_NOCACHE is mandatory on both paths; there is no implicit warm-read fallback.
"""

import hashlib
import json
import math
import os
import re
import struct
import tempfile
import time
from pathlib import Path
from typing import TypedDict

import mlx.core as mx
import numpy as np

from inkling_kv.cache import GlobalKVCache, GlobalQuantizedKVCache, SlidingRingKVCache
from inkling_kv.slab_io import F_FULLFSYNC, PAGE_ALIGNMENT, ReadConfig, read_slab, reader_pool
from inkling_kv.slab_io import set_nocache as _set_nocache

ALIGN = PAGE_ALIGNMENT
HEADER_SIZE = 1024 * 1024
MAGIC = b"INKKV001"
FIT_MAGIC = b"INKKVF01"
SAMPLED_FIT_MAGIC = b"INKKVQ01"
SAMPLED_MAGIC = b"INKKVS01"  # Older readers must reject approximate KV.


class TensorEntry(TypedDict):
    name: str
    dtype: str
    shape: list[int]
    byte_offset: int
    byte_length: int
    sha256: str


class SnapshotError(ValueError):
    """Invalid or incompatible snapshot."""


class SnapshotMismatchError(SnapshotError):
    """Snapshot identity does not match the requested session."""


class SnapshotIntegrityError(SnapshotError):
    """Malformed, truncated or corrupted snapshot."""


def _align(n: int) -> int:
    return (n + ALIGN - 1) // ALIGN * ALIGN


def _bytes(a: mx.array) -> memoryview:
    mx.eval(a)
    if a.dtype == mx.bfloat16:
        a = a.view(mx.uint16)
    return memoryview(np.ascontiguousarray(np.array(a, copy=False)).reshape(-1)).cast("B")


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
        if isinstance(kv, GlobalQuantizedKVCache) and kv.bits != kv.value_bits:
            raise SnapshotMismatchError("asymmetric KV is in-memory only")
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
    manifest: list[TensorEntry] = []
    payload = hashlib.sha256()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=path.parent, prefix=path.name + ".", suffix=".tmp", buffering=0, delete=False
        ) as f:
            temp = Path(f.name)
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
            _validate_manifest(header)
            encoded = json.dumps(header, sort_keys=True).encode()
            if len(encoded) + 16 > HEADER_SIZE:
                raise SnapshotError("snapshot header exceeds reserved region")
            f.seek(0)
            magic = SAMPLED_MAGIC if "sampled_policy" in identity else MAGIC
            if "kv_fit" in identity:
                magic = SAMPLED_FIT_MAGIC if "sampled_policy" in identity else FIT_MAGIC
            _write(f, magic + struct.pack("<Q", len(encoded)) + encoded)
            f.flush()
            import fcntl

            fcntl.fcntl(f.fileno(), F_FULLFSYNC)
        os.replace(temp, path)
    finally:
        if temp is not None:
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


_FLOATS = {"float16", "float32", "bfloat16"}
_DTYPES = _FLOATS | {
    "bool",
    "int8",
    "int16",
    "int32",
    "int64",
    "uint8",
    "uint16",
    "uint32",
    "uint64",
    "complex64",
}


def _integer(n, minimum=0) -> bool:
    return type(n) is int and minimum <= n <= 2**63 - 1


def _validate_manifest(header: dict) -> None:
    """Check every extent and cache relationship before allocating a slab."""
    end = HEADER_SIZE
    tensors: dict[str, tuple[list[int], str]] = {}
    for item in header["tensors"]:
        pos, size = item["byte_offset"], item["byte_length"]
        shape, dtype, name = item["shape"], item["dtype"], item["name"]
        if (
            dtype not in _DTYPES
            or not isinstance(shape, list)
            or not all(_integer(d) and d < 2**31 for d in shape)
            or not _integer(pos)
            or not _integer(size)
            or pos % ALIGN
            or pos < end
            or size
            != math.prod(shape) * np.dtype("uint16" if dtype == "bfloat16" else dtype).itemsize
            or pos + size > header["file_size"]
            or name in tensors
            or not re.fullmatch("[0-9a-f]{64}", item["sha256"])
        ):
            raise SnapshotIntegrityError(f"invalid tensor manifest: {name}")
        tensors[name] = (shape, dtype)
        end = pos + size
    if end != header["file_size"] or not re.fullmatch("[0-9a-f]{64}", header["payload_sha256"]):
        raise SnapshotIntegrityError("invalid payload manifest or trailing bytes")
    shape, dtype = tensors.pop("pending_token")
    if shape != [1] or dtype not in {"int32", "uint32", "int64", "uint64"}:
        raise SnapshotIntegrityError("invalid pending token")
    visits = header["visits"]
    if (
        not _integer(header["offset"], 1)
        or len(visits) != 48
        or sum(v["kind"] == "SlidingRingKVCache" for v in visits) != 40
    ):
        raise SnapshotIntegrityError("expected 40 sliding and 8 global visits")
    bits = header["kv_bits"]
    group = header["kv_group_size"]
    if "kv_fit" in header and (header["kv_fit"] != "affine-ls3-v1" or (bits, group) != (4, 32)):
        raise SnapshotIntegrityError("invalid affine fit policy")
    if bits is not None and (
        type(bits) is not int
        or bits not in (4, 8)
        or group not in (32, 64, 128)
        or type(group) is not int
    ):
        raise SnapshotIntegrityError("invalid quantization settings")
    for i, v in enumerate(visits):
        sliding = v["kind"] == "SlidingRingKVCache"
        packed = not sliding and bits is not None
        rows = v["window"] if sliding else v["capacity"]
        offset = v["offset"]
        if (
            not _integer(offset, 1)
            or offset != header["offset"]
            or not _integer(rows, 1)
            or not isinstance(v["conv"], list)
            or len(v["conv"]) != 4
            or any(type(p) is not bool for p in v["conv"])
        ):
            raise SnapshotIntegrityError(f"invalid visit metadata at {i}")
        if sliding:
            if any(type(v[k]) is not int or v[k] != 0 for k in ("end", "written")):
                raise SnapshotIntegrityError(f"invalid ring position at {i}")
        elif (
            rows < offset
            or v["kind"] != ("GlobalQuantizedKVCache" if packed else "GlobalKVCache")
            or (
                not packed
                and (
                    not _integer(v["end"])
                    or not _integer(v["written"])
                    or v["end"] != offset
                    or not offset <= v["written"] <= rows
                )
            )
        ):
            raise SnapshotIntegrityError(f"invalid global state at {i}")
        shape, dtype = tensors[f"{i}/keys/0"]
        if (
            len(shape) != 4
            or shape[0] != 1
            or min(shape) <= 0
            or shape[2] != rows + int(not packed and not sliding)
            or (dtype != "uint32" if packed else dtype not in _FLOATS)
        ):
            raise SnapshotIntegrityError(f"invalid KV layout at {i}")
        parts = [(shape, dtype)]
        if packed:
            dim = shape[-1] * (32 // bits)
            scale = tensors[f"{i}/keys/1"][1]
            if dim % group or scale not in _FLOATS:
                raise SnapshotIntegrityError(f"invalid quantized KV at {i}")
            parts.extend([([*shape[:3], dim // group], scale)] * 2)
        for name in ("keys", "values"):
            for j, part in enumerate(parts):
                if tensors.pop(f"{i}/{name}/{j}") != part:
                    raise SnapshotIntegrityError(f"inconsistent {name} at {i}")
        for j, present in enumerate(v["conv"]):
            if present:
                tensors.pop(f"{i}/conv/{j}")
    if tensors:
        raise SnapshotIntegrityError("unexpected tensors in manifest")


def read_header(f, identity: dict | None = None) -> tuple[dict, int]:
    """Read and validate the bounded v1 header of an open snapshot."""
    try:
        prefix = f.read(16)
        if len(prefix) != 16 or prefix[:8] not in (
            MAGIC,
            SAMPLED_MAGIC,
            FIT_MAGIC,
            SAMPLED_FIT_MAGIC,
        ):
            raise SnapshotIntegrityError("invalid snapshot magic or truncated prefix")
        length = struct.unpack("<Q", prefix[8:])[0]
        if length > HEADER_SIZE - 16:
            raise SnapshotIntegrityError("invalid header length")
        encoded = f.read(length)
        if len(encoded) != length:
            raise SnapshotIntegrityError("truncated header")
        header = json.loads(encoded)
        if (
            not isinstance(header, dict)
            or not _integer(header["version"])
            or header["version"] != 1
        ):
            raise SnapshotMismatchError("unsupported snapshot version")
        if (prefix[:8] in (FIT_MAGIC, SAMPLED_FIT_MAGIC)) != ("kv_fit" in header):
            raise SnapshotIntegrityError("fit policy disagrees with snapshot magic")
        sampled = prefix[:8] in (SAMPLED_MAGIC, SAMPLED_FIT_MAGIC)
        if sampled != ("sampled_policy" in header):
            raise SnapshotIntegrityError("attention policy disagrees with snapshot magic")
        if identity is not None and sampled != ("sampled_policy" in identity):
            raise SnapshotMismatchError("sampled attention policy mismatch")
        if identity is not None and header.get("kv_fit") != identity.get("kv_fit"):
            raise SnapshotMismatchError("affine fit policy mismatch")
        for key, value in (identity or {}).items():
            if key not in header or header[key] != value:
                raise SnapshotMismatchError(f"snapshot {key} mismatch")
        if not _integer(header["file_size"]) or os.fstat(f.fileno()).st_size != header["file_size"]:
            raise SnapshotIntegrityError("truncated snapshot or trailing bytes")
        _validate_manifest(header)
        return header, length
    except SnapshotError:
        raise
    except (
        KeyError,
        TypeError,
        AttributeError,
        ValueError,
        OverflowError,
        RecursionError,
        struct.error,
    ) as e:
        raise SnapshotIntegrityError(f"malformed snapshot: {e}") from e


def load(
    path: str | Path, identity: dict, *, verify: bool = True, config: ReadConfig | None = None
) -> tuple[list, mx.array, dict]:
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
            header, length = read_header(f, identity)
            phases["open_and_header_s"] = time.perf_counter() - t0
            arrays = {}
            payload = hashlib.sha256() if verify else None
            for item in header["tensors"]:
                pos, size = item["byte_offset"], item["byte_length"]
                dtype = getattr(mx, item["dtype"])
                npdtype = np.uint16 if dtype == mx.bfloat16 else np.dtype(item["dtype"])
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
                kv = GlobalQuantizedKVCache(
                    visit["capacity"],
                    header["kv_group_size"],
                    bits=header["kv_bits"],
                    refine="kv_fit" in header,
                )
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
    except (
        KeyError,
        TypeError,
        AttributeError,
        ValueError,
        OverflowError,
        RecursionError,
        struct.error,
    ) as e:
        raise SnapshotIntegrityError(f"malformed snapshot: {e}") from e
