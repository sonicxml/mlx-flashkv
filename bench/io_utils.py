"""Uncached file I/O (macOS F_NOCACHE) and deterministic hashing helpers.

Phase 3 uses these to measure *true* cold-SSD KV reload: with F_NOCACHE set,
reads bypass the unified buffer cache, so a freshly written 17 GB file is not
silently served from RAM.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import time
from collections.abc import Iterable, Sequence
from pathlib import Path

F_NOCACHE = 48  # <sys/fcntl.h> on macOS
F_FULLFSYNC = 51
DEFAULT_BLOCK = 64 * 1024 * 1024  # 64 MiB


def _set_nocache(fd: int) -> None:
    fcntl.fcntl(fd, F_NOCACHE, 1)


def write_uncached(
    path: str | Path, data: bytes | memoryview, block: int = DEFAULT_BLOCK, fsync: bool = True
) -> dict:
    """Write bytes with F_NOCACHE; returns {bytes, seconds, gbps}."""
    if block <= 0:
        raise ValueError("positive block size required")
    mv = memoryview(data).cast("B")
    t0 = time.perf_counter()
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    try:
        _set_nocache(fd)
        off = 0
        while off < len(mv):
            n = os.write(fd, mv[off : off + block])
            if not n:
                raise OSError("short write")
            off += n
        if fsync:
            try:
                fcntl.fcntl(fd, F_FULLFSYNC)
            except OSError:
                os.fsync(fd)
    finally:
        os.close(fd)
    dt = time.perf_counter() - t0
    return {"bytes": len(mv), "seconds": dt, "gbps": len(mv) / dt / 1e9 if dt else None}


def read_uncached(
    path: str | Path, block: int = DEFAULT_BLOCK, into: bytearray | None = None
) -> tuple[bytearray, dict]:
    """Read a whole file with F_NOCACHE into a bytearray (or `into`)."""
    if block <= 0:
        raise ValueError("positive block size required")
    t0 = time.perf_counter()
    fd = os.open(path, os.O_RDONLY)
    try:
        _set_nocache(fd)
        size = os.fstat(fd).st_size
        buf = into if into is not None else bytearray(size)
        if len(buf) < size:
            raise ValueError("destination too small")
        mv = memoryview(buf)
        off = 0
        while off < size:
            n = os.readv(fd, [mv[off : min(off + block, size)]])
            if n == 0:
                raise EOFError("truncated file")
            off += n
    finally:
        os.close(fd)
    dt = time.perf_counter() - t0
    return buf, {"bytes": size, "seconds": dt, "gbps": size / dt / 1e9 if dt else None}


# ---------------------------------------------------------------- hashing
def sha256_tokens(tokens: Sequence[int]) -> str:
    """Hash token IDs as little-endian int32 — stable across runs/machines."""
    h = hashlib.sha256()
    for t in tokens:
        h.update(int(t).to_bytes(4, "little", signed=True))
    return h.hexdigest()


def sha256_array(a) -> str:
    """Byte-exact hash of an mx.array (bf16 viewed as uint16) incl. shape/dtype."""
    import mlx.core as mx
    import numpy as np

    mx.eval(a)
    dtype = str(a.dtype)
    if a.dtype == mx.bfloat16:
        a = a.view(mx.uint16)
    arr = np.ascontiguousarray(np.array(a, copy=False))
    h = hashlib.sha256()
    h.update(json.dumps({"shape": list(arr.shape), "dtype": dtype}).encode())
    h.update(arr.tobytes())
    return h.hexdigest()


def sha256_arrays(arrays: Iterable) -> str:
    h = hashlib.sha256()
    for a in arrays:
        h.update(sha256_array(a).encode())
    return h.hexdigest()


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()
