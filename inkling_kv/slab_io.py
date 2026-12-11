"""Generic aligned tensor-slab reads; no model or MLX dependencies."""

import contextlib
import fcntl
import hashlib
import mmap
import os
import time
from collections.abc import Generator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

PAGE_ALIGNMENT = 16384
F_NOCACHE = 48  # macOS <sys/fcntl.h>
F_FULLFSYNC = 51


def set_nocache(fd: int) -> None:
    fcntl.fcntl(fd, F_NOCACHE, 1)


@dataclass(frozen=True)
class ReadConfig:
    threads: int = 4
    chunk_bytes: int = 4 * 1024 * 1024

    def __post_init__(self):
        if self.threads < 1 or self.chunk_bytes < PAGE_ALIGNMENT:
            raise ValueError("positive threads and chunk_bytes >= 16384 required")
        if self.chunk_bytes % PAGE_ALIGNMENT:
            raise ValueError("chunk_bytes must be a multiple of 16384")


def _pread_into(fd: int, slab: memoryview, start: int, stop: int, offset: int) -> float:
    view = slab[start:stop]
    done = 0
    try:
        while done < len(view):
            try:
                with view[done:] as remaining:
                    n = os.preadv(fd, [remaining], offset + done)
            except InterruptedError:
                continue
            if not n:
                raise EOFError("truncated tensor")
            done += n
        return time.perf_counter()
    finally:
        view.release()


def read_slab(
    fd: int,
    offset: int,
    size: int,
    config: ReadConfig,
    executor: tuple[ThreadPoolExecutor, ThreadPoolExecutor],
    *,
    payload=None,
    expected: str | None = None,
) -> tuple[mmap.mmap, dict[str, float]]:
    """Read one slab into page-aligned storage, hashing in manifest order.

    Outstanding reads write disjoint ranges. The caller hashes completed ranges
    while later reads are in flight. Standard v1 SHA-256 remains unchanged.
    Returns an owned mmap; close it after use or transfer its lifetime to a
    shared array through the buffer/DLPack ownership chain.
    raw_read_s is critical-path read completion, verify_s is CPU wall time spent
    hashing; these overlap and must not be added to estimate elapsed time.
    """
    if size < 0 or offset < 0:
        raise ValueError("negative slab size or offset")
    storage = mmap.mmap(
        -1, max((size + PAGE_ALIGNMENT - 1) // PAGE_ALIGNMENT * PAGE_ALIGNMENT, PAGE_ALIGNMENT)
    )
    view = memoryview(storage)[:size]
    started = time.perf_counter()
    futures = []
    verify_s = 0.0
    read_end = started

    def tensor_digest():
        h = hashlib.sha256()
        elapsed = 0.0
        for start, stop, future in futures:
            future.result()
            t = time.perf_counter()
            with view[start:stop] as chunk:
                h.update(chunk)
            elapsed += time.perf_counter() - t
        return h.hexdigest(), elapsed

    digest_future = None
    try:
        for start in range(0, size, config.chunk_bytes):
            stop = min(start + config.chunk_bytes, size)
            futures.append(
                (
                    start,
                    stop,
                    executor[0].submit(_pread_into, fd, view, start, stop, offset + start),
                )
            )
        if payload is not None:
            digest_future = executor[1].submit(tensor_digest)
        for start, stop, future in futures:
            read_end = max(read_end, future.result())
            if payload is not None:
                t = time.perf_counter()
                with view[start:stop] as chunk:
                    payload.update(chunk)
                verify_s += time.perf_counter() - t
        tensor_sha256_s = 0.0
        if digest_future is not None:
            t = time.perf_counter()
            digest, tensor_sha256_s = digest_future.result()
            verify_s += time.perf_counter() - t
            if digest != expected:
                raise ValueError("corrupted tensor")
    except BaseException:
        # Finish writers before releasing their buffers, including on corruption.
        for _, _, future in futures:
            with contextlib.suppress(Exception):
                future.result()
        if digest_future is not None:
            with contextlib.suppress(Exception):
                digest_future.result()
        view.release()
        storage.close()
        raise
    view.release()
    return storage, {
        "raw_read_s": read_end - started,
        "verify_s": verify_s,
        "tensor_sha256_s": tensor_sha256_s,
        "read_verify_wall_s": time.perf_counter() - started,
    }


@contextlib.contextmanager
def reader_pool(config: ReadConfig) -> Generator[tuple[ThreadPoolExecutor, ThreadPoolExecutor]]:
    # A separate hasher can consume the first completed chunk immediately,
    # instead of sitting behind the rest of the slab's queued read tasks.
    with (
        ThreadPoolExecutor(max_workers=config.threads) as reads,
        ThreadPoolExecutor(max_workers=1) as hashes,
    ):
        yield reads, hashes
