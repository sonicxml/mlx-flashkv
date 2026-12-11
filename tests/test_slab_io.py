"""Short positional reads, aligned allocation, and worker error cleanup."""

import ctypes
import hashlib
import os
import tempfile
import unittest
from unittest.mock import patch

from inkling_kv.slab_io import PAGE_ALIGNMENT, ReadConfig, read_slab, reader_pool


class SlabIOTests(unittest.TestCase):
    def test_short_reads_and_odd_tail(self):
        data = bytes(range(251)) * 137
        config = ReadConfig(2, PAGE_ALIGNMENT)
        with tempfile.TemporaryFile() as f, reader_pool(config) as pool:
            f.write(bytes(PAGE_ALIGNMENT) + data)
            f.flush()
            original = os.preadv

            def short_read(fd, buffers, offset):
                return original(fd, [buffers[0][:777]], offset)

            payload = hashlib.sha256()
            with patch("inkling_kv.slab_io.os.preadv", side_effect=short_read):
                storage, _ = read_slab(
                    f.fileno(),
                    PAGE_ALIGNMENT,
                    len(data),
                    config,
                    pool,
                    payload=payload,
                    expected=hashlib.sha256(data).hexdigest(),
                )
            try:
                address = ctypes.addressof(ctypes.c_char.from_buffer(storage))
                self.assertEqual(address % PAGE_ALIGNMENT, 0)
                self.assertEqual(storage[: len(data)], data)
                self.assertEqual(payload.hexdigest(), hashlib.sha256(data).hexdigest())
            finally:
                storage.close()

    def test_worker_eof_and_corruption_release_buffers(self):
        config = ReadConfig(2, PAGE_ALIGNMENT)
        with tempfile.TemporaryFile() as f, reader_pool(config) as pool:
            f.write(b"abc")
            f.flush()
            with self.assertRaisesRegex(EOFError, "truncated"):
                read_slab(f.fileno(), 0, PAGE_ALIGNMENT + 1, config, pool)
            with self.assertRaisesRegex(ValueError, "corrupted"):
                read_slab(
                    f.fileno(), 0, 3, config, pool, payload=hashlib.sha256(), expected="wrong"
                )

    def test_hash_failure_preserves_error(self):
        config = ReadConfig()

        class Broken:
            def update(self, data):
                raise RuntimeError("hash failed")

        with tempfile.TemporaryFile() as f, reader_pool(config) as pool:
            f.write(b"abc")
            f.flush()
            with self.assertRaisesRegex(RuntimeError, "hash failed"):
                read_slab(f.fileno(), 0, 3, config, pool, payload=Broken())

    def test_interrupt_retry_and_empty(self):
        config = ReadConfig()
        with tempfile.TemporaryFile() as f, reader_pool(config) as pool:
            f.write(b"a")
            f.flush()
            real = os.preadv

            def interrupted(fd, buffers, offset):
                if offset == 0 and not calls:
                    calls.append(1)
                    raise InterruptedError
                return real(fd, buffers, offset)

            calls = []
            with patch("os.preadv", interrupted):
                for size in (0, 1):
                    with read_slab(f.fileno(), 0, size, config, pool)[0] as slab:
                        self.assertEqual(slab[:size], b"a"[:size])
            self.assertEqual(calls, [1])

    def test_hash_worker_error_and_pool_shutdown(self):
        import threading

        workers = []

        class Broken:
            def update(self, data):
                workers.append(threading.current_thread())
                raise RuntimeError("worker failed")

        config = ReadConfig()
        payload = hashlib.sha256()
        with tempfile.TemporaryFile() as f:
            f.write(b"abc")
            f.flush()
            with (
                self.assertRaisesRegex(RuntimeError, "worker failed"),
                reader_pool(config) as pool,
                patch("inkling_kv.slab_io.hashlib.sha256", return_value=Broken()),
            ):
                read_slab(f.fileno(), 0, 3, config, pool, payload=payload)
        self.assertFalse(workers[0].is_alive())
