"""Generated sequences checked against a chronological Python reference."""

import os
import tempfile
import unittest
from unittest.mock import patch

import mlx.core as mx
from hypothesis import given, settings
from hypothesis import strategies as st

from bench.io_utils import read_uncached, write_uncached
from inkling_kv import GlobalKVCache, GlobalQuantizedKVCache, SlidingRingKVCache
from inkling_kv.slab_io import PAGE_ALIGNMENT, ReadConfig, read_slab, reader_pool
from tests.test_decode import adapter


def block(start: int, length: int) -> mx.array:
    return mx.arange(start, start + length).astype(mx.float32).reshape(1, 1, length, 1)


class CacheProperties(unittest.TestCase):
    @given(st.integers(1, 24), st.lists(st.integers(1, 50), min_size=1, max_size=24))
    @settings(deadline=None)
    def test_ring_history(self, width, lengths):
        ring = SlidingRingKVCache(width)
        history = []
        for n in lengths:
            x = block(len(history), n)
            k, v = ring.update_and_fetch(x, -x)
            history.extend(range(len(history), len(history) + n))
            want = history[-(width + n - 1) :]
            self.assertEqual(k.flatten().tolist(), want)
            self.assertEqual(v.flatten().tolist(), [-i for i in want])
            self.assertEqual(ring.state[0].flatten().tolist(), history[-width:])
            self.assertEqual(ring.offset, len(history))

    @given(st.lists(st.integers(-12, 12), min_size=1, max_size=30))
    @settings(deadline=None)
    def test_global_trim_and_sink(self, ops):
        cache = GlobalKVCache(360)
        history = []
        for i, n in enumerate(ops):
            if n <= 0:
                self.assertEqual(cache.trim(-n), min(-n, len(history)))
                history = history[: max(0, len(history) + n)]
            else:
                x = block(i * 12 + 1, n)
                cache.update_and_fetch(x, -x)
                history.extend(range(i * 12 + 1, i * 12 + 1 + n))
            self.assertEqual(cache.offset, len(history))
            if cache.keys is not None:
                k, v = cache.with_sink(len(history))
                self.assertEqual(k.flatten().tolist(), [*history, 0])
                self.assertEqual(v.flatten().tolist(), [*(-x for x in history), 0])

    @given(st.sampled_from([32, 64, 128]), st.integers(1, 31), st.integers(1, 8))
    def test_invalid_group_does_not_mutate(self, group, tail, n):
        cache = GlobalQuantizedKVCache(10, group)
        x = mx.ones((1, 1, 1, group), mx.bfloat16)
        cache.update_and_fetch(x, x)
        assert cache.keys is not None and cache.values is not None
        before = [a[:] for a in (*cache.keys, *cache.values)]
        bad = mx.ones((1, 1, n, group + tail), mx.bfloat16)
        with self.assertRaises(ValueError):
            cache.update_and_fetch(bad, bad)
        self.assertEqual(cache.offset, 1)
        for a, b in zip(before, (*cache.keys, *cache.values), strict=True):
            self.assertTrue(mx.array_equal(a, b).item())

    @given(st.booleans(), st.integers(1, 10), st.integers(1, 10))
    @settings(deadline=None)
    def test_decode_offset(self, packed, eos, n):
        a = adapter(packed)
        a.eos_ids = {eos}
        decoded = a.decode(n)
        end = min(n, eos)
        self.assertEqual(decoded["tokens"], list(range(1, end + 1)))
        self.assertEqual(a._last.item(), end)
        self.assertTrue(all(cl.caches[0].offset == end for cl in a.cache))


class IOProperties(unittest.TestCase):
    @given(st.integers(0, 3), st.integers(-1, 1), st.integers(1, 4))
    @settings(deadline=None, max_examples=20)
    def test_pread_failure_closes_mapping(self, pages, tail, threads):
        import mmap

        size = max(1, pages * PAGE_ALIGNMENT + tail)
        config = ReadConfig(threads, PAGE_ALIGNMENT)
        with tempfile.TemporaryDirectory() as root:
            path = os.path.join(root, "input")
            write_uncached(path, bytes(size))
            self.assertEqual(len(read_uncached(path)[0]), size)
            mapping = mmap.mmap(-1, size)
            with (
                open(path, "rb") as f,
                reader_pool(config) as pool,
                patch("inkling_kv.slab_io.mmap.mmap", return_value=mapping),
                patch("os.preadv", side_effect=OSError("device error")),
                self.assertRaisesRegex(OSError, "device error"),
            ):
                read_slab(f.fileno(), 0, size, config, pool)
            self.assertTrue(mapping.closed)
