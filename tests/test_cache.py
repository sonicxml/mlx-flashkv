"""Storage semantics against chronological reference, including ring wraps."""

import unittest

import mlx.core as mx

from inkling_kv import GlobalKVCache, GlobalQuantizedKVCache, SlidingRingKVCache


class CacheTests(unittest.TestCase):
    def test_trim_preserves_zero_sink(self):
        cache = GlobalKVCache(8)
        x = mx.ones((1, 1, 6, 64))
        cache.update_and_fetch(x, x)
        cache.trim(4)
        for _ in range(3):
            cache.update_and_fetch(x[..., :1, :], x[..., :1, :])
            for a in cache.with_sink(cache.offset):
                self.assertEqual(a[..., -1, :].sum().item(), 0)

    def test_bad_quantization_is_transactional(self):
        cache = GlobalQuantizedKVCache(8)
        x = mx.ones((1, 1, 1, 65), mx.bfloat16)
        with self.assertRaises(ValueError):
            cache.update_and_fetch(x, x)
        self.assertEqual(cache.offset, 0)
        self.assertIsNone(cache.keys)
        with self.assertRaises(ValueError):
            GlobalQuantizedKVCache(8, 17)

    def test_shape_checks(self):
        for cache in (GlobalKVCache(8), GlobalQuantizedKVCache(8), SlidingRingKVCache(2)):
            x = mx.ones((1, 2, 2, 64))
            with self.assertRaises(ValueError):
                cache.update_and_fetch(x, x[:, :1])
            cache.update_and_fetch(x, x)
            with self.assertRaises(ValueError):
                cache.update_and_fetch(x[:, :1], x[:, :1])
        with self.assertRaises(ValueError):
            SlidingRingKVCache(0)

    def test_exact_wrap_and_unit_window(self):
        for width in (1, 4):
            cache = SlidingRingKVCache(width)
            for start in (0, width):
                x = mx.arange(start, start + width).reshape(1, 1, width, 1).astype(mx.float32)
                cache.update_and_fetch(x, x)
                self.assertTrue(mx.array_equal(cache.state[0], x).item())
            self.assertFalse(cache.is_trimmable())
            with self.assertRaises(NotImplementedError):
                cache.trim(1)

    def test_constant_group_types(self):
        cache = GlobalQuantizedKVCache(8)
        for v in (0, -2, 1):
            x = mx.full((1, 1, 1, 64), v, mx.bfloat16)
            k, _ = cache.update_and_fetch(x, x)
            self.assertEqual([a.dtype for a in k], [mx.uint32, mx.bfloat16, mx.bfloat16])
            restored = mx.dequantize(*k, group_size=64, bits=8)
            self.assertTrue(mx.array_equal(restored[..., -1:, :], x).item())

    def test_ring_wrap_and_large_blocks(self):
        cache = SlidingRingKVCache(8)
        history = []
        pending = []
        expected = []
        for length in (3, 7, 1, 19, 1, 8, 2):
            rows = list(range(len(history), len(history) + length))
            x = mx.array(rows, mx.bfloat16).reshape(1, 1, length, 1)
            want = history[-7:] + rows
            k, v = cache.update_and_fetch(x, x)
            pending.extend([k, v, *cache.with_sink(len(want))])
            expected.extend([want, want, [*want, 0], [*want, 0]])
            history.extend(rows)
            assert cache.keys is not None
            self.assertEqual(cache.keys.shape[2], 8)
        # Evaluate only after multiple writes to verify lazy read dependencies.
        mx.eval(pending)
        for actual, want in zip(pending, expected, strict=True):
            self.assertEqual(actual.reshape(-1).tolist(), want)
        self.assertEqual(cache.state[0].reshape(-1).tolist(), history[-8:])

    def test_global_capacity_and_zero_sink(self):
        cache = GlobalKVCache(10)
        for length in (3, 6, 1):
            x = mx.ones((1, 2, length, 64), mx.bfloat16)
            k, _ = cache.update_and_fetch(x, x)
            self.assertEqual(k.shape[2], cache.offset)
            assert cache.keys is not None
            self.assertEqual(cache.keys.shape[2], 11)
            self.assertEqual(cache.with_sink(cache.offset)[0][..., -1, :].sum().item(), 0)
        with self.assertRaises(ValueError):
            cache.update_and_fetch(x, x)

    def test_quantized_capacity(self):
        cache = GlobalQuantizedKVCache(10)
        for length in (3, 6, 1):
            x = mx.ones((1, 2, length, 64), mx.bfloat16)
            k, _ = cache.update_and_fetch(x, x)
            self.assertEqual(k[0].shape[2], cache.offset)
            assert cache.keys is not None
            self.assertEqual(cache.keys[0].shape[2], 10)
            restored = mx.dequantize(*k, group_size=64, bits=8)
            self.assertTrue(mx.all(restored == 1).item())
        with self.assertRaises(ValueError):
            cache.update_and_fetch(x, x)


if __name__ == "__main__":
    unittest.main()
