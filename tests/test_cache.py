"""Storage semantics against chronological reference, including ring wraps."""

import unittest

import mlx.core as mx

from inkling_kv import GlobalKVCache, GlobalQuantizedKVCache, SlidingRingKVCache


class CacheTests(unittest.TestCase):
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
