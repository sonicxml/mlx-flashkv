"""Exercise the real lazy KV and convolution mutations with deterministic logits."""

import unittest
from unittest.mock import patch

import mlx.core as mx
from mlx_vlm.models.cache import ArraysCache, CacheList

from bench.adapters import InklingKVAdapter
from inkling_kv import GlobalKVCache, GlobalQuantizedKVCache, SlidingRingKVCache


def adapter(packed: bool, capacity: int = 12) -> InklingKVAdapter:
    a = InklingKVAdapter("test")
    a.cache = [
        CacheList(kv, ArraysCache(4))
        for kv in (
            SlidingRingKVCache(2),
            GlobalQuantizedKVCache(capacity) if packed else GlobalKVCache(capacity),
        )
    ]

    def step(ids):
        x = mx.broadcast_to(ids.reshape(1, 1, 1, 1), (1, 1, 1, 64)).astype(mx.bfloat16)
        for cl in a.cache:
            kv, conv = cl.caches
            kv.update_and_fetch(x, x + 1)
            for j in range(4):
                conv[j] = ids + j
        return mx.eye(16)[ids + 1]

    a._step_logits = step
    step(mx.array([[0]]))
    a._first_token = 1
    a._last = mx.array([1])
    a.eos_ids = {4}
    return a


class DecodeTests(unittest.TestCase):
    def test_eos_rolls_back_all_state(self):
        for packed in (False, True):
            a = adapter(packed)
            with patch("mlx.core.async_eval", wraps=mx.async_eval) as submit:
                self.assertEqual(a.decode(8)["tokens"], [1, 2, 3, 4])
                self.assertGreater(submit.call_count, 0)
            ref = adapter(packed)
            ref.decode(4, False)
            for actual, expected in zip(a.cache, ref.cache, strict=True):
                kv, conv = actual.caches
                self.assertEqual(kv.offset, 4)
                for key in ("keys", "values"):
                    x, y = getattr(kv, key), getattr(expected.caches[0], key)
                    if isinstance(x, tuple):
                        for u, v in zip(x, y, strict=True):
                            self.assertTrue(mx.array_equal(u, v).item())
                    else:
                        self.assertTrue(mx.array_equal(x, y).item())
                self.assertEqual([c.item() for c in conv.cache], [3, 4, 5, 6])
            self.assertEqual(a.decode(3, False)["tokens"], [4, 5, 6])

    def test_eos_at_capacity(self):
        for packed in (False, True):
            a = adapter(packed, 4)
            self.assertEqual(a.decode(8)["tokens"], [1, 2, 3, 4])
            self.assertEqual(a.cache[0].caches[0].offset, 4)
