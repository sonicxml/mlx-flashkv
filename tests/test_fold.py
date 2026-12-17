import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import mlx.core as mx
from mlx_vlm.models.cache import ArraysCache, CacheList

from bench.adapters import InklingKVAdapter
from inkling_kv import GlobalKVCache, GlobalQuantizedKVCache, SlidingRingKVCache
from inkling_kv.fold import expand, two_pass


def visits():
    return tuple(range(18)) + tuple(range(6, 18)) + tuple(range(6, 24))


def make_cache(packed):
    return [
        CacheList(
            (GlobalQuantizedKVCache(64) if packed else GlobalKVCache(64))
            if i % 6 == 5
            else SlidingRingKVCache(8),
            ArraysCache(4),
        )
        for i in range(48)
    ]


def advance(cache, length, value):
    x = mx.full((1, 1, length, 64), value, mx.bfloat16)
    for entry in cache:
        kv, conv = entry.caches
        kv.update_and_fetch(x, x + 1)
        for j in range(4):
            conv[j] = mx.full((1, 3, 64), value + j)


class FoldTests(unittest.TestCase):
    def test_boundary_and_independent_appends(self):
        for packed in (False, True):
            cache = make_cache(packed)
            model = SimpleNamespace(layer_indices=visits())
            with two_pass(model, cache) as active:
                self.assertEqual(len(active), 36)
                self.assertIs(active[-6], cache[42])
                advance(active, 13, 1)
            self.assertEqual(model.layer_indices, visits())
            expand(cache)
            self.assertEqual([cl.caches[0].offset for cl in cache], [13] * 48)
            advance(cache[18:30], 3, 4)
            advance(cache[30:42], 3, 7)
            for first, second in zip(cache[18:30], cache[30:42], strict=True):
                for cl, value in ((first, 4), (second, 7)):
                    kv, conv = cl.caches
                    k, v = kv.state
                    if isinstance(k, tuple):
                        k, v = (mx.dequantize(*x, group_size=64, bits=8) for x in (k, v))
                    self.assertTrue(mx.all(k[..., :-3, :] == 1).item())
                    self.assertTrue(mx.all(k[..., -3:, :] == value).item())
                    self.assertTrue(mx.all(v[..., -3:, :] == value + 1).item())
                    self.assertTrue(mx.all(conv[0] == value).item())
                    if isinstance(kv, GlobalKVCache):
                        self.assertEqual((kv._end, kv._written), (16, 16))
            with self.assertRaises(ValueError):
                expand(cache)

    def test_restores_visit_list_on_error(self):
        model = SimpleNamespace(layer_indices=visits())
        with self.assertRaisesRegex(RuntimeError, "abort"), two_pass(model, make_cache(False)):
            raise RuntimeError("abort")
        self.assertEqual(model.layer_indices, visits())
        model.layer_indices = visits()[:-1]
        with self.assertRaises(ValueError), two_pass(model, make_cache(False)):
            self.fail()

    def test_short_tail_and_policy_isolation(self):
        a = InklingKVAdapter("test", attention="folded")
        calls = []

        class Model:
            model = SimpleNamespace(layer_indices=visits(), layers=[])

            def __call__(self, inputs, cache, **kw):
                calls.append((len(cache), inputs.shape[1]))
                # Only advance a small test window for this dispatch test.
                advance(cache, 1, 2)
                return SimpleNamespace(logits=mx.zeros((1, 1, 8)))

        a.lm = Model()
        a._make_cache = Mock(side_effect=lambda: make_cache(False))
        a.prefill([1] * 3073)
        self.assertEqual(calls, [(36, 1024), (36, 1024), (48, 1024), (48, 1)])
        self.assertEqual(a.lm.model.layer_indices, visits())
        with self.assertRaisesRegex(ValueError, "reset"):
            a.set_attention("sampled")
