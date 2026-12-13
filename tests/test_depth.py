import unittest
from types import SimpleNamespace

import mlx.core as mx
from mlx_vlm.models.cache import ArraysCache, CacheList

from bench.depth_probe import Visit
from inkling_kv import GlobalQuantizedKVCache, SlidingRingKVCache
from inkling_kv.fold import skip_state


def append(entry, length, value):
    kv, conv = entry.caches
    x = mx.full((1, 1, length, 128), value, mx.bfloat16)
    kv.update_and_fetch(x, x + 1)
    conv.cache = [x[..., -1:, :]] * 4


class DepthTests(unittest.TestCase):
    def test_append_only_skipped_chunk(self):
        for sliding in (False, True):

            def entry(local=sliding):
                return CacheList(
                    SlidingRingKVCache(4) if local else GlobalQuantizedKVCache(18, 32, bits=4),
                    ArraysCache(4),
                )

            src, dst, control = entry(), entry(), entry()
            append(src, 5, 2)
            append(dst, 5, 3)
            append(control, 5, 3)
            append(src, 7, 6)
            skip_state(src, dst)
            append(control, 7, 6)
            with self.assertRaises(ValueError):
                skip_state(src, dst)
            append(src, 1, 12)
            append(dst, 1, 7)
            append(control, 1, 7)
            self.assertEqual(dst.caches[0].offset, 13)
            for key in ("keys", "values"):
                a, b = [getattr(e.caches[0], key) for e in (dst, control)]
                if sliding:
                    self.assertTrue(mx.array_equal(a, b).item())
                else:
                    for x, y in zip(a, b, strict=True):
                        self.assertTrue(mx.array_equal(x, y).item())

    def test_outliers_keep_third_pass(self):
        def layer(x, blocks, cache, messages):
            return x

        for sign, skip in ((1, True), (-1, False)):
            s = SimpleNamespace(
                turn=2, previous=[], scores=[0.2] * 4, decisions=[], first=mx.ones((1, 1024, 16))
            )
            x = s.first * sign
            Visit(17, layer, s)(x, [x], None, None)
            self.assertEqual(s.decisions, [skip])


class SelectiveTests(unittest.TestCase):
    def test_streaming_novelty(self):
        from inkling_kv.fold import Novelty

        plan = Novelty()
        self.assertFalse(plan.repetitive([1, 2] * 512))
        self.assertTrue(plan.repetitive([1, 2] * 512))
        # All within-chunk pairs are familiar. The boundary pair is new.
        self.assertFalse(plan.repetitive([2, 1] * 512))
        self.assertFalse(plan.repetitive([1, 1] * 512))
        # Familiar pairs, sustained sequence of new four-grams.
        for j in range(1, 9):
            plan.repetitive([0, j] * 512)
        run = [v for i in range(8, 0, -1) for v in (0, i)]
        self.assertFalse(plan.repetitive(run + [0, 8] * 504))
        for start in range(0, 65536, 1024):
            self.assertFalse(plan.repetitive(range(start, start + 1024)))
        self.assertFalse(plan.repetitive([1, 2] * 512))
        self.assertLess(len(plan.seen), 1024)

    def test_restore_visits_on_interruption(self):
        from inkling_kv.fold import _VISITS, one_pass

        layer = SimpleNamespace(is_sliding=False, self_attn=SimpleNamespace(compact=False))
        model = SimpleNamespace(layer_indices=_VISITS, layers=[layer])
        with (
            self.assertRaisesRegex(RuntimeError, "stop"),
            one_pass(model, list(range(48))) as active,
        ):
            self.assertTrue(layer.self_attn.compact)
            self.assertEqual(active, [*range(18), *range(42, 48)])
            raise RuntimeError("stop")
        self.assertIs(model.layer_indices, _VISITS)
        self.assertFalse(layer.self_attn.compact)
