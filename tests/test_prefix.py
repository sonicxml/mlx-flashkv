import unittest
from types import SimpleNamespace

import mlx.core as mx

from bench.adapters import InklingKVAdapter
from inkling_kv import GlobalKVCache


class TinyModel:
    config = SimpleNamespace(sliding_window_size=7)

    def __init__(self):
        self.model = SimpleNamespace(
            layer_indices=tuple(range(18)) + tuple(range(6, 18)) + tuple(range(6, 24)),
            layers=[],
        )
        self.fail = False

    def __call__(self, inputs, cache, **kw):
        x = mx.broadcast_to(inputs[:, None, :, None], (1, 1, inputs.shape[1], 64)).astype(
            mx.bfloat16
        )
        for i, entry in enumerate(cache):
            kv, conv = entry.caches
            if kv.offset:
                # New values depend on both restored histories.
                x0 = kv.state[0][..., -1:, :] if hasattr(kv, "window") else 0
                y = x + conv[0] + x0
            else:
                y = x + i
            kv.update_and_fetch(y, y + 3)
            for j in range(4):
                conv[j] = y[..., -1:, :] + j
            if self.fail:
                raise RuntimeError("interrupted chunk")
        return SimpleNamespace(logits=mx.zeros((1, 1, 4)))


def engine(mode, bits, chunk):
    a = InklingKVAdapter("test", attention=mode, kv_bits=bits, prefill_chunk=chunk)
    a.lm = TinyModel()
    a.visit_is_sliding = [i % 6 != 5 for i in range(48)]
    return a


def physical(a):
    for entry in a.cache:
        kv, conv = entry.caches
        for x in (kv.keys, kv.values):
            yield from x if isinstance(x, tuple) else (x,)
        yield from conv.cache


class SharedTests(unittest.TestCase):
    def test_matches_full_replay_after_wrap_with_a_shorter_suffix(self):
        for mode in ("fused", "sampled", "folded"):
            for bits in (None, 8):
                with self.subTest(mode=mode, bits=bits):
                    guard = 0 if mode == "fused" else 1024
                    chunk = 5 if not guard else 512
                    common = [2] * (2 * chunk + guard)
                    short = [*common, 8, 7]
                    long = common + [4] * (chunk + 9)
                    a = engine(mode, bits, chunk)
                    fresh = engine(mode, bits, chunk)
                    fresh._capacity = len(common) + 2048
                    fresh.prefill(short)
                    with a.shared_prefix(common, reserve=2048):
                        self.assertEqual(a.prefill(long)["reused_tokens"], 0)
                        self.assertEqual(a.prefill(short)["reused_tokens"], 2 * chunk)
                        self.assertEqual(a._prompt_sha256, fresh._prompt_sha256)
                        for entry in a.cache:
                            kv = entry.caches[0]
                            self.assertEqual(kv.offset, len(short))
                            if isinstance(kv, GlobalKVCache):
                                self.assertEqual((kv._end, kv._written), (len(short), len(short)))
                        self.assertTrue(
                            all(
                                mx.array_equal(x, y).item()
                                for x, y in zip(physical(a), physical(fresh), strict=True)
                            )
                        )
                        self.assertEqual(a.prefill(long)["reused_tokens"], 2 * chunk)
                    self.assertEqual(a.prefill(short)["reused_tokens"], 0)

    def test_validation_reset_and_failed_branch(self):
        a = engine("fused", None, 4)
        with self.assertRaises(ValueError), a.shared_prefix([1]):
            self.fail()
        with a.shared_prefix([1] * 8, reserve=1026):
            ids = [1] * 9
            a.prefill(ids)
            with self.assertRaisesRegex(ValueError, "prefix"):
                a.prefill([2, *ids[1:]])
            with self.assertRaisesRegex(ValueError, "prefix"):
                a.prefill(ids[:-1])
            with self.assertRaisesRegex(ValueError, "capacity"):
                a.prefill([*ids, 1, 1])
            with self.assertRaisesRegex(ValueError, "capacity"):
                a.generate(ids, 1026)
            with self.assertRaises(ValueError), a.shared_prefix(ids):
                self.fail()
            with self.assertRaises(ValueError):
                a.load_kv("missing")
            with self.assertRaises(ValueError):
                a.set_attention("reference")
            a.kv_bits = 8
            with self.assertRaisesRegex(ValueError, "configuration"):
                a.prefill(ids)
            a.kv_bits = None
            self.assertEqual(a.prefill(ids)["reused_tokens"], 8)
            a.lm.fail = True
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                a.prefill(ids)
            self.assertIsNone(a.cache)
            a.lm.fail = False
            self.assertEqual(a.prefill(ids)["reused_tokens"], 0)
            a.reset()
            self.assertEqual(a.prefill(ids)["reused_tokens"], 0)
