"""Prefill residual paths must preserve the pinned model's rounding and history."""

import unittest
from types import SimpleNamespace

import mlx.core as mx
from mlx_vlm.models.cache import ArraysCache
from mlx_vlm.models.inkling2.language import MessageController, ShortConvolution

from bench.adapters import InklingKVAdapter
from inkling_kv.fused_attention import supports_mpp
from inkling_kv.residual import PrefillController, PrefillConvolution


@unittest.skipUnless(supports_mpp(), "requires fused Mini prefill on M5")
class ResidualTests(unittest.TestCase):
    def test_conv_history_and_continuation(self):
        mx.random.seed(110)
        width = 2304
        layer = ShortConvolution(width, 4, 2)
        layer.set_dtype(mx.bfloat16)
        layer.eval()
        fast = PrefillConvolution(layer)
        for skip, dtype in (
            (None, mx.float32),
            (mx.bfloat16, mx.float32),
            (mx.float32, mx.bfloat16),
        ):
            reference, actual = ArraysCache(4), ArraysCache(4)
            for n in (9, 1024, 73, 1):
                with self.subTest(skip=skip, n=n):
                    x = mx.random.normal((1, n, width), dtype=mx.bfloat16)
                    residual = None if skip is None else mx.random.normal(x.shape, dtype=skip)
                    expected = layer(x, reference, residual=residual, output_dtype=dtype)
                    out = fast(x, actual, residual=residual, output_dtype=dtype)
                    self.assertEqual(out.dtype, dtype)
                    self.assertTrue(mx.array_equal(expected, out).item())
                    self.assertTrue(mx.array_equal(reference[2], actual[2]).item())
                    self.assertEqual(actual[2].shape, (1, 3, width))
                    self.assertEqual(actual[2].dtype, mx.float32)

    def test_masked_fallback(self):
        layer = ShortConvolution(128, 4, 3)
        layer.eval()
        x = mx.random.normal((1, 13, 128), dtype=mx.bfloat16)
        mask = mx.arange(13)[None] >= 4
        reference, actual = ArraysCache(4), ArraysCache(4)
        expected = layer(x, reference, mask)
        out = PrefillConvolution(layer)(x, actual, mask)
        self.assertTrue(mx.array_equal(out, expected).item())
        self.assertTrue(mx.array_equal(reference[3], actual[3]).item())

    def test_controller_strided_messages(self):
        mx.random.seed(28)
        cfg = SimpleNamespace(
            hidden_size=256, loop_config=SimpleNamespace(gate_rank=64), rms_norm_eps=1e-6
        )
        layer = MessageController(cfg)
        for key, weight in layer.items():
            if isinstance(weight, mx.array):
                layer[key] = mx.random.normal(weight.shape, dtype=mx.bfloat16) * 0.125
        layer.eval()
        fast = PrefillController(layer)
        for n in (1, 9, 1024):
            x = mx.random.normal((1, n, 256))
            message = mx.random.normal((1, n, 4, 256))[:, :, 2]
            self.assertTrue(mx.array_equal(layer(x, message), fast(x, message)).item())

    def test_mode_switch_restores_modules(self):
        adapter = InklingKVAdapter("test")
        layer = SimpleNamespace(
            mlp=object(),
            self_attn=object(),
            attn_sconv=object(),
            mlp_sconv=object(),
            controllers={"attn": object(), "mlp": object()},
        )
        original = vars(layer).copy()
        original["controllers"] = layer.controllers.copy()
        adapter.lm = SimpleNamespace(model=SimpleNamespace(layers=[layer]))
        adapter.set_attention("fused")
        adapter.set_attention("fused")
        self.assertIsInstance(layer.attn_sconv, PrefillConvolution)
        self.assertIsInstance(layer.controllers["mlp"], PrefillController)
        adapter.set_attention("reference")
        self.assertEqual(vars(layer), original)
