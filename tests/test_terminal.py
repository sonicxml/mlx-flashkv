import unittest
from types import SimpleNamespace

import mlx.core as mx
from mlx_vlm.models.cache import ArraysCache, CacheList

from bench.adapters import InklingKVAdapter
from inkling_kv import GlobalQuantizedKVCache
from inkling_kv.fold import _VISITS
from inkling_kv.fused_attention import FusedAttention
from inkling_kv.terminal import TerminalWrite, terminal_write


class TerminalTests(unittest.TestCase):
    def test_no_intermediate_checkpoint(self):
        variants: tuple[dict, ...] = (
            dict(kv_bits=8),
            dict(kv_bits=4, kv_fit=True),
            dict(kv_bits=4, prefill_chunk=256),
        )
        for kwargs in variants:
            with self.assertRaisesRegex(ValueError, "terminal"):
                InklingKVAdapter(
                    "test", attention="sampled", terminal_kv=True, kv_group_size=32, **kwargs
                )

    def test_write_and_restore(self):
        def conv(x, src, cache, mask):
            return x + src

        def heads(q, k, v):
            return q, k.reshape(1, 11, 1, 128), v.reshape(1, 11, 1, 128), q

        original = SimpleNamespace(
            k_proj=2,
            v_proj=3,
            config=SimpleNamespace(sconv_kernel_size=4),
            _project=lambda scale, x: scale * x,
            k_sconv=conv,
            v_sconv=conv,
            _prepare_heads=heads,
        )
        layer = SimpleNamespace(
            is_sliding=False,
            self_attn=FusedAttention(original),
            attention_input=lambda blocks, x: mx.stack([x, x + 1, x + 2], axis=2),
            q_input_layernorm=lambda x: x,
            k_input_layernorm=lambda x: x,
            v_input_layernorm=lambda x: x,
        )
        model = SimpleNamespace(layers=[layer] * 24, layer_indices=_VISITS)
        cache = CacheList(GlobalQuantizedKVCache(15, 32, bits=4), ArraysCache(4))
        x = mx.ones((1, 11, 128), mx.bfloat16)
        with self.assertRaisesRegex(RuntimeError, "test"), terminal_write(model):
            self.assertIsInstance(model.layers[-1], TerminalWrite)
            self.assertIs(model.layers[-1](x, [], cache, None), x)
            raise RuntimeError("test")
        self.assertIs(model.layers[-1], layer)
        self.assertEqual(cache[0].offset, 11)
        for arr, expected in zip(cache[0].state, (6, 12), strict=True):
            self.assertTrue(mx.all(mx.dequantize(*arr, group_size=32, bits=4) == expected).item())
