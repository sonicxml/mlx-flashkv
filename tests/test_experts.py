import unittest
from types import SimpleNamespace

import mlx.core as mx
from mlx_vlm.models.inkling2.language import SparseMoE

from inkling_kv.experts import PrefillMoE


class ExpertTests(unittest.TestCase):
    def test_sorted_reduction(self):
        mx.random.seed(71)
        config = SimpleNamespace(
            num_experts_per_tok=8,
            route_scale=1.25,
            n_routed_experts=16,
            hidden_size=128,
            intermediate_size=64,
            mlp_gate_softcap=8.0,
            mlp_up_softcap=8.0,
        )
        base = SparseMoE(config)
        base.gate_weight = mx.random.normal((16, 128)).astype(mx.bfloat16)
        base.set_dtype(mx.bfloat16)
        base.eval()
        fused = PrefillMoE(base)
        for n in (1, 9, 67, 1024):
            with self.subTest(n=n):
                x = mx.random.normal((1, n, 128), dtype=mx.bfloat16)
                self.assertTrue(mx.array_equal(base(x), fused(x)).item())
