import unittest

import mlx.core as mx

from inkling_kv import GlobalQuantizedKVCache
from inkling_kv.fit import fit


def errors(src, parts):
    words, scale, bias = parts
    codes = ((words[..., None] >> (mx.arange(8, dtype=mx.uint32) * 4)) & 15).astype(mx.float32)
    values = codes.reshape(-1, 32) * scale.reshape(-1, 1).astype(mx.float32) + bias.reshape(
        -1, 1
    ).astype(mx.float32)
    return mx.sum(mx.square(values - src.reshape(-1, 32).astype(mx.float32)), axis=-1)


class FitTests(unittest.TestCase):
    def test_error_per_group(self):
        mx.random.seed(173)
        x = mx.random.normal((1, 33, 8, 128)).astype(mx.bfloat16).transpose(0, 2, 1, 3)
        actual = fit(x)
        original = mx.quantize(x, group_size=32, bits=4)
        self.assertEqual([p.nbytes for p in original], [p.nbytes for p in actual])
        before, after = errors(x, original), errors(x, actual)
        self.assertTrue(mx.all(after <= before + 1e-6).item())
        self.assertTrue((mx.sum(after) < mx.sum(before) * 0.95).item())

    def test_constant_and_partial_simd_groups(self):
        kv = GlobalQuantizedKVCache(5, 32, bits=4, refine=True)
        for i in (1, 0, -2):
            x = mx.full((1, 1, 1, 32), i, mx.bfloat16)
            k, v = kv.update_and_fetch(x, -x)
            out = mx.dequantize(*k, group_size=32, bits=4)
            self.assertTrue(mx.all(out[..., -1, :] == i).item())
            self.assertTrue(mx.all(mx.dequantize(*v, group_size=32, bits=4) == -out).item())
        with self.assertRaises(ValueError):
            kv.update_and_fetch(x.astype(mx.float32), x.astype(mx.float32))
        self.assertEqual(kv.offset, 3)
        with self.assertRaises(ValueError):
            GlobalQuantizedKVCache(5, 64, bits=4, refine=True)
