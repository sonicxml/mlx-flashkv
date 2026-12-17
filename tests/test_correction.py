import unittest
from types import SimpleNamespace

import mlx.core as mx
import numpy as np

from inkling_kv import GlobalQuantizedKVCache
from inkling_kv.correction import SOURCE, TARGET, duplicate, fit_gram, rewrite, unpack


class CorrectionTests(unittest.TestCase):
    def test_regularized_least_squares(self):
        rng = np.random.default_rng(17)
        x, y = rng.normal(size=(17, 6)), rng.normal(size=(17, 4))
        w, b = fit_gram(x.T @ x, x.T @ y, x.sum(0), y.sum(0), count=17, penalty=0.05)
        z = x - x.mean(0)
        lhs = np.vstack((z, np.diag(np.sqrt(0.05 * (z * z).sum(0)))))
        rhs = np.vstack((y - y.mean(0), np.zeros((6, 4))))
        oracle = np.linalg.lstsq(lhs, rhs, rcond=None)[0]
        np.testing.assert_allclose(w, oracle)
        np.testing.assert_allclose(b, y.mean(0) - x.mean(0) @ oracle)

    def test_mixed_history_and_rewrite(self):
        cache = [SimpleNamespace() for _ in range(48)]
        for i in (*SOURCE, *TARGET[:-1]):
            kv = GlobalQuantizedKVCache(32, 32, bits=4)
            x = mx.full((1, 8, 11, 128), i, mx.bfloat16)
            kv.update_and_fetch(x, -x)
            cache[i] = SimpleNamespace(caches=[kv])
        x = unpack(cache, SOURCE, 7)
        rewrite(cache, duplicate(x), 7)
        actual = unpack(cache, TARGET, 11)
        for j, (src, dst) in enumerate(zip((11, 17, 11, 17, 47), TARGET, strict=True)):
            self.assertEqual(cache[dst].caches[0].offset, 11)
            self.assertEqual(actual[3, 2048 * j].item(), dst)
            self.assertEqual(actual[4, 2048 * j].item(), src)
            self.assertEqual(actual[10, 2048 * j + 1024].item(), -src)
        with self.assertRaises(ValueError):
            rewrite(cache, x, 7)
