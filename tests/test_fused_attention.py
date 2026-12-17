"""Independent FP32 oracle on small histories, including strided capacity views."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import mlx.core as mx

from inkling_kv.cache import GlobalKVCache, GlobalQuantizedKVCache
from inkling_kv.fused_attention import attention, scale_queries, supports_mpp


def scalar(x):
    return float(x.item())


def random(*shape):
    return mx.random.normal(shape).astype(mx.bfloat16)


def reference(q, k, v, r, w, *, sinks, offset, sliding=False, mass=None):
    def expand(a):
        if isinstance(a, (tuple, list)):
            a = mx.dequantize(*a, group_size=128 // a[1].shape[-1], bits=a[0].shape[-1] // 4)
        return mx.repeat(a.astype(mx.float32), 3, axis=1)

    k, v = expand(k), expand(v)
    scores = q.astype(mx.float32) @ k.swapaxes(-1, -2) / 128**0.5
    dist = offset + mx.arange(q.shape[2])[:, None] - mx.arange(k.shape[2])
    table = r.astype(mx.float32) @ w.astype(mx.float32)
    bias = mx.take_along_axis(
        table.transpose(0, 2, 1, 3), mx.clip(dist, 0, 1023)[None, None], axis=-1
    )
    scores = mx.where(
        dist < 0, -mx.inf, scores + mx.where(dist < 1024, bias.astype(mx.bfloat16), 0)
    )
    if sliding:
        scores = mx.where(dist >= 1024, -mx.inf, scores)
    if mass is not None:
        scores = scores + mx.log(mass)
    probs = mx.softmax(mx.concatenate([scores, sinks[..., None]], axis=-1), axis=-1)
    return probs[..., :-1] @ v


def four_bit(capacity):
    return GlobalQuantizedKVCache(capacity, bits=4)


def k8v4(capacity):
    return GlobalQuantizedKVCache(capacity, 32, bits=8, value_bits=4)


def k4v8(capacity):
    return GlobalQuantizedKVCache(capacity, 32, bits=4, value_bits=8)


class FusedTests(unittest.TestCase):
    def test_asymmetric_append_and_fallback(self):
        for factory, widths in ((k4v8, (4, 8)), (k8v4, (8, 4))):
            cache = factory(98)
            for length in (43, 17):
                x, y = random(1, 8, length, 128), random(1, 8, length, 128)
                k, v = cache.update_and_fetch(x, y)
                for parts, src, bits in zip((k, v), (x, y), widths, strict=True):
                    expected = mx.quantize(src, group_size=32, bits=bits)
                    for slab, new in zip(parts, expected, strict=True):
                        self.assertTrue(mx.array_equal(slab[..., -length:, :], new).item())
            args = (random(1, 24, 17, 128), k, v, random(1, 17, 24, 16), random(16, 1024) * 0.1)
            opts = dict(offset=41, sinks=random(1, 24, 17))
            with patch("inkling_kv.fused_attention.supports_mpp", return_value=False):
                actual = attention(*args, **opts)
            self.assertLess(scalar(mx.max(mx.abs(actual - reference(*args, **opts)))), 0.01)
        with self.assertRaises(ValueError):
            GlobalQuantizedKVCache(8, value_bits=6)
        with self.assertRaises(ValueError):
            GlobalQuantizedKVCache(8, 32, bits=4, value_bits=8, refine=True)

    def test_global(self):
        mx.random.seed(81)
        for cls in (GlobalKVCache, GlobalQuantizedKVCache, four_bit, k8v4, k4v8):
            peak = 0
            for n, s in [(1, 1), (1, 7), (7, 7), (17, 255), (1, 1025), (7, 4099), (1, 4099)]:
                with self.subTest(cache=cls.__name__, n=n, s=s):
                    q = random(1, 24, n, 128)
                    r = random(1, n, 24, 16)
                    w = random(16, 1024) * 0.0625
                    k, v = cls(s + 89).update_and_fetch(
                        random(1, 8, s, 128), random(1, 8, s, 128) * 0.5
                    )
                    sinks = random(1, 24, n)
                    for offset in (s - n, s - n - 3):
                        args = (q, k, v, r, w)
                        out = attention(*args, sinks=sinks, offset=offset)
                        ref = reference(*args, sinks=sinks, offset=offset)
                        self.assertEqual(out.dtype, q.dtype)
                        error = mx.abs(out.astype(mx.float32) - ref)
                        peak = max(peak, scalar(mx.max(error)))
                        # BF16 output and tile probabilities round independently.
                        self.assertLess(scalar(mx.max(error)), 0.01)
                        self.assertLess(scalar(mx.mean(error)), 0.001)
                    out = attention(*args, sinks=sinks + 100, offset=s - n)
                    self.assertLess(scalar(mx.max(mx.abs(out))), 1e-25)
            print(cls.__name__, "max absolute error", peak)

    def test_four_bit_group_widths_and_fallback(self):
        mx.random.seed(132)
        for group in (32, 64, 128):
            for n in (1, 19, 129):
                s = 2089 + n
                cache = GlobalQuantizedKVCache(s + 37, group, bits=4)
                k, v = cache.update_and_fetch(random(1, 8, s, 128), random(1, 8, s, 128))
                q, r = random(1, 24, n, 128), random(1, n, 24, 16)
                args = (q, k, v, r, random(16, 1024) * 0.1)
                opts = dict(offset=s - n - 2, sinks=random(1, 24, n))
                expected = reference(*args, **opts)
                with patch("inkling_kv.fused_attention.supports_mpp", return_value=False):
                    fallback = attention(*args, **opts)
                for actual in (fallback, attention(*args, **opts)):
                    self.assertLess(scalar(mx.max(mx.abs(actual - expected))), 0.01)

    def test_sink_and_gqa(self):
        # Uniform scores. At offset -1 the first query sees only the sink.
        # The next two see one and two values respectively, plus the sink.
        q = mx.zeros((1, 24, 3, 128), mx.bfloat16)
        k = mx.zeros((1, 8, 7, 128), q.dtype)
        v = mx.broadcast_to(mx.arange(1, 9, dtype=q.dtype)[None, :, None, None], k.shape)
        r = mx.zeros((1, 3, 24, 16), q.dtype)
        w = mx.zeros((16, 1024), q.dtype)
        sinks = mx.zeros((1, 24, 3), q.dtype)
        expected = (mx.arange(24) // 3 + 1)[:, None] * mx.array([0, 0.5, 2 / 3])
        for group in (32, 64, 128):
            keys, values = GlobalQuantizedKVCache(13, group).update_and_fetch(k, v)
            out = attention(q, keys, values, r, w, sinks=sinks, offset=-1)
            self.assertTrue(mx.all(out == expected.astype(q.dtype)[None, :, :, None]).item())

    def test_sampling_budget(self):
        from inkling_kv.prefill import _sample_groups

        self.assertEqual(_sample_groups(12288, compact=True), 0)
        self.assertEqual(_sample_groups(1048576, compact=True), 128)
        self.assertEqual(_sample_groups(32768), 0)
        self.assertEqual(_sample_groups(32800), 768)
        for tiles in range(1025, 8705):
            samples = _sample_groups(tiles * 32)
            self.assertLessEqual(tiles - 256, samples * 3)
            self.assertLessEqual(samples + 256, 3072)
        self.assertEqual(_sample_groups(1048576), 2816)

    @unittest.skipUnless(supports_mpp(), "requires M5 cooperative tensors")
    def test_stratified_prefix(self):
        mx.random.seed(52)
        # The first two cases straddle the 1024-tile cutoff. The others
        # exercise unequal bin sizes and both packed tile widths.
        for cls in (GlobalKVCache, GlobalQuantizedKVCache, four_bit, k8v4, k4v8):
            for tiles, n in ((1024, 17), (1025, 17), (2659, 129), (1883, 385), (1601, 129)):
                compact = tiles == 1601
                with self.subTest(cache=cls.__name__, tiles=tiles, n=n):
                    offset = 32 * tiles + 1023 + 7
                    s = offset + n
                    k, v = cls(s + 7).update_and_fetch(
                        random(1, 8, s, 128), random(1, 8, s, 128) * 0.25
                    )
                    q = random(1, 24, n, 128)
                    r, w = random(1, n, 24, 16), random(16, 1024) * 0.1
                    sinks = random(1, 24, n) + 10
                    args = (q, k, v, r, w)
                    out = attention(
                        *args, sinks=sinks, offset=offset, sampled=True, compact=compact
                    )
                    if tiles == 1024:
                        dense = attention(*args, sinks=sinks, offset=offset)
                        self.assertTrue(mx.array_equal(out, dense).item())
                    # Independently weight the full FP32 score matrix. This
                    # includes zero mass for every omitted key.
                    groups = 128 if compact else max(768, (tiles - 256 + 2) // 3)
                    heads = []
                    for h in range(3):
                        mass = [1] * 1024
                        for i in range(groups):
                            size = (tiles - 256) * (i + 1) // groups - (tiles - 256) * i // groups
                            group = [0] * size
                            group[int((h + 0.5) * size / 3)] = size
                            mass.extend(group * 32)
                        mass.extend([1] * (s - len(mass)))
                        self.assertEqual(sum(mass), s)
                        heads.append(mass)
                    self.assertEqual(
                        all(any(values) for values in zip(*heads, strict=True)), not compact
                    )
                    weights = mx.array(heads * 8, mx.float32)[None, :, None, :]
                    for start in (0, n - 2):
                        rows = slice(start, start + 2)
                        ref = reference(
                            q[:, :, rows],
                            k,
                            v,
                            r[:, rows],
                            w,
                            sinks=sinks[:, :, rows],
                            offset=offset + start,
                            mass=weights,
                        )
                        error = mx.abs(out[:, :, rows].astype(mx.float32) - ref)
                        self.assertLess(scalar(mx.max(error)), 0.002)
                        self.assertLess(scalar(mx.mean(error)), 0.0001)

    @unittest.skipUnless(supports_mpp(), "requires M5 cooperative tensors")
    def test_sampled_scratch(self):
        for cls in (GlobalKVCache, GlobalQuantizedKVCache, four_bit, k8v4, k4v8):
            peaks = []
            for s in (40960, 81920):
                n = 129
                k, v = cls(s + 11).update_and_fetch(random(1, 8, s, 128), random(1, 8, s, 128))
                q, r, w, sinks = (
                    random(1, 24, n, 128),
                    random(1, n, 24, 16),
                    random(16, 1024),
                    random(1, 24, n),
                )
                mx.eval(q, r, w, sinks, k, v)
                mx.synchronize()
                mx.reset_peak_memory()
                before = mx.get_active_memory()
                out = attention(q, k, v, r, w, sinks=sinks, offset=s - n, sampled=True)
                mx.eval(out)
                mx.synchronize()
                peaks.append(mx.get_peak_memory() - before)
                del out
            self.assertLessEqual(max(peaks), 24 * n * (1024 * 2 + 132 * 4 + 128 * 2) + 65536)
            self.assertLessEqual(abs(peaks[1] - peaks[0]), 65536)

    @unittest.skipUnless(supports_mpp(), "requires M5 cooperative tensors")
    def test_prefill_boundaries(self):
        mx.random.seed(92)
        for group in (None, 32, 64, 128):
            for n, s, offset in [(65, 96, -2), (64, 1119, 1055), (73, 2135, 2061)]:
                cache = (
                    GlobalKVCache(s + 11)
                    if group is None
                    else GlobalQuantizedKVCache(s + 11, group)
                )
                k, v = cache.update_and_fetch(random(1, 8, s, 128), random(1, 8, s, 128) * 0.25)
                q = random(1, 24, n, 128)
                r, w = random(1, n, 24, 16), random(16, 1024) * 0.1
                sinks = random(1, 24, n) * 2
                for sliding in (False, True):
                    with self.subTest(group=group, n=n, s=s, sliding=sliding):
                        args = (q, k, v, r, w)
                        actual = attention(*args, sinks=sinks, offset=offset, sliding=sliding)
                        expected = reference(*args, sinks=sinks, offset=offset, sliding=sliding)
                        error = mx.abs(actual.astype(mx.float32) - expected)
                        self.assertLess(scalar(mx.max(error)), 0.01)
                        self.assertLess(scalar(mx.mean(error)), 0.001)

    @unittest.skipUnless(supports_mpp(), "requires M5 cooperative tensors")
    def test_packed_prefix_reuse(self):
        mx.random.seed(38)
        # Exercise both shared tile widths, including padded SIMD groups
        # and a non-aligned transition from the common prefix to the band.
        for group in (32, 64, 128):
            for n, width in ((257, 128), (513, 128), (491, 256), (1024, 256)):
                with self.subTest(group=group, n=n):
                    s = 2137 + n
                    offset = s - n - 3
                    cache = GlobalQuantizedKVCache(s + 53, group)
                    k, v = cache.update_and_fetch(random(1, 8, s, 128), random(1, 8, s, 128) * 0.25)
                    q = random(1, 24, n, 128)
                    r, w = random(1, n, 24, 16), random(16, 1024) * 0.1
                    sinks = random(1, 24, n) * 2
                    out = attention(q, k, v, r, w, sinks=sinks, offset=offset)
                    # Check all heads at the first, interior and last tile
                    # boundaries without allocating a full Q by S oracle.
                    for start in (0, width - 1, n - 2):
                        rows = slice(start, start + 2)
                        expected = reference(
                            q[:, :, rows],
                            k,
                            v,
                            r[:, rows],
                            w,
                            sinks=sinks[:, :, rows],
                            offset=offset + start,
                        )
                        error = mx.abs(out[:, :, rows].astype(mx.float32) - expected)
                        self.assertLess(scalar(mx.max(error)), 0.01)
                        self.assertLess(scalar(mx.mean(error)), 0.001)

    @unittest.skipUnless(supports_mpp(), "requires M5 cooperative tensors")
    def test_prefetch_first_and_last_tiles(self):
        mx.random.seed(391)
        # One tile only primes the pipeline. Two and three tiles exercise
        # the handoff and drain, including a padded final query group.
        for n in (129, 385):
            for tiles in (1, 2, 3):
                with self.subTest(n=n, tiles=tiles):
                    offset = 1023 + tiles * 32
                    s = offset + n
                    cache = GlobalQuantizedKVCache(s + 19)
                    k, v = cache.update_and_fetch(random(1, 8, s, 128), random(1, 8, s, 128))
                    q = random(1, 24, n, 128)
                    r, w = random(1, n, 24, 16), random(16, 1024) * 0.1
                    sinks = random(1, 24, n)
                    args = (q, k, v, r, w)
                    out = attention(*args, sinks=sinks, offset=offset)
                    expected = reference(*args, sinks=sinks, offset=offset)
                    self.assertLess(scalar(mx.max(mx.abs(out.astype(mx.float32) - expected))), 0.01)

    @unittest.skipUnless(supports_mpp(), "requires M5 cooperative tensors")
    def test_complete_band_tile_edges(self):
        mx.random.seed(392)
        n = 65
        q = mx.zeros((1, 24, n, 128), mx.bfloat16)
        r = mx.ones((1, n, 24, 16), q.dtype)
        w = mx.zeros((16, 1024), q.dtype)
        # Make both extreme distances and the sink carry substantial weight.
        w[0, 0], w[0, -1] = 7, 8
        sinks = mx.full((1, 24, n), 7, q.dtype)
        for cls in (GlobalKVCache, GlobalQuantizedKVCache, four_bit, k8v4, k4v8):
            for offset in (30, 31, 960, 961):
                s = n + offset
                k, v = cls(s + 5).update_and_fetch(random(1, 8, s, 128), random(1, 8, s, 128))
                for sliding in (False, True):
                    with self.subTest(cache=cls.__name__, offset=offset, sliding=sliding):
                        args = (q, k, v, r, w)
                        actual = attention(*args, sinks=sinks, offset=offset, sliding=sliding)
                        expected = reference(*args, sinks=sinks, offset=offset, sliding=sliding)
                        error = mx.abs(actual.astype(mx.float32) - expected)
                        self.assertLess(scalar(mx.max(error)), 0.01)

    @unittest.skipUnless(supports_mpp(), "requires M5 cooperative tensors")
    def test_window_expiration_and_sink(self):
        # With exactly one expired row and an oversized future row, each
        # sibling must average 1024 visible ones with an equally heavy sink.
        n, s = 65, 1091
        q = mx.zeros((1, 24, n, 128), mx.bfloat16)
        k = mx.zeros((1, 8, s, 128), q.dtype)
        v = mx.ones_like(k)
        v[:, :, 0] = 10000
        v[:, :, -1] = 10000
        r = mx.zeros((1, n, 24, 16), q.dtype)
        w = mx.zeros((16, 1024), q.dtype)
        sinks = mx.full((1, 24, n), 6.9375, q.dtype)
        out = attention(q, k, v, r, w, sinks=sinks, offset=1024, sliding=True)
        self.assertLess(scalar(mx.max(mx.abs(out - 0.5))), 0.005)

    def test_scaling(self):
        q = mx.ones((1, 3, 24, 128), mx.bfloat16)
        r = q[..., :16]
        config = SimpleNamespace(log_scaling_n_floor=8192, log_scaling_alpha=0.1)
        for x in scale_queries(q, r, 8190, config):
            self.assertEqual(scalar(x.max()), 1)
        for x in scale_queries(q, r, 16383, config):
            self.assertAlmostEqual(scalar(x.min()), 1.0693, delta=0.004)

    def test_scratch(self):
        for cls in (GlobalKVCache, GlobalQuantizedKVCache, four_bit, k8v4, k4v8):
            for n in (1, 16, 1024):
                peaks = []
                for s in (4096, 32768):
                    k, v = cls(s + 31).update_and_fetch(random(1, 8, s, 128), random(1, 8, s, 128))
                    q, r, w, sinks = (
                        random(1, 24, n, 128),
                        random(1, n, 24, 16),
                        random(16, 1024),
                        random(1, 24, n),
                    )
                    mx.eval(q, r, w, sinks, k, v)
                    mx.synchronize()
                    mx.reset_peak_memory()
                    before = mx.get_active_memory()
                    out = attention(q, k, v, r, w, sinks=sinks, offset=s - n)
                    mx.eval(out)
                    mx.synchronize()
                    peaks.append(mx.get_peak_memory() - before)
                    del out
                print(cls.__name__, n, "scratch bytes", peaks)
                self.assertGreaterEqual(min(peaks), n * 24 * 128 * 2)
                self.assertLessEqual(peaks[1], peaks[0] + 65536)
                if n == 1024:
                    # BF16 bias band + FP32 carry + BF16 output, plus offset.
                    self.assertLessEqual(
                        max(peaks), 24 * n * (1024 * 2 + 132 * 4 + 128 * 2) + 65536
                    )
