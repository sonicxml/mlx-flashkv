"""Single global visit with uniform scores, distinct values for each KV head."""

import json
import time

from bench import telemetry as tm
from bench.run import GpuLock


def probe(s):
    import mlx.core as mx

    from inkling_kv.fused_attention import attention

    snap = tm.Snapshot()
    cap = s + 1024

    def slab(value):
        data = mx.full((1, 8, cap, 32), value, mx.uint32)
        # Values 1 through 8 (the word in V has every byte equal to one).
        scales = mx.broadcast_to(
            mx.arange(1, 9, dtype=mx.bfloat16)[None, :, None, None], (1, 8, cap, 2)
        )
        return tuple(
            x[:, :, :s, :]
            for x in (data, mx.contiguous(scales), mx.zeros((1, 8, cap, 2), mx.bfloat16))
        )

    k, v = slab(0), slab(0x01010101)
    mx.eval(k, v)
    results = []
    for n in (1, 9):
        q, r, w, sinks = [
            mx.zeros(d, mx.bfloat16)
            for d in [(1, 24, n, 128), (1, n, 24, 16), (16, 1024), (1, 24, n)]
        ]
        mx.eval(q, r, w, sinks)
        mx.synchronize()
        mx.reset_peak_memory()
        before = mx.get_active_memory()
        t = time.perf_counter()
        y = attention(q, k, v, r, w, sinks=sinks, offset=s - n)
        mx.eval(y)
        mx.synchronize()
        elapsed = time.perf_counter() - t
        delta = mx.get_peak_memory() - before
        # With this many keys the single zero sink rounds away in BF16.
        expected = (mx.arange(24) // 3 + 1)[None, :, None, None]
        err = mx.max(mx.abs(y.astype(mx.float32) - expected)).item()
        results.append(dict(q=n, scratch_bytes=delta, seconds=elapsed, max_abs_vs_rounded=err))
        del y
    return dict(s=s, results=results, vm=snap.finish()["vm"])


if __name__ == "__main__":
    with GpuLock():
        measurements = [probe(s) for s in [524288, 1048576]]
        print(json.dumps(measurements))
        if any(row["max_abs_vs_rounded"] != 0 for case in measurements for row in case["results"]):
            raise RuntimeError("incorrect uniform attention output")
