"""Synchronized Mini prefill diagnostics. Never install instrumentation in production."""

import argparse
import json
import statistics
from collections import Counter, defaultdict
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

from bench import telemetry
from bench.adapters import InklingKVAdapter
from bench.needles import make_case
from bench.run import DEFAULT_MODEL, DEFAULT_REVISION, GpuLock


def dense_peak():
    """Empirical dense BF16 throughput reference on this GPU, not a chip spec."""
    import mlx.core as mx

    n = 4096
    a, b = (mx.random.normal((n, n), dtype=mx.bfloat16) for _ in range(2))
    mx.eval(a, b)
    times = []
    for _ in range(11):
        mx.synchronize()
        start = perf_counter()
        mx.eval(a @ b)
        mx.synchronize()
        times.append(perf_counter() - start)
    return dict(n=n, samples_s=times[1:], peak_tflops=2 * n**3 / min(times[1:]) / 1e12)


def kernel(s, packed, repeats=5):
    import mlx.core as mx

    from inkling_kv.cache import GlobalKVCache, GlobalQuantizedKVCache
    from inkling_kv.fused_attention import attention

    n = 1024
    mx.random.seed(23)

    def rand(*shape):
        return mx.random.normal(shape, dtype=mx.bfloat16)

    cache = (GlobalQuantizedKVCache if packed else GlobalKVCache)(s + n)
    k, v = cache.update_and_fetch(rand(1, 8, s, 128), rand(1, 8, s, 128))
    q, r, w, sinks = rand(1, 24, n, 128), rand(1, n, 24, 16), rand(16, 1024), rand(1, 24, n)
    mx.eval(q, r, w, sinks, k, v)
    times = []
    for _ in range(repeats + 1):
        mx.synchronize()
        mx.reset_peak_memory()
        before = mx.get_active_memory()
        start = perf_counter()
        out = attention(q, k, v, r, w, sinks=sinks, offset=s - n)
        mx.eval(out)
        mx.synchronize()
        times.append(perf_counter() - start)
        scratch = mx.get_peak_memory() - before
        del out
    t = statistics.median(times[1:])
    # Useful causal QK and PV work. Count the logical KV prefix once, not
    # repeated tile reads, cache hits or internal threadgroup traffic.
    return dict(
        s=s,
        q=n,
        packed=packed,
        ms=t * 1000,
        samples_s=times[1:],
        tflops=4 * 128 * 24 * n * (s - (n - 1) / 2) / t / 1e12,
        kv_gbps=s * 8 * 2 * (136 if packed else 256) / t / 1e9,
        scratch_bytes=scratch,
    )


def profile(engine, target):
    import mlx.core as mx
    from mlx_vlm.models.inkling2 import language

    from inkling_kv import GlobalKVCache, GlobalQuantizedKVCache, SlidingRingKVCache
    from inkling_kv import fused_attention as fused
    from inkling_kv.experts import PrefillMoE

    counts = Counter()
    times: dict[str, float] = defaultdict(float)
    case = make_case(lambda s: len(engine.tokenizer.encode(s, add_special_tokens=False)), target)
    ids = engine.encode_chat(case.prompt_text)
    evaluate = mx.eval
    clock = 0.0

    def mark(label, *arrays):
        nonlocal clock
        if arrays:
            evaluate(*arrays)
        now = perf_counter()
        times[label] += now - clock
        counts[label] += 1
        clock = now

    def update(fn):
        def call(kv, k, v):
            mark("projections", k, v)
            result = fn(kv, k, v)
            mark("ring" if isinstance(kv, SlidingRingKVCache) else "kv", result, kv.keys, kv.values)
            return result

        return call

    def timed(fn, label, prepare):
        def call(*args, **kwargs):
            prepare(*args, **kwargs)
            result = fn(*args, **kwargs)
            mark("sliding_fused" if kwargs.get("sliding") else label, result)
            return result

        return call

    def mask(r, w, *args, **kwargs):
        mark("projections", r, w)

    def sdpa(q, k, v, **kwargs):
        mark("sliding_concat", q, k, v, kwargs["mask"])

    def global_inputs(q, k, v, r, w, **kwargs):
        mark("projections", q, r, w, kwargs["sinks"])

    def moe_inputs(module, x, **kwargs):
        mark("norms_residual", x)

    def attn_inputs(module, *args, **kwargs):
        mark("norms_residual", args)

    def step(fn):
        def call(ids):
            mark("chunk", ids)
            logits = fn(ids)
            mark("graph_tail")
            return logits

        return call

    def barrier(*args, **kwargs):
        evaluate(*args, **kwargs)
        mark("chunk_eval")

    clear = mx.clear_cache

    def release():
        clear()
        mark("clear")

    snap = telemetry.Snapshot()
    with ExitStack() as stack:

        def install(obj, name, replacement):
            stack.enter_context(patch.object(obj, name, replacement))

        for cls in (GlobalKVCache, GlobalQuantizedKVCache, SlidingRingKVCache):
            install(cls, "update_and_fetch", update(cls.update_and_fetch))
        for obj, name, label, prepare in (
            (language, "banded_additive_mask", "sliding_mask", mask),
            (mx.fast, "scaled_dot_product_attention", "sliding_sdpa", sdpa),
            (fused, "attention", "global", global_inputs),
            (
                PrefillMoE
                if isinstance(engine.lm.model.layers[0].mlp, PrefillMoE)
                else language.SparseMoE,
                "__call__",
                "moe",
                moe_inputs,
            ),
            (language.Attention, "__call__", "projections", attn_inputs),
            (fused.FusedAttention, "__call__", "projections", attn_inputs),
        ):
            install(obj, name, timed(getattr(obj, name), label, prepare))
        install(engine, "_step_logits", step(engine._step_logits))
        install(mx, "eval", barrier)
        install(mx, "clear_cache", release)
        clock = perf_counter()
        result = engine.prefill(ids, progress=True)
    # Exclude the final post-TTFT clear and pre-timer setup.
    times["clear"] -= result["clear_cache_s"]
    times["chunk"] += result["prefill_s"] - sum(times.values())
    for key, visits in (("global", 8), ("moe", 48)):
        assert counts[key] == result["n_chunks"] * visits
    assert counts["sliding_sdpa"] + counts["sliding_fused"] == result["n_chunks"] * 40
    return dict(
        target=target,
        tokens=len(ids),
        bits=engine.kv_bits,
        timing=result,
        seconds=times,
        percent={k: 100 * v / result["prefill_s"] for k, v in times.items()},
        calls=counts,
        vm=snap.finish()["vm"],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--model", action="store_true")
    mode.add_argument("--dense", action="store_true")
    parser.add_argument("--contexts", type=int, nargs="+", default=[32768, 131072])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with GpuLock(), args.out.open("w") as file:

        def save(row):
            print(json.dumps(row), flush=True)
            print(json.dumps(row), file=file, flush=True)

        if args.dense:
            save(dense_peak())
            return
        if not args.model:
            for packed in (False, True):
                for s in (32768, 131072, 262144):
                    save(kernel(s, packed))
            return
        engine = InklingKVAdapter(DEFAULT_MODEL, revision=DEFAULT_REVISION, attention="fused")
        try:
            engine.load()
            for target in args.contexts:
                for bits in (None, 8):
                    engine.kv_bits = bits
                    engine.prefill([1] * 1024)
                    engine.reset()
                    save(profile(engine, target))
                    engine.reset()
        finally:
            engine.close()


if __name__ == "__main__":
    main()
