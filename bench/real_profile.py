"""Synchronized, exclusive Mini prefill profile on a frozen real_eval document."""

import argparse
import json
from collections import Counter, defaultdict
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np

from bench import telemetry as tm
from bench.io_utils import sha256_tokens
from bench.real_eval import SEEDS, DocumentAdapter, make_case
from bench.run import GpuLock

PHASES = ("prelude", "loop1", "loop2", "loop3", "postlude")


def phase(i):
    return PHASES[0 if i < 6 else 1 + (i - 6) // 12]


def useful_pairs(n, offset, prefix):
    """Visible QK/PV pairs per head. Prefix is either dense or sampled."""
    return n * (prefix + offset - max(0, offset - 1023) // 32 * 32) + n * (n + 1) // 2


def profile(adapter, doc):
    import mlx.core as mx
    from mlx_vlm.models.inkling2 import language

    from inkling_kv import GlobalQuantizedKVCache, SlidingRingKVCache
    from inkling_kv import fused_attention as fused
    from inkling_kv.experts import PrefillMoE
    from inkling_kv.prefill import _sample_groups

    seconds = defaultdict(Counter)
    counts = Counter()
    costs = defaultdict(Counter)
    times = defaultdict(Counter)
    evaluate = mx.eval
    start = 0.0
    visit = -1
    chunk = -1
    role = "outer"
    experts = 0
    labels = {}
    linear = {}
    for layer in adapter.lm.model.layers:
        mlp = layer.mlp.original.switch_mlp
        for label in ("up", "gate", "down"):
            proj = getattr(mlp, label + "_proj")
            labels[id(proj)] = label
            linear[type(proj)] = type(proj).__call__

    def mark(label, *arrays):
        nonlocal start
        before = perf_counter()
        if arrays:
            mx.async_eval(*arrays)
        submitted = perf_counter()
        if arrays:
            mx.synchronize()
        now = perf_counter()
        times[label]["build_s"] += before - start
        times[label]["submit_s"] += submitted - before
        times[label]["wait_s"] += now - submitted
        counts[label] += 1
        seconds[role][label] += now - start
        start = now

    def add(label, flops, traffic):
        costs[label]["flops"] += flops
        costs[label]["bytes"] += traffic

    layer_call = language.DecoderLayer.__call__

    def layer_step(layer, x, *args, **kwargs):
        nonlocal visit, role
        visit = (visit + 1) % 48
        role = phase(visit)
        out = layer_call(layer, x, *args, **kwargs)
        mark("residual", out)
        # Four controllers in passes 2 and 3. Two 2304-wide residual updates.
        controllers = 4 if 18 <= visit < 42 else 0
        add(
            "residual",
            controllers * 2 * x.shape[1] * 4 * 2304 * 64,
            4 * x.nbytes + controllers * (3 * x.nbytes + 2 * 4 * 2304 * 64),
        )
        return out

    attn_call = fused.FusedAttention.__call__

    def attention(module, *args, **kwargs):
        mark("residual", args)
        out = attn_call(module, *args, **kwargs)
        mark("projections", out)
        n = out.shape[1]
        width = 3 * 3072 + 2 * 1024 + 384 + 24
        add("projections", 2 * n * 2304 * width, 2304 * width * 9 // 16 + 2 * n * (2304 + width))
        return out

    def wrap_update(fn, label):
        def update(cache, k, v):
            mark("projections", k, v)
            out = fn(cache, k, v)
            mark(label, out, cache.keys, cache.values)
            written = (k.nbytes + v.nbytes) * 5 // 16 if label == "pack" else k.nbytes + v.nbytes
            add(label, 0, k.nbytes + v.nbytes + written)
            return out

        return update

    kernel = fused.attention

    def attend(q, k, v, r, w, **kw):
        mark("projections", q, r, w, kw["sinks"])
        out = kernel(q, k, v, r, w, **kw)
        label = "sliding" if kw["sliding"] else "global"
        mark(label, out)
        offset = kw["offset"]
        n = q.shape[2]
        if kw["sliding"]:
            pairs = sum(min(1024, offset + i + 1) for i in range(n))
            kv_bytes = k.nbytes + v.nbytes
        else:
            cut = max(0, offset - 1023) // 32 * 32
            sampled = _sample_groups(cut) if kw["sampled"] else 0
            prefix = (256 + sampled) * 32 if sampled else cut
            pairs = useful_pairs(n, offset, prefix)
            kv_bytes = (prefix * (3 if sampled else 1) + offset - cut + n) * 1280
        add(
            label,
            4 * 24 * 128 * pairs + 2 * n * 24 * 16 * 1024,
            kv_bytes + q.nbytes + out.nbytes + 4 * n * 24 * 1024,
        )
        return out

    moe_call = PrefillMoE.__call__

    def moe(module, x, **kwargs):
        mark("residual", x)
        out = moe_call(module, x, **kwargs)
        mark("moe_combine", out)
        add("moe_combine", 16 * x.size, 9 * x.nbytes)
        return out

    def expert(module, x, indices, *args, **kwargs):
        nonlocal experts
        name = labels[id(module)]
        if name == "up":
            mark("moe_route", x, indices)
            experts = np.count_nonzero(np.diff(np.asarray(indices))) + 1
            mark("instrumentation")
            add("moe_route", 2 * (x.size // 8) * 128, x.nbytes + x.nbytes // 8 + 2304 * 128 * 2)
        if name == "down":
            mark("moe_activation", x)
            add("moe_activation", 0, 3 * x.nbytes)
        out = linear[type(module)](module, x, indices, *args, **kwargs)
        label = "moe_" + name
        mark(label, out)
        weights = (module.weight.nbytes + module.scales.nbytes) * int(experts) // 128
        add(label, 2 * x.size * out.shape[-1], weights + x.nbytes + out.nbytes)
        return out

    step = adapter._step_logits

    def chunk_step(ids):
        nonlocal chunk, role
        role = "outer"
        chunk += 1
        mark("chunk", ids)
        out = step(ids)
        role = "outer"
        mark("tail_graph")
        return out

    def barrier(*args, **kwargs):
        evaluate(*args, **kwargs)
        mark("chunk_eval")

    tm.mlx_reset_peak()
    snap = tm.Snapshot()
    with ExitStack() as stack:
        for obj, name, fn in (
            (language.DecoderLayer, "__call__", layer_step),
            (fused.FusedAttention, "__call__", attention),
            (fused, "attention", attend),
            (PrefillMoE, "__call__", moe),
            (adapter, "_step_logits", chunk_step),
            (mx, "eval", barrier),
        ):
            stack.enter_context(patch.object(obj, name, fn))
        for cls in linear:
            stack.enter_context(patch.object(cls, "__call__", expert))
        for cls, tag in ((GlobalQuantizedKVCache, "pack"), (SlidingRingKVCache, "ring")):
            stack.enter_context(
                patch.object(cls, "update_and_fetch", wrap_update(cls.update_and_fetch, tag))
            )
        start = perf_counter()
        with adapter.document(doc, progress=True) as stats:
            tel = snap.finish()
    result = stats["prefill"]
    for k, n in (("global", 8), ("sliding", 40), ("moe_down", 48), ("pack", 8)):
        if counts[k] != result["n_chunks"] * n:
            raise ValueError(f"incomplete profile for {k}: {counts}")
    wall = result["prefill_s"]
    overhead = wall - sum(sum(v.values()) for v in seconds.values())
    totals = {label: sum(t.values()) for label, t in times.items()}
    roofs = {}
    for label, c in costs.items():
        t = totals[label]
        roofs[label] = dict(
            **c,
            tflops=c["flops"] / t / 1e12,
            logical_gbps=c["bytes"] / t / 1e9,
            compute_s=c["flops"] / 24.65e12,
            traffic_s=c["bytes"] / 307e9,
        )
    return dict(
        timing=result,
        calls=counts,
        totals=totals,
        percent={k: v / wall * 100 for k, v in totals.items()},
        by_phase=seconds,
        clock=times,
        roofline=roofs,
        unattributed_s=overhead,
        telemetry=tel,
    )


def dispatch(adapter, doc):
    """Time normal lazy graph building and blocking evaluations without extra barriers."""
    import mlx.core as mx

    step = adapter._step_logits
    evaluate = mx.eval
    samples = []

    def build(ids):
        t = perf_counter()
        result = step(ids)
        samples.append(dict(tokens=ids.size, graph_s=perf_counter() - t))
        return result

    def barrier(*args, **kw):
        t = perf_counter()
        evaluate(*args, **kw)
        samples[-1]["eval_s"] = perf_counter() - t

    tm.mlx_reset_peak()
    snap = tm.Snapshot()
    with (
        patch.object(adapter, "_step_logits", build),
        patch.object(mx, "eval", barrier),
        adapter.document(doc, progress=True) as stats,
    ):
        tel = snap.finish()
    return dict(samples=samples, timing=stats["prefill"], telemetry=tel)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dispatch", action="store_true")
    p.add_argument("--context", type=int, default=1048576)
    p.add_argument("--corpus", type=Path, default=Path("results/raw/real/corpus"))
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    with GpuLock():
        adapter = DocumentAdapter("4")
        try:
            adapter.load()
            adapter.generate(adapter.encode_chat("Hello"), 8)
            adapter.reset()
            doc, _, _ = make_case(adapter, args.corpus, args.context, SEEDS[0])
            row = dict(
                **tm.git_info(),
                seed=SEEDS[0],
                context=args.context,
                prompt_sha256=sha256_tokens(doc),
                tokens=len(doc),
                **(dispatch if args.dispatch else profile)(adapter, doc),
            )
        finally:
            adapter.close()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(row, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
