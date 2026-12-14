"""Compare 4-bit KV distributions on fixed histories, separate from greedy replay."""

import argparse
import json
from pathlib import Path

from bench.adapters import InklingKVAdapter
from bench.io_utils import sha256_tokens
from bench.run import BENCH, DEFAULT_MODEL, DEFAULT_REVISION, GpuLock
from bench.telemetry import git_info


def log_distribution(adapter, ids, n):
    import mlx.core as mx

    adapter._capacity = len(ids) + 16
    adapter.cache = adapter._make_cache()
    try:
        logits = adapter._step_logits(mx.array([ids]))[0, -n:].astype(mx.float32)
        result = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        mx.eval(result)
        return result
    finally:
        adapter.reset()


def drift(ref, test):
    import mlx.core as mx

    kl = mx.sum(mx.exp(ref) * (ref - test), axis=-1)
    agree = mx.argmax(ref, axis=-1) == mx.argmax(test, axis=-1)
    return {"mean_kl_nats": mx.mean(kl).item(), "same_top1": mx.sum(agree).item()}


def measure(adapter, ids, n):
    """Score the last n positions in a single causal forward pass per setting."""

    def distribution(bits, refine):
        adapter.kv_bits = bits
        adapter.kv_fit = refine
        return log_distribution(adapter, ids, n)

    ref = distribution(None, False)
    result = {
        name: drift(ref, distribution(4, refine))
        for name, refine in (("mlx", False), ("fit", True))
    }
    return dict(input_sha256=sha256_tokens(ids), tokens=len(ids), scored=n, **result)


def probe(adapter, text):
    prompts = json.loads((BENCH / "golden_prompts.json").read_text())["prompts"]
    baseline = json.loads((BENCH / "golden_baseline.json").read_text())["results"]
    answers = {entry["id"]: entry["tokens"] for entry in baseline}
    for prompt in prompts:
        tokens = answers[prompt["id"]]
        ids = adapter.encode_chat(prompt["prompt"]) + tokens[:-1]
        yield dict(id=prompt["id"], **measure(adapter, ids, len(tokens)))
    if text:
        ids = adapter.tokenizer.encode(text.read_text(encoding="utf-8"), add_special_tokens=False)
        # Independent non-overlapping histories. Score the last 64 predictions.
        for i in range(0, len(ids) - 1023, 1024):
            yield dict(id=f"text-{i}", **measure(adapter, ids[i : i + 1024], 64))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--text", type=Path, help="also score complete 1024-token blocks of UTF-8 text")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    with GpuLock():
        adapter = InklingKVAdapter(
            DEFAULT_MODEL, revision=DEFAULT_REVISION, attention="fused", kv_group_size=32
        )
        try:
            adapter.load()
            rows = list(probe(adapter, args.text))
        finally:
            adapter.close()
    report = dict(**git_info(), model=DEFAULT_MODEL, revision=DEFAULT_REVISION, rows=rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
