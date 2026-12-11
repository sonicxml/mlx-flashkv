"""Replay golden disagreements with identical prefixes under one model load."""

import json
from pathlib import Path

from bench.adapters import InklingKVAdapter
from bench.run import BENCH, DEFAULT_MODEL, DEFAULT_REVISION, GpuLock


def audit(adapter, rows):
    import mlx.core as mx

    prompts = {
        p["id"]: p["prompt"]
        for p in json.loads((BENCH / "golden_prompts.json").read_text())["prompts"]
    }
    expected = {
        p["id"]: p["tokens"]
        for p in json.loads((BENCH / "golden_baseline.json").read_text())["results"]
    }
    for row in rows:
        if row["type"] != "golden" or row["match"]:
            continue
        name = row["id"]
        tokens = expected[name]
        i = next(j for j, (a, b) in enumerate(zip(tokens, row["tokens"], strict=False)) if a != b)
        ids = adapter.encode_chat(prompts[name])
        result = {
            "prompt": name,
            "index": i,
            "reference_token": tokens[i],
            "fused_token": row["tokens"][i],
        }
        for mode in ("reference", "fused"):
            adapter.set_attention(mode)
            adapter._capacity = len(ids) + len(tokens)
            adapter.cache = adapter._make_cache()
            logits = adapter._step_logits(mx.array([ids]))[0, -1]
            for token in tokens[:i]:
                mx.eval(logits)
                logits = adapter._step_logits(mx.array([[token]]))[0, -1]
            top = mx.argsort(-logits)[:2]
            values = logits[top].astype(mx.float32).tolist()
            result[mode] = {"ids": top.tolist(), "logits": values, "margin": values[0] - values[1]}
            adapter.reset()
        yield result


if __name__ == "__main__":
    import sys

    with GpuLock():
        engine = InklingKVAdapter(DEFAULT_MODEL, revision=DEFAULT_REVISION)
        try:
            engine.load()
            print(
                json.dumps(
                    list(audit(engine, map(json.loads, Path(sys.argv[1]).read_text().splitlines())))
                )
            )
        finally:
            engine.close()
