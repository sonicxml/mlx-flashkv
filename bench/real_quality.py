"""Greedy goldens vs the independent baseline and teacher-forced KL vs fused BF16."""

import argparse
import json
from pathlib import Path

from bench.fit_probe import drift, log_distribution
from bench.io_utils import sha256_tokens
from bench.real_corpus import background
from bench.real_eval import FORMATS, DocumentAdapter
from bench.run import BENCH, DEFAULT_MODEL, DEFAULT_REVISION, GpuLock, golden_match
from bench.telemetry import git_info


def select(adapter, mode):
    adapter.reset()
    adapter.kv_bits, adapter.value_bits, adapter.kv_group_size = FORMATS[mode]


def compare(adapter, ids, n):
    select(adapter, "bf16")
    ref = log_distribution(adapter, ids, n)
    result = {}
    for name in FORMATS:
        if name != "bf16":
            select(adapter, name)
            result[name] = drift(ref, log_distribution(adapter, ids, n))
    return dict(input_sha256=sha256_tokens(ids), tokens=len(ids), scored=n, metrics=result)


def probe(adapter, folder):
    spec = json.loads((BENCH / "golden_prompts.json").read_text())
    baseline = json.loads((BENCH / "golden_baseline.json").read_text())["results"]
    answers = {entry["id"]: entry for entry in baseline}
    for prompt in spec["prompts"]:
        ids = adapter.encode_chat(prompt["prompt"])
        expected = answers[prompt["id"]]
        if sha256_tokens(ids) != expected["prompt_sha"]:
            raise ValueError("golden prompt drift")
        greedy = {}
        for mode in FORMATS:
            select(adapter, mode)
            out = adapter.generate(ids, spec["max_tokens"])
            tokens = out.tokens
            record = dict(
                prompt_sha=sha256_tokens(ids), tokens=tokens, sha256=sha256_tokens(tokens)
            )
            greedy[mode] = dict(**record, match=golden_match(record, expected))
        print(prompt["id"], [name for name, v in greedy.items() if v["match"]], flush=True)
        seq = expected["tokens"]
        yield dict(id=prompt["id"], greedy=greedy, **compare(adapter, ids + seq[:-1], len(seq)))
    ids = background(folder, 16384, 90023)
    for i in range(0, len(ids), 1024):
        yield dict(id=f"text-{i}", **compare(adapter, ids[i : i + 1024], 64))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--corpus", type=Path, default=Path("results/raw/real/corpus"))
    p.add_argument("--uniform", action="store_true")
    p.add_argument("--terminal-kv", action="store_true")
    p.add_argument("--correction", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.correction and not args.uniform:
        p.error("KV correction requires the uniform schedule")
    with GpuLock():
        if args.uniform:
            from bench.real_schedule import UniformAdapter

            adapter = UniformAdapter(args.correction)
        else:
            adapter = DocumentAdapter("bf16")
        if args.terminal_kv and args.uniform:
            p.error("terminal KV requires the full schedule")
        adapter.terminal_kv = args.terminal_kv
        try:
            adapter.load()
            rows = list(probe(adapter, args.corpus))
        finally:
            adapter.close()
    report = dict(
        **git_info(),
        uniform=args.uniform,
        terminal_kv=args.terminal_kv,
        correction_sha256=getattr(getattr(adapter, "correction", None), "sha256", None),
        model=DEFAULT_MODEL,
        revision=DEFAULT_REVISION,
        formats=FORMATS,
        rows=rows,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
