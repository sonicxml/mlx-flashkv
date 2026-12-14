"""Validate complete, paired seed sets before summarizing real document runs."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean
from types import SimpleNamespace

from bench.io_utils import sha256_tokens
from bench.real_corpus import HASHES
from bench.real_eval import BUDGET, FORMATS, SEEDS, make_case, score, tasks
from bench.run import DEFAULT_MODEL, DEFAULT_REVISION

COUNTS = {"lookup": 6, "join": 6, "maximum": 3}


def validate(row):
    target, seed = row["target"], row["seed"]
    keys, values, group = FORMATS[row["format"]]
    expected = list(SEEDS[: 3 if target == 1048576 else 5])
    if (
        row["git_dirty"]
        or not row["git_sha"]
        or row["seeds"] != expected
        or seed not in expected
        or row["model"] != DEFAULT_MODEL
        or row["revision"] != DEFAULT_REVISION
        or row["corpus"] != HASHES
        or row["protocol"] != "decimal-and-free-v1"
        or (row["key_bits"], row["value_bits"], row["group"]) != (keys, values, group)
        or row["budget"] != BUDGET
    ):
        raise ValueError("invalid model, precision, protocol, revision or seed")
    records, questions = tasks(seed)
    if row["records"] != [list(r) for r in records]:
        raise ValueError("document facts changed")
    n = row["document_tokens"]
    if n + max(len(q["suffix"]) for q in row["questions"]) + BUDGET != target:
        raise ValueError("invalid window")
    if row["build"]["prefill"]["reused_tokens"] or row["build"]["prefill"]["prefill_s"] <= 0:
        raise ValueError("expected independent positive-time ingestion")
    for q, (kind, depths, question, expected_code) in zip(row["questions"], questions, strict=True):
        answer = str(expected_code)
        if (
            (q["kind"], q["depths"], q["question"], q["answer"]) != (kind, depths, question, answer)
            or q["prefill"]["reused_tokens"] != n
            or len(q["number_tokens"]) != 2
            or q["hit"] is not (q["number"] == answer)
            or q["free_hit"] is not score(q["output"], answer, q["decode"]["eos_index"] is not None)
        ):
            raise ValueError("question or score mismatch")
    for field, flag in (("hits", "hit"), ("free_hits", "free_hit")):
        if row[field] != {
            k: sum(q[flag] for q in row["questions"] if q["kind"] == k) for k in COUNTS
        }:
            raise ValueError("invalid totals")


def rates(rows, field):
    result = {}
    for kind, den in {**COUNTS, "all": sum(COUNTS.values())}.items():
        hits = [sum(r[field].values()) if kind == "all" else r[field][kind] for r in rows]
        result[kind] = dict(
            per_seed=hits, denominator=den, mean=mean(hits) / den, worst=min(hits) / den
        )
    return result


def summarize(rows):
    if sorted(r["seed"] for r in rows) != sorted(rows[0]["seeds"]):
        raise ValueError("incomplete or duplicate seeds")
    rows = sorted(rows, key=lambda r: SEEDS.index(r["seed"]))
    times = [r["build"]["prefill"]["prefill_s"] for r in rows]
    telemetry = [r["telemetry"] for r in rows]
    questions = [q for r in rows for q in r["questions"]]
    generated = sum(len(q["decode"]["tokens"]) - 1 for q in questions)
    decode_s = sum(q["decode"]["decode_s"] for q in questions)
    swaps = [t["vm"]["swapouts"] for t in telemetry]
    return dict(
        context=rows[0]["target"],
        format=rows[0]["format"],
        seeds=rows[0]["seeds"],
        decimal=rates(rows, "hits"),
        free=rates(rows, "free_hits"),
        times_s=times,
        prefill_s=mean(times),
        tok_s=sum(r["document_tokens"] for r in rows) / sum(times),
        free_tps=generated / decode_s if decode_s else None,
        free_truncated=sum(q["decode"]["eos_index"] is None for q in questions),
        mean_question_s=mean(q["question_wall_s"] for q in questions),
        peak_metal_gib=max(t["metal_peak_gb"] for t in telemetry),
        peak_rss_gib=max(t["peak_rss_gb"] for t in telemetry),
        swapouts=sum(swaps),
        global_gib=max(r["cache"]["kv_global_alloc_gb"] for r in rows),
    )


def report(rows):
    docs, groups = {}, defaultdict(list)
    for row in rows:
        validate(row)
        key = row["target"], row["seed"]
        fingerprint = row["prompt_sha256"], [q["suffix"] for q in row["questions"]]
        if docs.setdefault(key, fingerprint) != fingerprint:
            raise ValueError("unpaired documents or question tokens")
        groups[row["target"], row["format"]].append(row)
    if not groups:
        raise ValueError("no cases")
    return [summarize(groups[key]) for key in sorted(groups)]


def replay_inputs(rows, folder):
    """Recreate model inputs independently and score only actual emitted tokens."""
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer

    path = snapshot_download(DEFAULT_MODEL, revision=DEFAULT_REVISION)
    tokenizer = AutoTokenizer.from_pretrained(path)
    if tokenizer is None:
        raise ValueError("missing tokenizer")
    config = json.loads((Path(path) / "config.json").read_text())
    gen = Path(path) / "generation_config.json"
    generation = json.loads(gen.read_text()) if gen.exists() else {}
    eos = generation.get("eos_token_id", config.get("eos_token_id"))
    stops = set(eos if isinstance(eos, list) else [eos])
    adapter = SimpleNamespace(tokenizer=tokenizer, reasoning_effort="none")
    expected = {}
    for row in rows:
        key = row["target"], row["seed"]
        if key not in expected:
            doc, questions, _ = make_case(adapter, folder, *key)
            expected[key] = sha256_tokens(doc), [q["suffix"] for q in questions]
        if expected[key] != (row["prompt_sha256"], [q["suffix"] for q in row["questions"]]):
            raise ValueError("input failed independent reconstruction")
        for q in row["questions"]:
            ids = q["decode"]["tokens"]
            end = next((i for i, t in enumerate(ids) if t in stops), None)
            if (
                len(ids) != (BUDGET if end is None else end + 1)
                or end != q["decode"]["eos_index"]
                or tokenizer.decode(ids[:end], skip_special_tokens=False) != q["output"]
                or tokenizer.decode(q["number_tokens"], skip_special_tokens=False) != q["number"]
                or len(q["number"]) != 6
                or not q["number"].isascii()
                or not q["number"].isdigit()
            ):
                raise ValueError("invalid answer token stream")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--corpus", type=Path, default=Path("results/raw/real/corpus"))
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    rows = [json.loads(f.read_text()) for f in sorted(args.folder.glob("*.json"))]
    results = dict(summary=report(rows), runs=rows)
    replay_inputs(rows, args.corpus)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
