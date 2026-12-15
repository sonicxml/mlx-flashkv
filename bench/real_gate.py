"""Check one complete 4-bit candidate against the frozen full-depth document runs."""

import argparse
import hashlib
import json
import math
from pathlib import Path

from bench.real_report import replay_inputs, report
from bench.run import ROOT

BASELINE = ROOT / "results" / "real_documents.json"
DIGEST = "56b3221620aa33c418e6ab469457483644bf9c9e0823b91bf9e5973bd5b3902f"


def baseline():
    data = BASELINE.read_bytes()
    if hashlib.sha256(data).hexdigest() != DIGEST:
        raise ValueError("restore the original LFS document report before comparing")
    return [r for r in json.loads(data)["runs"] if r["format"] == "4"]


def identity(row):
    return (
        row["git_sha"],
        row["format"],
        row["attention"],
        row.get("schedule", "full"),
        row.get("terminal_kv", False),
        row.get("correction_sha256"),
    )


def compare(rows):
    control = baseline()
    expected = {(r["target"], r["seed"]): r for r in control}
    if len(rows) != len(expected) or {(r["target"], r["seed"]) for r in rows} != expected.keys():
        raise ValueError("need every 4-bit document exactly once")
    if len({identity(r) for r in rows}) != 1 or rows[0]["format"] != "4":
        raise ValueError("cannot combine revisions, formats or schedules")
    paired = []
    for r in rows:
        ref = expected[r["target"], r["seed"]]
        if (
            r["prompt_sha256"] != ref["prompt_sha256"]
            or r["document_tokens"] != ref["document_tokens"]
        ):
            raise ValueError("document differs from baseline")
        if r["machine"] != ref["machine"]:
            raise ValueError("machine or environment differs from control")
        t = r["telemetry"]
        peak, swaps = t["metal_peak_gb"], t["vm"]["swapouts"]
        if not (
            math.isfinite(peak)
            and peak > 0
            and type(swaps) is int
            and swaps >= 0
            and math.isfinite(r["build"]["prefill"]["prefill_s"])
            and 0 < r["build"]["prefill"]["prefill_s"] <= r["prefill_telemetry"]["wall_s"] + 0.001
            and t["metal_peak_gb"] >= r["prefill_telemetry"]["metal_peak_gb"] > 0
            and swaps >= r["prefill_telemetry"]["vm"]["swapouts"] >= 0
        ):
            raise ValueError("missing or invalid measurement")
        free = decimal = 0
        for a, b in zip(r["questions"], ref["questions"], strict=True):
            if a["suffix"] != b["suffix"]:
                raise ValueError("question differs from baseline")
            free += a["decode"]["tokens"] == b["decode"]["tokens"]
            decimal += a["number_tokens"] == b["number_tokens"]
        paired.append(
            dict(
                context=r["target"],
                seed=r["seed"],
                free_identical=free,
                decimal_identical=decimal,
                first_token_identical=(
                    r["build"]["prefill"]["first_token"] == ref["build"]["prefill"]["first_token"]
                ),
            )
        )
    summary = report(rows)
    checks = {}
    for cur, ref in zip(summary, report(control), strict=True):
        checks[str(cur["context"])] = {
            f"{mode}_{stat}": cur[mode]["all"][stat] >= ref[mode]["all"][stat]
            for mode in ("free", "decimal")
            for stat in ("mean", "worst")
        }
    longest = summary[-1]
    gates = dict(
        recall=all(all(c.values()) for c in checks.values()),
        under_600s=max(longest["times_s"]) < 600,
        peak_at_most_30_gib=max(s["peak_metal_gib"] for s in summary) <= 30,
        zero_swapouts=all(s["swapouts"] == 0 for s in summary),
    )
    return dict(
        baseline_sha256=DIGEST,
        summary=summary,
        paired=paired,
        recall_checks=checks,
        gates=gates,
        passed=all(gates.values()),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--corpus", type=Path, default=Path("results/raw/real/corpus"))
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    rows = [json.loads(f.read_text()) for f in sorted(args.folder.glob("*.json"))]
    result = compare(rows)
    replay_inputs(rows, args.corpus)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(result["gates"])
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
