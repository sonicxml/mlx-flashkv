"""Alternate two committed revisions on the same machine using one probe."""

import argparse
import io
import json
import math
import os
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path
from statistics import median

from bench import telemetry as tm
from bench.run import ROOT, GpuLock
from inkling_kv.slab_io import set_nocache

LIMITS = {
    "prefill_s": 0.05,
    "fixed_tps": 0.05,
    "eos_tps": 0.05,
    "peak_bytes": 0.05,
    "verified_s": 0.10,
    "unverified_s": 0.10,
    "raw_128k_s": 0.10,
}


def compare(pairs: list[dict]) -> dict:
    """Positive change means worse performance. Reject incomplete comparisons."""
    if not pairs:
        raise ValueError("no paired samples")
    sessions = {
        (r["model"], r["revision"], r["prompt_tokens"]) for pair in pairs for r in pair.values()
    }
    if len(sessions) != 1:
        raise RuntimeError("model, revision or prompt length mismatch")
    changes = {}
    failures = []
    noisy = []
    for mode in ("bf16", "8"):
        rows = [[pair[side]["samples"][mode] for pair in pairs] for side in ("base", "candidate")]
        identity = {(s["prompt"], s["digest"]) for side in rows for s in side}
        if len(identity) != 1 or not all(next(iter(identity))):
            raise RuntimeError(f"{mode} prompt or token mismatch")
        changes[mode] = {}
        for key, limit in LIMITS.items():
            series = [[s["metrics"][key] for s in side] for side in rows]
            if not all(math.isfinite(x) and x > 0 for side in series for x in side):
                raise ValueError(f"invalid {key}")
            base, candidate = map(median, series)
            change = (candidate / base - 1) * (-1 if key.endswith("_tps") else 1)
            changes[mode][key] = {"base": base, "candidate": candidate, "regression": change}
            if change > limit and not math.isclose(change, limit):
                failures.append(f"{mode}/{key}")
            if any(
                median(abs(x - median(side)) for x in side) / median(side) > limit
                for side in series
            ):
                noisy.append(f"{mode}/{key}")
    return {"changes": changes, "failures": failures, "noisy": noisy}


def export(ref: str, folder: Path) -> str:
    sha = subprocess.check_output(
        ["git", "rev-parse", "--verify", "--end-of-options", ref + "^{commit}"], text=True, cwd=ROOT
    ).strip()
    data = subprocess.check_output(["git", "archive", sha, "bench", "inkling_kv"], cwd=ROOT)
    with tarfile.open(fileobj=io.BytesIO(data)) as archive:
        archive.extractall(folder, filter="data")
    return sha


def run_pair(root: Path, index: int) -> dict:
    pair = {}
    for side in ("candidate", "base") if index % 2 else ("base", "candidate"):
        print(f"Pair {index + 1} {side}", flush=True)
        output = root / f"{side}.json"
        output.unlink(missing_ok=True)
        subprocess.run(
            [
                sys.executable,
                "-c",
                (ROOT / "bench/perf_probe.py").read_text(),
                str(output),
                str(root / "raw"),
                str(index % 2),
            ],
            check=True,
            cwd=root / side,
        )
        pair[side] = json.loads(output.read_text())
    return pair


def evaluate(root: Path, rounds: int, report: dict) -> None:
    valid = []
    for index in range(rounds + 2):
        pair = run_pair(root, index)
        report["pairs"].append(pair)
        # Noise can invalidate timings, never excuse different output.
        compare(report["pairs"])
        if any(sample["vm"].get("swapouts") != 0 for sample in pair.values()):
            print("Swap activity or missing telemetry, retrying pair", flush=True)
            continue
        valid.append(pair)
        result = compare(valid)
        report.update(result)
        if len(valid) >= rounds and not result["noisy"] and not result["failures"]:
            break
    report["valid_pairs"] = len(valid)
    if len(valid) < rounds or report["noisy"]:
        report["status"] = "inconclusive"
    elif report["failures"]:
        report["status"] = "regression"
    else:
        report["status"] = "pass"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True)
    parser.add_argument("--candidate", default="HEAD")
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.rounds < 2:
        parser.error("at least two alternating pairs required")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        report = {
            "base": export(args.base, root / "base"),
            "candidate": export(args.candidate, root / "candidate"),
            "pairs": [],
            "limits": LIMITS,
            "machine": tm.machine_info(include_mlx=False),
        }
        if report["base"] == report["candidate"]:
            parser.error("choose two different revisions")
        with GpuLock(), (root / "raw").open("wb") as f:
            set_nocache(f.fileno())
            block = os.urandom(8 * 1024**2)
            for _ in range(540):
                f.write(block)
            f.flush()
            os.fsync(f.fileno())
        evaluate(root, args.rounds, report)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            {k: v for k, v in report.items() if k in ("status", "changes", "failures", "noisy")},
            indent=2,
        )
    )
    if report["status"] != "pass":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
