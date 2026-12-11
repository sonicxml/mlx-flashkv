"""Run the fast suite or the pinned Mini golden and cold SSD integration tests."""

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from bench import telemetry as tm
from bench.run import ROOT, GpuLock


def fast() -> None:
    for cmd in (["ruff", "format", "--check"], ["ruff", "check"], ["ty", "check"]):
        subprocess.run(cmd, cwd=ROOT, check=True)
    with GpuLock():
        subprocess.run(
            [
                sys.executable,
                "-W",
                "error::ResourceWarning",
                "-m",
                "unittest",
                "discover",
                "-s",
                "tests",
            ],
            cwd=ROOT,
            check=True,
        )


def validate(rows: list[dict], bits: int | None) -> dict:
    """Require positive evidence for each gate, including both verification modes."""
    snapshots = [r for r in rows if r["type"] == "ssd_roundtrip"]
    if len(snapshots) != 1:
        raise ValueError("expected one roundtrip result")
    r = snapshots[0]
    if bits is None:
        golden = [row for row in rows if row["type"] == "golden"]
        if (
            len(golden) != 10
            or len({row["id"] for row in golden}) != 10
            or not all(row["match"] is True and row["tokens"] for row in golden)
        ):
            raise ValueError("expected ten distinct golden passes")
    if (
        r["kv_bits"] != bits
        or r["target_tokens"] != 4096
        or r["prompt_tokens"] != 4028
        or len(r["warm_tokens"]) != 256
        or not 2 <= r["audited_eos_index"] < 253
    ):
        raise ValueError("incorrect 4K case, token count or missing EOS audit")
    if r["fd_growth"] > 0 or r["leaked_workers"] != []:
        raise ValueError("leaked SSD resources")
    modes = r["reload_modes"]
    if len(modes) != 2 or {m["verify"] for m in modes} != {True, False}:
        raise ValueError("both reload modes required")
    for mode in modes:
        if (
            mode["load"]["verified"] is not mode["verify"]
            or mode["byte_exact"] is not True
            or mode["token_identical"] is not True
            or mode["load"]["payload_sha256"] != r["save"]["payload_sha256"]
            or mode["reloaded_tokens"] != r["warm_tokens"]
        ):
            raise ValueError("checksum or token identity failed")
        if mode["needle"]["hits"] != 4 or mode["needle"]["n"] != 4:
            raise ValueError("expected 4/4 recall")
    regions = [r["prefill_telemetry"], r["save_telemetry"], *(m["reload_telemetry"] for m in modes)]
    if any(t["vm"].get("swapouts") != 0 for t in regions):
        raise ValueError("swapouts or missing swap telemetry")
    return r


def integration(out: Path) -> None:
    results = []
    scratch = ROOT / "kv_cache"
    with tempfile.TemporaryDirectory() as tmp:
        for bits in (None, 8):
            folder = Path(tmp) / str(bits)
            before = tm.vm_stat()
            files = set(scratch.iterdir()) if scratch.exists() else set()
            args = [
                sys.executable,
                "-m",
                "bench.run",
                "--engine",
                "inkling-kv",
                "--ssd-roundtrip",
                "--audit-eos",
                "--contexts",
                "4096",
                "--decode-tokens",
                "256",
                "--mask-budget-gb",
                "1.5",
                "--out-dir",
                str(folder),
            ]
            args.extend(["--golden"] if bits is None else ["--kv-bits", "8"])
            subprocess.run(args, cwd=ROOT, check=True)
            vm = tm.vm_delta(before, tm.vm_stat())
            if vm.get("swapouts") != 0:
                raise RuntimeError(f"swapouts or incomplete counters during integration: {vm}")
            with GpuLock():
                if set(scratch.iterdir()) - files:
                    raise RuntimeError("roundtrip left scratch files")
            (path,) = folder.glob("*.jsonl")
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            r = validate(rows, bits)
            results.append(
                {
                    "run_id": r["run_id"],
                    "vm": vm,
                    "roundtrip": r,
                    "golden": [g["id"] for g in rows if g["type"] == "golden"],
                }
            )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {**tm.git_info(ROOT), "machine": tm.machine_info(False), "runs": results}, indent=2
        )
        + "\n"
    )
    print(f"Integration passed. Report saved to {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tier", choices=["fast", "integration"])
    parser.add_argument("--out", type=Path, default=ROOT / "results/raw/integration.json")
    args = parser.parse_args()
    fast()
    if args.tier == "integration":
        integration(args.out)


if __name__ == "__main__":
    main()
