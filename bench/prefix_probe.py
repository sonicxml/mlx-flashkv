"""Compare independent and shared-prefix prefill on two questions about one document."""

import argparse
import json
import tempfile
import time
from pathlib import Path

from bench import telemetry as tm
from bench.adapters import APPROXIMATE, InklingKVAdapter
from bench.needles import grade, make_case
from bench.run import DEFAULT_MODEL, DEFAULT_REVISION, GpuLock


def measure(adapter, case, ids, label, path):
    import mlx.core as mx

    mx.reset_peak_memory()
    snap = tm.Snapshot()
    start = time.perf_counter()
    p = adapter.prefill(ids, progress=True)
    elapsed = time.perf_counter() - start
    peak = mx.get_peak_memory() / 2**30
    digest = adapter.save_kv(path)["payload_sha256"]
    path.unlink()
    d = adapter.decode(256, stop_at_eos=False)
    telemetry = snap.finish()
    text = adapter.tokenizer.decode(d["tokens"][: d["eos_index"]], skip_special_tokens=False)
    score = grade(case, text)
    print(
        f"{label}  {p['prefill_s']:.3f}s  {p['reused_tokens']} reused  "
        f"{score['hits']}/4  {peak:.2f} GiB  swapouts {telemetry['vm']['swapouts']}",
        flush=True,
    )
    return dict(
        label=label,
        prompt_tokens=len(ids),
        prefill=p,
        prefill_wall_s=elapsed,
        prefill_peak_gib=peak,
        payload_sha256=digest,
        decode=d,
        needle=score,
        telemetry=telemetry,
    )


def probe(adapter, target, path):
    case = make_case(lambda s: len(adapter.tokenizer.encode(s, add_special_tokens=False)), target)
    a = adapter.encode_chat(case.prompt_text)
    b = adapter.encode_chat(case.prompt_text + " Give the pairs in alphabetical order by name.")
    common = next(i for i, (u, v) in enumerate(zip(a, b, strict=False)) if u != v)
    adapter.reset()
    reserve = 4096
    # Match allocation sizes so even unused rows participate in the byte check.
    adapter._capacity = common + reserve
    fresh = measure(adapter, case, b, "fresh B", path)
    adapter.reset()
    with adapter.shared_prefix(a[:common], reserve=reserve):
        build = measure(adapter, case, a, "build A", path)
        changed = measure(adapter, case, b, "shared B", path)
        repeat = measure(adapter, case, a, "shared A", path)
    adapter.reset()
    rows = [fresh, build, changed, repeat]
    exact = all(
        x["payload_sha256"] == y["payload_sha256"]
        and x["decode"]["tokens"] == y["decode"]["tokens"]
        for x, y in ((fresh, changed), (build, repeat))
    )
    return dict(
        target_tokens=target,
        common_tokens=common,
        reserve=reserve,
        rows=rows,
        exact=exact,
        speedup=fresh["prefill"]["prefill_s"] / changed["prefill"]["prefill_s"],
        wall_speedup=fresh["prefill_wall_s"] / changed["prefill_wall_s"],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attention", choices=("fused", *APPROXIMATE), default="fused")
    parser.add_argument("--kv-bits", type=int, choices=(8,))
    parser.add_argument("--contexts", type=int, nargs="+", default=[4096])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with GpuLock(), tempfile.TemporaryDirectory(prefix="inkling-prefix-") as directory:
        adapter = InklingKVAdapter(
            DEFAULT_MODEL, revision=DEFAULT_REVISION, attention=args.attention, kv_bits=args.kv_bits
        )
        try:
            adapter.load()
            adapter.generate(adapter.encode_chat("Hello"), 8)
            cases = []
            report = dict(
                **tm.git_info(),
                machine=tm.machine_info(),
                model=DEFAULT_MODEL,
                revision=DEFAULT_REVISION,
                attention=args.attention,
                kv_bits=args.kv_bits,
                cases=cases,
            )
            for target in args.contexts:
                case = probe(adapter, target, Path(directory) / "probe.kv")
                cases.append(case)
                args.out.parent.mkdir(parents=True, exist_ok=True)
                args.out.write_text(json.dumps(report, indent=2) + "\n")
                if not case["exact"]:
                    raise RuntimeError("cache bytes or tokens diverged")
                if any(row["telemetry"]["vm"].get("swapouts") != 0 for row in case["rows"]):
                    raise RuntimeError("swap invalidated the comparison")
        finally:
            adapter.close()


if __name__ == "__main__":
    main()
