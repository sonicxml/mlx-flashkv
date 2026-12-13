"""Full-context document ingestion, independent questions and cold replay."""

import argparse
import json
import tempfile
import time
from pathlib import Path
from typing import Any

from bench import telemetry as tm
from bench.adapters import InklingKVAdapter
from bench.document import DIRECT, final_answer, split_chat
from bench.io_utils import sha256_tokens
from bench.needles import grade, make_case
from bench.run import DEFAULT_MODEL, DEFAULT_REVISION, ROOT, GpuLock


def prompts(adapter, target, seed, decode):
    def count(s):
        return len(adapter.tokenizer.encode(s, add_special_tokens=False))

    case = make_case(count, target, seed=seed, overhead_tokens=1)
    body = case.prompt_text.removesuffix(case.question).removesuffix("\n\n")
    doc, encode = split_chat(adapter, body)
    a = encode(case.question)
    b = encode(
        "What are all four access codes? Output only Name: number pairs, in name order.",
        direct=True,
    )
    # Shorten only the introductory filler, keeping the chat header and every
    # inserted fact. The longest prompt plus its answer fills the window.
    excess = len(doc) + max(len(a), len(b)) + decode - target
    prefix = 64
    if excess < 0 or prefix + excess >= len(doc) // 8:
        raise ValueError("insufficient introductory filler for the requested budget")
    del doc[prefix : prefix + excess]
    actual = adapter.tokenizer.decode(doc, skip_special_tokens=False)
    if any(f"{name}'s access code is {code}." not in actual for name, code in case.needles.items()):
        raise ValueError("a document fact was lost")
    return case, doc, a, b, excess


def ask(adapter, case, doc, suffix, decode, *, label, direct=False):
    tm.mlx_reset_peak()
    snap = tm.Snapshot()
    start = time.perf_counter()
    p = adapter.prefill(doc + suffix)
    wall = time.perf_counter() - start
    print(
        f"{label}  {len(suffix)} appended  {wall:.3f}s including validation, "
        f"decoding {decode} tokens",
        flush=True,
    )
    d = adapter.decode(decode, stop_at_eos=False)
    telemetry = snap.finish()
    output = adapter.tokenizer.decode(d["tokens"][: d["eos_index"]], skip_special_tokens=False)
    answer = final_answer((DIRECT if direct else "") + output)
    score = grade(case, output)
    visible = grade(case, answer)
    print(
        f"{label}  {d['decode_tok_s']:.2f} tok/s  pre-EOS {score['hits']}/4  "
        f"final {visible['hits']}/4  swapouts {telemetry['vm']['swapouts']}",
        flush=True,
    )
    return dict(
        label=label,
        direct=direct,
        suffix_tokens=len(suffix),
        prompt_tokens=len(doc) + len(suffix),
        prefill=p,
        prefill_wall_s=wall,
        decode=d,
        telemetry=telemetry,
        needle=score,
        final_needle=visible,
        final_text=answer,
    )


def probe(adapter, target, seed, decode, folder, *, out):
    start = time.perf_counter()
    case, doc, a, b, trimmed = prompts(adapter, target, seed, decode)
    report: dict[str, Any] = dict(
        **tm.git_info(),
        machine=tm.machine_info(),
        model=DEFAULT_MODEL,
        revision=DEFAULT_REVISION,
        target=target,
        seed=seed,
        decode_tokens=decode,
        attention=adapter.attention,
        kv_bits=adapter.kv_bits,
        group=adapter.kv_group_size,
        kv_fit=adapter.kv_fit,
        document_tokens=len(doc),
        prompt_sha256=sha256_tokens(doc),
        trimmed_filler_tokens=trimmed,
        needles=case.needles,
        depths=case.depths,
        preparation_s=time.perf_counter() - start,
    )
    print(
        f"Document {len(doc)}, questions {len(a)} / {len(b)}, "
        f"answer budget {decode}, window {target}",
        flush=True,
    )

    def record(**values):
        report.update(values)
        tmp = out.with_suffix(".tmp")
        tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        tmp.replace(out)

    path = folder / "doc.kv"
    before = tm.vm_stat()
    tm.mlx_reset_peak()
    snap = tm.Snapshot()
    with adapter.document(doc, snapshot=path, progress=True) as build:
        record(build=build, build_telemetry=snap.finish())
        print(
            f"Build {build['prefill']['prefill_s']:.2f}s  "
            f"save {build['save']['seconds']:.2f}s  "
            f"peak {report['build_telemetry']['metal_peak_gb']} GiB",
            flush=True,
        )
        first = ask(adapter, case, doc, a, decode, label="first")
        record(first=first)
        record(changed=ask(adapter, case, doc, b, decode, label="changed", direct=True))
        repeat = ask(adapter, case, doc, a, decode, label="repeat")
        record(repeat=repeat, repeat_exact=repeat["decode"]["tokens"] == first["decode"]["tokens"])
    modes = []
    for verify in (True, False):
        tm.mlx_reset_peak()
        snap = tm.Snapshot()
        with adapter.document(doc, snapshot=path, verify=verify) as stats:
            load_tel = snap.finish()
            result = ask(adapter, case, doc, a, decode, label=f"reload verify={verify}")
        # Re-load for the physical tensor audit after the timed continuation.
        check_path = folder / "replay.kv"
        with adapter.document(doc, snapshot=path, verify=verify):
            checked = adapter.save_kv(check_path)
        check_path.unlink()
        modes.append(
            dict(
                verify=verify,
                stats=stats,
                load_telemetry=load_tel,
                result=result,
                ready_to_first_s=stats["ready_s"] + result["prefill_wall_s"],
                checked_payload_sha256=checked["payload_sha256"],
                byte_exact=checked["payload_sha256"] == build["save"]["payload_sha256"],
                token_exact=result["decode"]["tokens"] == first["decode"]["tokens"],
            )
        )
        record(reloads=modes, case_vm=tm.vm_delta(before, tm.vm_stat()))
    if not report["repeat_exact"] or not all(x["byte_exact"] and x["token_exact"] for x in modes):
        raise RuntimeError("document replay diverged")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--context", type=int, default=32768)
    p.add_argument("--attention", choices=("sampled", "selective"), default="sampled")
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--decode", type=int, default=256)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--kv-fit", action="store_true", help="refine 4-bit affine groups of 32")
    args = p.parse_args()
    if args.context < 4096 or args.context > 1048576 or args.decode < 128:
        p.error("expected 4K to 1M context and at least 128 decode tokens")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    root = ROOT / "kv_cache"
    root.mkdir(exist_ok=True)
    with GpuLock(), tempfile.TemporaryDirectory(dir=root) as folder:
        adapter = InklingKVAdapter(
            DEFAULT_MODEL,
            revision=DEFAULT_REVISION,
            kv_fit=args.kv_fit,
            attention=args.attention,
            kv_bits=4,
            kv_group_size=32,
        )
        try:
            adapter.load()
            adapter.generate(adapter.encode_chat("Hello"), 8)
            adapter.reset()
            probe(adapter, args.context, args.seed, args.decode, Path(folder), out=args.out)
        finally:
            adapter.close()


if __name__ == "__main__":
    main()
