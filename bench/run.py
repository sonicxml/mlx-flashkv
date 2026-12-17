"""Phase 1 benchmark CLI.

Examples:
  uv run python -m bench.run --engine mlx-lm --golden --golden-save
  uv run python -m bench.run --engine mlx-lm --needle --contexts 4096,32768 --decode-tokens 128
  uv run python -m bench.run --engine omlx --needle --contexts 4096,32768

Every run takes an exclusive GPU lock (flock) so two model-loading benchmark
processes can never overlap, and writes JSONL to results/raw/.
"""

from __future__ import annotations

import argparse
import datetime as dt
import fcntl
import json
import os
import signal
import sys
import threading
import time
import uuid
from pathlib import Path

from . import telemetry as tm
from .adapters import make_adapter
from .io_utils import sha256_tokens
from .needles import grade, make_case

ROOT = Path(__file__).resolve().parent.parent  # inkling-1m-kv/
BENCH = Path(__file__).resolve().parent
LOCK_PATH = Path(os.path.expanduser("~/.cache/inkling-1m-kv/gpu.lock"))
DEFAULT_MODEL = "lmstudio-community/Inkling-2-Mini-MLX-4bit"
DEFAULT_REVISION = "af9152e595415dd13dce300f88fcadbc845fb659"


def _terminate(signum, frame):
    raise SystemExit(128 + signum)


class GpuLock:
    """Keep the lock inode stable. Closing the descriptor releases flock."""

    def __enter__(self):
        LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
        self.f = open(LOCK_PATH, "a+")
        self.handlers = {}
        try:
            try:
                fcntl.flock(self.f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                self.f.seek(0)
                sys.exit(f"GPU lock held ({LOCK_PATH}): {self.f.read().strip()} — refusing to run.")
            if threading.current_thread() is threading.main_thread():
                for sig in (signal.SIGTERM, signal.SIGHUP):
                    self.handlers[sig] = signal.signal(sig, _terminate)
            self.f.seek(0)
            self.f.truncate()
            self.f.write(
                f"pid={os.getpid()} started={dt.datetime.now(dt.UTC).isoformat()} "
                f"argv={' '.join(sys.argv)}\n"
            )
            self.f.flush()
        except BaseException:
            self._close()
            raise
        return self

    def _close(self):
        try:
            self.f.close()
        finally:
            for sig, handler in self.handlers.items():
                signal.signal(sig, handler)

    def __exit__(self, *args):
        try:
            self.f.seek(0)
            self.f.truncate()
        finally:
            self._close()


def golden_match(record: dict, baseline: dict | None) -> bool:
    return bool(
        baseline
        and record["tokens"]
        and record["sha256"]
        and record["prompt_sha"] == baseline["prompt_sha"]
        and record["tokens"] == baseline["tokens"]
        and record["sha256"] == baseline["sha256"]
    )


def parse_args(argv=None):
    p = argparse.ArgumentParser(prog="bench.run")
    p.add_argument("--engine", choices=["mlx-lm", "mlx", "omlx", "inkling-kv"], default="mlx-lm")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--revision", default=DEFAULT_REVISION)
    p.add_argument("--contexts", default="4096,32768", help="comma list of target prompt tokens")
    p.add_argument("--golden", action="store_true", help="run the 10-prompt greedy golden set")
    p.add_argument(
        "--golden-save", action="store_true", help="(re)write bench/golden_baseline.json"
    )
    p.add_argument("--golden-file", default=str(BENCH / "golden_baseline.json"))
    p.add_argument(
        "--needle", action="store_true", help="context benchmark with multi-needle recall"
    )
    p.add_argument("--ssd-roundtrip", action="store_true")
    p.add_argument(
        "--audit-eos", action="store_true", help="verify rollback and continuation after forced EOS"
    )
    p.add_argument("--ssd-read-threads", type=int, default=4)
    p.add_argument("--ssd-read-chunk-mib", type=int, default=4)
    p.add_argument("--ssd-sweep", action="store_true", help="sweep raw reads at 128K")
    p.add_argument("--needles", type=int, default=4)
    p.add_argument("--decode-tokens", type=int, default=128)
    p.add_argument("--kv-fit", action="store_true", help="refine 4-bit affine groups of 32")
    p.add_argument("--kv-group-size", type=int, choices=(32, 64, 128), default=64)
    p.add_argument("--kv-bits", default="none", choices=["none", "8", "4"])
    p.add_argument(
        "--attention",
        choices=["reference", "fused", "sampled", "folded", "selective"],
        default="reference",
        help="sampled, folded and selective are experimental approximate prefill modes on M5",
    )
    p.add_argument("--prefill-chunk", default="auto")
    p.add_argument("--mask-budget-gb", type=float, default=6.0)
    p.add_argument("--reasoning-effort", default="none")
    p.add_argument(
        "--wired-limit",
        default="recommended",
        help="mx.set_wired_limit: 'recommended' (max_recommended_working_set_size), 'none', or GiB",
    )
    p.add_argument("--no-warmup", action="store_true")
    p.add_argument("--out-dir", default=str(ROOT / "results" / "raw"))
    p.add_argument("--tag", default="")
    return p.parse_args(argv)


def report_config(args: argparse.Namespace) -> dict:
    """Keep reproducible settings without publishing local filesystem paths."""
    config = {k: v for k, v in vars(args).items() if k not in {"golden_file", "out_dir"}}
    if Path(args.model).exists():
        config["model"] = "<local-model>"
    return config


def fmt(v, nd=2):
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    return str(v)


def main(argv=None):
    a = parse_args(argv)
    if a.decode_tokens < 1 or ((a.needle or a.ssd_roundtrip) and not a.contexts.strip(", ")):
        raise ValueError("positive decode count and nonempty context list required")
    if a.attention != "reference" and (a.engine != "inkling-kv" or a.golden_save):
        raise ValueError("custom attention requires inkling-kv and an independent baseline")
    if a.golden and a.engine == "omlx":
        raise ValueError("golden token comparison requires an engine returning token IDs")
    if a.audit_eos and (not a.ssd_roundtrip or a.decode_tokens < 6):
        raise ValueError("--audit-eos requires --ssd-roundtrip and at least six tokens")
    if a.ssd_roundtrip and (a.engine != "inkling-kv" or a.decode_tokens < 2):
        raise ValueError("--ssd-roundtrip requires inkling-kv and at least two decode tokens")
    if a.ssd_roundtrip:
        from inkling_kv.slab_io import ReadConfig

        ReadConfig(a.ssd_read_threads, a.ssd_read_chunk_mib * 1024**2)
    if a.kv_fit and a.engine != "inkling-kv":
        raise ValueError("--kv-fit requires inkling-kv")
    kv_bits = None if a.kv_bits == "none" else int(a.kv_bits)
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    run_id = dt.datetime.now().astimezone().strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]
    out_path = out_dir / f"{run_id}_{a.engine}{('_' + a.tag) if a.tag else ''}.jsonl"
    rows = []

    with GpuLock(), open(out_path, "w") as out:

        def emit(rec):
            rec = {"run_id": run_id, "ts": dt.datetime.now().astimezone().isoformat(), **rec}
            out.write(json.dumps(rec) + "\n")
            out.flush()
            return rec

        with_mlx = a.engine != "omlx"
        config = report_config(a)
        header = {
            "type": "header",
            "engine": a.engine,
            "model": config["model"],
            "revision": a.revision,
            "config": config,
            **tm.git_info(ROOT),
            "machine": tm.machine_info(include_mlx=with_mlx),
        }
        adapter = make_adapter(
            a.engine,
            a.model,
            revision=a.revision,
            kv_bits=kv_bits,
            kv_group_size=a.kv_group_size,
            kv_fit=a.kv_fit,
            prefill_chunk=a.prefill_chunk,
            attention=a.attention,
            mask_budget_gb=a.mask_budget_gb,
            reasoning_effort=a.reasoning_effort,
            wired_limit=a.wired_limit,
            log_path=str(ROOT / "results" / "logs" / f"{run_id}_omlx_server.log"),
        )
        (ROOT / "results" / "logs").mkdir(parents=True, exist_ok=True)
        try:
            snap = tm.Snapshot()
            load_info = adapter.load()
            header["load"] = load_info
            header["load_telemetry"] = snap.finish(
                extra_pid=load_info.get("server_pid"), with_mlx=with_mlx
            )
            emit(header)
            print(
                f"[{run_id}] loaded {a.model} via {a.engine}: {json.dumps(load_info)[:300]}",
                flush=True,
            )

            if not a.no_warmup and with_mlx:
                ids = adapter.encode_chat("Warm up: say hi.")
                adapter.generate(ids, 8)
                adapter.reset()

            # ------------------------------------------------------- golden
            if a.golden:
                spec = json.loads((BENCH / "golden_prompts.json").read_text())
                baseline = None
                gpath = Path(a.golden_file)
                prompt_ids = [item["id"] for item in spec["prompts"]]
                if not prompt_ids or len(set(prompt_ids)) != len(prompt_ids):
                    raise ValueError("golden prompts must have nonempty, unique IDs")
                if not a.golden_save:
                    expected = json.loads(gpath.read_text())["results"]
                    baseline = {r["id"]: r for r in expected}
                    if len(expected) != len(prompt_ids) or set(baseline) != set(prompt_ids):
                        raise ValueError("golden baseline prompt IDs differ")
                results, passed = [], 0
                for item in spec["prompts"]:
                    ids = adapter.encode_chat(item["prompt"])
                    if with_mlx:
                        tm.mlx_reset_peak()
                    snap = tm.Snapshot()
                    r = adapter.generate(
                        ids, spec["max_tokens"], stop_at_eos=True, user_text=item["prompt"]
                    )
                    tel = snap.finish(with_mlx=with_mlx)
                    adapter.reset()
                    toks = r.tokens[: r.eos_index + 1] if r.eos_index is not None else r.tokens
                    if not toks:
                        raise ValueError("empty golden token stream")
                    h = sha256_tokens(toks)
                    rec = {
                        "id": item["id"],
                        "kind": item["kind"],
                        "prompt_sha": sha256_tokens(ids),
                        "prompt_tokens": len(ids),
                        "tokens": toks,
                        "sha256": h,
                        "text": r.text,
                    }
                    status = None
                    if baseline is not None:
                        b = baseline.get(item["id"])
                        status = golden_match(rec, b)
                        passed += int(status)
                    results.append(rec)
                    rows.append(
                        emit(
                            {
                                "type": "golden",
                                **rec,
                                "match": status,
                                "timing": {
                                    k: getattr(r, k)
                                    for k in ("ttft_s", "decode_tok_s", "prefill_tok_s")
                                },
                                "telemetry": tel,
                            }
                        )
                    )
                    print(
                        f"  golden {item['id']:<14} {len(toks):>3} tok  "
                        f"sha={h[:12] if h else '-'}  "
                        f"{'' if status is None else ('PASS' if status else 'FAIL')}  "
                        f"{r.text[:60]!r}",
                        flush=True,
                    )
                if a.golden_save:
                    gpath.write_text(
                        json.dumps(
                            {
                                "created": dt.datetime.now().astimezone().isoformat(),
                                "engine": a.engine,
                                "model": config["model"],
                                "revision": a.revision,
                                "kv_bits": a.kv_bits,
                                "reasoning_effort": a.reasoning_effort,
                                "max_tokens": spec["max_tokens"],
                                "packages": tm.package_versions(),
                                "git_sha": header["git_sha"],
                                "results": results,
                            },
                            indent=1,
                        )
                        + "\n"
                    )
                    print(f"  wrote {gpath}")
                elif baseline is not None:
                    print(f"  golden gate: {passed}/{len(results)} token-identical")
                    emit({"type": "golden_summary", "passed": passed, "total": len(results)})

                    if passed != len(results):
                        raise RuntimeError("golden token comparison failed")

            # ------------------------------------------------------- needle / context
            if a.needle or a.ssd_roundtrip:
                tok = adapter.tokenizer

                def count(s: str, tok=tok) -> int:
                    return len(tok.encode(s, add_special_tokens=False))

                for ctx in [int(x) for x in a.contexts.split(",") if x]:
                    t0 = time.perf_counter()
                    case = make_case(count, ctx, n_needles=a.needles)
                    ids = adapter.encode_chat(case.prompt_text)
                    build_s = time.perf_counter() - t0
                    print(
                        f"  ctx {ctx}: prompt {len(ids)} tok (built in {build_s:.1f}s)", flush=True
                    )
                    if with_mlx:
                        tm.mlx_reset_peak()
                    if a.ssd_roundtrip:
                        from .ssd_roundtrip import roundtrip

                        if a.audit_eos:
                            descriptors = len(os.listdir("/dev/fd"))
                            workers = set(threading.enumerate())
                        rec = roundtrip(
                            adapter,
                            ids,
                            case,
                            ctx,
                            a.decode_tokens,
                            threads=a.ssd_read_threads,
                            chunk_mib=a.ssd_read_chunk_mib,
                            audit_eos=a.audit_eos,
                            do_sweep=a.ssd_sweep and ctx == 131072,
                        )
                        if a.audit_eos:
                            leaked = [
                                t.name
                                for t in set(threading.enumerate()) - workers
                                if t.name.startswith("ThreadPoolExecutor")
                            ]
                            growth = len(os.listdir("/dev/fd")) - descriptors
                            if leaked or growth > 0:
                                raise RuntimeError(
                                    f"SSD leak: {growth} extra descriptors, workers {leaked}"
                                )
                            rec["fd_growth"] = growth
                            rec["leaked_workers"] = leaked
                        rows.append(emit(rec))
                        for mode in rec["reload_modes"]:
                            print(
                                f"    SSD verify={mode['verify']} "
                                f"load {mode['load']['seconds']:.3f}s "
                                f"({mode['load']['gbps']:.2f} GB/s), "
                                f"reloaded TTFT {mode['reloaded_ttft_s']:.3f}s, "
                                f"identical={mode['token_identical']}, "
                                f"recall={mode['needle']['hits']}/{mode['needle']['n']}",
                                flush=True,
                            )
                        continue
                    snap = tm.Snapshot()
                    r = adapter.generate(
                        ids,
                        a.decode_tokens,
                        stop_at_eos=False,
                        user_text=case.prompt_text,
                        **({"progress": True} if with_mlx else {}),
                    )
                    tel = snap.finish(extra_pid=load_info.get("server_pid"), with_mlx=with_mlx)
                    adapter.reset()
                    g = grade(case, r.text)
                    rec = emit(
                        {
                            "type": "context",
                            "target_tokens": ctx,
                            "kv_bits": a.kv_bits,
                            "result": r.to_dict() | {"tokens": r.tokens[:256]},
                            "needle": g,
                            "needle_case": {
                                "needles": case.needles,
                                "depths": case.depths,
                                **case.meta,
                            },
                            "telemetry": tel,
                        }
                    )
                    rows.append(rec)
                    print(
                        f"    -> TTFT {fmt(r.ttft_s)}s  prefill {fmt(r.prefill_tok_s, 0)} tok/s  "
                        f"decode {fmt(r.decode_tok_s)} tok/s  recall {g['hits']}/{g['n']}  "
                        f"metal_peak {fmt(tel.get('metal_peak_gb'))} GiB  "
                        f"rss {fmt(tel['rss_gb'])} GiB  "
                        f"swapout {tel['vm'].get('swapouts')}",
                        flush=True,
                    )
                    print(f"    answer: {r.text[:200]!r}", flush=True)
        finally:
            adapter.close()

    # ------------------------------------------------------- summary table
    ctx_rows = [r for r in rows if r.get("type") == "context"]
    if ctx_rows:
        print(
            "\n| engine | kv | prompt tok | TTFT s | prefill tok/s | decode tok/s | recall "
            "| metal peak GiB | RSS GiB | swapouts | compressions |"
        )
        print("|---|---|---|---|---|---|---|---|---|---|---|")
        for r in ctx_rows:
            res, tel = r["result"], r["telemetry"]
            print(
                f"| {a.engine} | {r['kv_bits']} | {res['prompt_tokens']} | {fmt(res['ttft_s'])} | "
                f"{fmt(res['prefill_tok_s'], 0)} | {fmt(res['decode_tok_s'])} | "
                f"{r['needle']['hits']}/{r['needle']['n']} | {fmt(tel.get('metal_peak_gb'))} | "
                f"{fmt(tel.get('server_rss_gb', tel['rss_gb']))} | {tel['vm'].get('swapouts')} | "
                f"{tel['vm'].get('compressions')} |"
            )
    ssd_rows = [r for r in rows if r.get("type") == "ssd_roundtrip"]
    if ssd_rows:
        print(
            "\n| KV | target | verify | GiB | save s | cold load s | GB/s | "
            "reload TTFT s | speedup | identical | recall |"
        )
        print("|---|---|---|---|---|---|---|---|---|---|---|")
        for r in ssd_rows:
            for mode in r["reload_modes"]:
                print(
                    f"| {r['kv_bits'] or 'bf16'} | {r['target_tokens']} | {mode['verify']} | "
                    f"{r['save']['file_gib']:.3f} | {r['save']['seconds']:.3f} | "
                    f"{mode['load']['seconds']:.3f} | {mode['load']['gbps']:.2f} | "
                    f"{mode['reloaded_ttft_s']:.3f} | {mode['speedup']:.1f}x | "
                    f"{mode['token_identical']} | {mode['needle']['hits']}/{mode['needle']['n']} |"
                )
    print(f"\nJSONL: {out_path}")


if __name__ == "__main__":
    main()
