"""One prefill/snapshot shared by verified and trust-local cold reloads."""

import tempfile
import time
from contextlib import ExitStack
from pathlib import Path

from bench import telemetry as tm
from bench.needles import grade
from bench.ssd_sweep import sweep
from inkling_kv.slab_io import ReadConfig


def check_eos(adapter, path: Path, check_path: Path, tokens: list[int], prompt: int) -> int:
    """Force a previously unseen token to end generation inside the pipeline."""
    index = next((i for i in range(2, len(tokens) - 3) if tokens[i] not in tokens[:i]), None)
    if index is None:
        raise RuntimeError("no distinct interior token for EOS audit")
    adapter.load_kv(path)
    adapter.decode(index + 1, stop_at_eos=False)
    reference = adapter.save_kv(check_path)
    adapter.reset()
    adapter.load_kv(path)
    original = adapter.eos_ids
    try:
        adapter.eos_ids = {tokens[index]}
        ended = adapter.decode(index + 3)
    finally:
        adapter.eos_ids = original
    if (
        ended["eos_index"] != index
        or ended["tokens"] != tokens[: index + 1]
        or len(adapter.cache) != 48
        or any(cl.caches[0].offset != prompt + index for cl in adapter.cache)
    ):
        raise RuntimeError("EOS changed token stream or visit offsets")
    if adapter.save_kv(check_path)["payload_sha256"] != reference["payload_sha256"]:
        raise RuntimeError("EOS rollback changed physical KV or conv state")
    if adapter.decode(4, stop_at_eos=False)["tokens"] != tokens[index : index + 4]:
        raise RuntimeError("invalid continuation after EOS")
    adapter.reset()
    return index


def roundtrip(adapter, ids, case, ctx, n, *, threads, chunk_mib, do_sweep, audit_eos=False):
    root = Path(__file__).resolve().parent.parent / "kv_cache"
    root.mkdir(exist_ok=True)
    config = ReadConfig(threads, chunk_mib * 1024**2)
    with ExitStack() as stack:
        scratch = stack.enter_context(tempfile.TemporaryDirectory(dir=root))
        stack.callback(adapter.reset)
        path = Path(scratch) / "roundtrip.kv"
        check_path = path.with_suffix(".check.kv")
        snap = tm.Snapshot()
        case_vm = snap.vm_before
        p = adapter.prefill(ids, progress=True)
        prefill_tel = snap.finish()
        tm.mlx_reset_peak()
        snap = tm.Snapshot()
        saved = adapter.save_kv(path)
        save_tel = snap.finish()
        warm = adapter.decode(n, stop_at_eos=False)
        adapter.reset()
        raw_sweep = sweep(path) if do_sweep else []
        modes = []
        for verify in (True, False):
            tm.mlx_reset_peak()
            snap = tm.Snapshot()
            start = time.perf_counter()
            loaded = adapter.load_kv(path, verify=verify, config=config)
            load_wall = time.perf_counter() - start
            decoded = adapter.decode(n, stop_at_eos=False)
            telemetry = snap.finish()
            answer = decoded["tokens"][: decoded["eos_index"]]
            text = adapter.tokenizer.decode(answer, skip_special_tokens=False)
            ttft = load_wall + decoded["first_decode_s"]
            # Audit a separate restoration after the timed load/decode so checksum
            # work cannot warm memory or delay the measured first token.
            adapter.reset()
            adapter.load_kv(path, verify=verify, config=config)
            checked = adapter.save_kv(check_path)
            adapter.reset()
            check_path.unlink()
            record = {
                "verify": verify,
                "load": loaded,
                "reloaded_ttft_s": ttft,
                "speedup": p["prefill_s"] / ttft,
                "reloaded_decode_tok_s": decoded["decode_tok_s"],
                "byte_exact": checked["payload_sha256"] == saved["payload_sha256"],
                "token_identical": len(decoded["tokens"]) == n
                and decoded["tokens"] == warm["tokens"],
                "reloaded_tokens": decoded["tokens"],
                "needle": grade(case, text),
                "text": text,
                "reload_telemetry": telemetry,
            }
            if not record["byte_exact"] or not record["token_identical"]:
                raise RuntimeError(f"SSD correctness gate failed: {record}")
            modes.append(record)
        eos_index = (
            check_eos(adapter, path, check_path, warm["tokens"], len(ids)) if audit_eos else None
        )
        return {
            "type": "ssd_roundtrip",
            "audited_eos_index": eos_index,
            "target_tokens": ctx,
            "prompt_tokens": len(ids),
            "kv_bits": adapter.kv_bits,
            "prefill_s": p["prefill_s"],
            "ttft_s": p["prefill_s"],
            "case_vm": tm.vm_delta(case_vm, tm.vm_stat()),
            "warm_decode_tok_s": warm["decode_tok_s"],
            "save": saved,
            "warm_tokens": warm["tokens"],
            "prefill_telemetry": prefill_tel,
            "save_telemetry": save_tel,
            "sweep": raw_sweep,
            "reload_modes": modes,
            "ttft_definition": "load + first new decode; independent byte audit excluded",
            **modes[0],
        }
