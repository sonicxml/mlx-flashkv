"""One prefill/snapshot shared by verified and trust-local cold reloads."""

import os
from pathlib import Path

from bench import telemetry as tm
from bench.needles import grade
from bench.ssd_sweep import sweep
from inkling_kv.slab_io import ReadConfig


def roundtrip(adapter, ids, case, ctx, n, *, threads, chunk_mib, do_sweep):
    import mlx.core as mx

    root = Path(__file__).resolve().parent.parent
    path = root / "kv_cache" / f"roundtrip-{os.getpid()}.kv"
    check_path = path.with_suffix(".check.kv")
    try:
        snap = tm.Snapshot()
        p = adapter.prefill(ids, progress=True)
        prefill_tel = snap.finish()
        snap = tm.Snapshot()
        saved = adapter.save_kv(path)
        save_tel = snap.finish()
        warm = adapter.decode(n, stop_at_eos=False)
        adapter.reset()
        mx.clear_cache()
        raw_sweep = sweep(path) if do_sweep else []
        modes = []
        for verify in (True, False):
            adapter.reset()
            mx.clear_cache()
            tm.mlx_reset_peak()
            snap = tm.Snapshot()
            loaded = adapter.load_kv(
                path, verify=verify, config=ReadConfig(threads, chunk_mib * 1024**2)
            )
            decoded = adapter.decode(n, stop_at_eos=False)
            telemetry = snap.finish()
            text = adapter.tokenizer.decode(decoded["tokens"], skip_special_tokens=False)
            ttft = loaded["seconds"] + decoded["first_decode_s"]
            # Audit a separate restoration after the timed load/decode so checksum
            # work cannot warm memory or delay the measured first token.
            adapter.reset()
            mx.clear_cache()
            adapter.load_kv(path, verify=False, config=ReadConfig(threads, chunk_mib * 1024**2))
            checked = adapter.save_kv(check_path)
            check_path.unlink()
            record = {
                "verify": verify,
                "load": loaded,
                "reloaded_ttft_s": ttft,
                "speedup": p["prefill_s"] / ttft,
                "reloaded_decode_tok_s": decoded["decode_tok_s"],
                "byte_exact": checked["payload_sha256"] == saved["payload_sha256"],
                "token_identical": decoded["tokens"] == warm["tokens"],
                "reloaded_tokens": decoded["tokens"],
                "needle": grade(case, text),
                "text": text,
                "reload_telemetry": telemetry,
            }
            if not record["byte_exact"] or not record["token_identical"]:
                raise RuntimeError(f"SSD correctness gate failed: {record}")
            modes.append(record)
        return {
            "type": "ssd_roundtrip",
            "target_tokens": ctx,
            "prompt_tokens": len(ids),
            "kv_bits": adapter.kv_bits,
            "prefill_s": p["prefill_s"],
            "ttft_s": p["prefill_s"],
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
    finally:
        adapter.reset()
        path.unlink(missing_ok=True)
        check_path.unlink(missing_ok=True)
