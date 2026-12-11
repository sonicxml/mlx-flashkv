"""One prefill/snapshot shared by verified and trust-local cold reloads."""

import tempfile
import time
from contextlib import ExitStack
from pathlib import Path

from bench import telemetry as tm
from bench.needles import grade
from bench.ssd_sweep import sweep
from inkling_kv.slab_io import ReadConfig


def roundtrip(adapter, ids, case, ctx, n, *, threads, chunk_mib, do_sweep):
    root = Path(__file__).resolve().parent.parent / "kv_cache"
    root.mkdir(exist_ok=True)
    config = ReadConfig(threads, chunk_mib * 1024**2)
    with ExitStack() as stack:
        scratch = stack.enter_context(tempfile.TemporaryDirectory(dir=root))
        stack.callback(adapter.reset)
        path = Path(scratch) / "roundtrip.kv"
        check_path = path.with_suffix(".check.kv")
        snap = tm.Snapshot()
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
