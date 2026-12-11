"""Run this same probe inside each exported revision via bench.compare."""

import json
import sys
import tempfile
import time
from pathlib import Path
from statistics import median

from bench import telemetry as tm
from bench.adapters import InklingKVAdapter
from bench.io_utils import sha256_tokens
from bench.needles import make_case
from bench.run import DEFAULT_MODEL, DEFAULT_REVISION, GpuLock
from inkling_kv.slab_io import ReadConfig, read_slab, reader_pool


def synthetic(path: Path, packed: bool) -> float:
    """Read v1 slab sizes for 130,993 prompt rows plus 1,024 decode slots."""
    import fcntl

    rows = 130993 + 1024
    parts = [rows * 1024, rows * 32, rows * 32] if packed else [(rows + 1) * 2048]
    sizes = [4]
    for visit in range(48):
        sizes.extend((parts if visit % 6 == 5 else [2**21]) * 2)
        sizes.extend([12288, 12288, 27648, 27648])
    config = ReadConfig()
    with path.open("rb", buffering=0) as f, reader_pool(config) as pool:
        fcntl.fcntl(f.fileno(), 48, 1)
        slabs = []
        offset = 1024**2
        start = time.perf_counter()
        try:
            for size in sizes:
                slab, _ = read_slab(f.fileno(), offset, size, config, pool)
                slabs.append(slab)
                offset += (size + 16383) // 16384 * 16384
            return time.perf_counter() - start
        finally:
            for slab in slabs:
                slab.close()


def measure(a: InklingKVAdapter, ids: list[int], path: Path) -> dict:
    tm.mlx_reset_peak()
    prefill = a.prefill(ids)
    saved = a.save_kv(path)
    a.reset()
    readings = {True: [], False: []}
    rates = {}
    digest = None
    for i in range(6):
        verify = i % 2 == 0
        stats = a.load_kv(path, verify=verify)
        readings[verify].append(stats["seconds"])
        if i >= 4:
            stop = i == 5
            d = a.decode(128, stop_at_eos=stop)
            if len(d["tokens"]) != 128 or not d["decode_tok_s"]:
                raise RuntimeError("expected 128 decoded tokens for both policies")
            h = sha256_tokens(d["tokens"])
            if digest is not None and h != digest:
                raise RuntimeError("stopping policies disagree")
            digest = h
            rates["eos_tps" if stop else "fixed_tps"] = d["decode_tok_s"]
        a.reset()
    return {
        "digest": digest,
        "prompt": sha256_tokens(ids),
        "load_samples": readings,
        "save_s": saved["seconds"],
        "metrics": {
            "prefill_s": prefill["prefill_s"],
            "verified_s": median(readings[True]),
            "unverified_s": median(readings[False]),
            "peak_bytes": tm.mlx_peak_memory(),
            **rates,
        },
    }


def probe(raw: Path, reverse: bool) -> dict:
    with GpuLock(), tempfile.TemporaryDirectory() as folder:
        before = tm.vm_stat()
        samples: dict[str, dict] = {}
        order = (8, None) if reverse else (None, 8)
        for bits in order:
            times = [synthetic(raw, bool(bits)) for _ in range(3)]
            samples[str(bits or "bf16")] = {"raw_samples": times}
        a = InklingKVAdapter(DEFAULT_MODEL, revision=DEFAULT_REVISION, mask_budget_gb=1.5)
        try:
            a.load()
            a.generate(a.encode_chat("Warm up: say hi."), 8)
            a.reset()
            case = make_case(lambda s: len(a.tokenizer.encode(s, add_special_tokens=False)), 4096)
            ids = a.encode_chat(case.prompt_text)
            for bits, sample in zip(order, samples.values(), strict=True):
                a.kv_bits = bits
                sample.update(measure(a, ids, Path(folder) / "probe.kv"))
                sample["metrics"]["raw_128k_s"] = median(sample["raw_samples"])
        finally:
            a.close()
        return {
            "samples": samples,
            "vm": tm.vm_delta(before, tm.vm_stat()),
            "model": DEFAULT_MODEL,
            "revision": DEFAULT_REVISION,
            "prompt_tokens": len(ids),
        }


if __name__ == "__main__":
    Path(sys.argv[1]).write_text(json.dumps(probe(Path(sys.argv[2]), sys.argv[3] == "1")))
