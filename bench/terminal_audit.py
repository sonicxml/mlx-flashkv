"""Paired cache payloads and fixed-length continuations after terminal elision."""

import argparse
import json
import tempfile
from pathlib import Path

from bench.io_utils import sha256_tokens
from bench.real_corpus import background
from bench.real_eval import DocumentAdapter
from bench.run import ROOT, GpuLock
from bench.telemetry import Snapshot, git_info


def audit(adapter, ids, path):
    results: list[dict] = []
    for flag in (False, True):
        adapter.terminal_kv = flag
        snap = Snapshot()
        pre = adapter.prefill(ids)
        saved = adapter.save_kv(path)
        out = adapter.decode(256, stop_at_eos=False)
        adapter.reset()
        results.append(
            dict(
                terminal=flag,
                prefill=pre,
                payload=saved["payload_sha256"],
                decode=out,
                telemetry=snap.finish(),
            )
        )
        path.unlink()
    a, b = results
    if (
        a["payload"] != b["payload"]
        or a["decode"]["tokens"] != b["decode"]["tokens"]
        or not b["prefill"]["terminal_writes"]
    ):
        raise RuntimeError("terminal replay failed")
    return dict(length=len(ids), token_sha256=sha256_tokens(ids), runs=results)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--corpus", type=Path, default=Path("results/raw/real/corpus"))
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    root = ROOT / "kv_cache"
    root.mkdir(exist_ok=True)
    with GpuLock(), tempfile.TemporaryDirectory(dir=root) as folder:
        adapter = DocumentAdapter("4")
        try:
            adapter.load()
            ids = background(args.corpus, 65537, 27183)
            rows = []
            for n in (3072, 4097, 65537):
                rows.append(audit(adapter, ids[:n], Path(folder) / "audit.kv"))
                print("Matched payload and 256 tokens", n, flush=True)
        finally:
            adapter.close()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(dict(**git_info(), rows=rows), indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
