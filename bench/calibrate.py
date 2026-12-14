"""Train a fixed correction on documentation excluded from the evaluation sources."""

import argparse
import json
import random
import tarfile
from pathlib import Path
from time import perf_counter

import numpy as np

from bench.io_utils import sha256_tokens
from bench.real_corpus import fetch
from bench.real_schedule import UniformAdapter
from bench.run import DEFAULT_MODEL, DEFAULT_REVISION, GpuLock
from bench.telemetry import Snapshot, git_info


def documentation(folder, tokenizer):
    rng = random.Random(302149)
    pools = []
    for path in fetch(folder):
        if path.suffix != ".gz":
            continue
        with tarfile.open(path) as archive:
            files = [
                f
                for f in archive
                if f.isfile()
                and f.name.partition("/")[2].startswith(("Doc/library/", "Documentation/"))
                and f.name.endswith((".rst", ".txt"))
            ]
            rng.shuffle(files)
            ids = []
            for item in files:
                stream = archive.extractfile(item)
                assert stream
                ids.extend(
                    tokenizer.encode(
                        stream.read().decode(errors="replace") + "\n\n", add_special_tokens=False
                    )
                )
                if len(ids) >= 36 * 1024:
                    break
            if len(ids) < 36 * 1024:
                raise ValueError("missing calibration text")
            pools.append(ids)
    a, b = pools
    return [
        token for i in range(36) for pool in (a, b) for token in pool[i * 1024 : (i + 1) * 1024]
    ]


def pairs(adapter, ids):
    import mlx.core as mx

    from inkling_kv.correction import SOURCE, TARGET, unpack

    adapter._capacity = len(ids)
    full = adapter._make_cache()
    adapter.cache = adapter._make_cache()
    layers = [layer.self_attn for layer in adapter.lm.model.layers if not layer.is_sliding]
    try:
        for layer in layers:
            layer.sample_until = len(ids)
        for i in range(0, len(ids), 1024):
            batch = mx.array([ids[i : i + 1024]])
            adapter.lm(inputs=batch, cache=full, skip_logits=True)
            if not i:
                adapter.lm(inputs=batch, cache=adapter.cache, skip_logits=True)
            else:
                adapter.body(batch)
            mx.eval([cl.state for cl in full + adapter.cache])
            if i:
                yield unpack(adapter.cache, SOURCE, 1024), unpack(full, TARGET, 1024)
            if i % (8 * 1024) == 0:
                print("Calibration tokens", i + 1024, flush=True)
    finally:
        for layer in layers:
            layer.sample_until = 0
        adapter.reset()


def calibrate(adapter, ids, path):
    import mlx.core as mx

    from inkling_kv.correction import Correction, duplicate, fit_gram

    hold = []
    gram = cross = sx = sy = 0
    for i, (x, y) in enumerate(pairs(adapter, ids)):
        if i >= 64:
            hold.append((x, y))
            mx.eval(x, y)
            continue
        delta = y.astype(mx.float32) - duplicate(x).astype(mx.float32)
        inputs = x.astype(mx.float32)
        gram = gram + inputs.T @ inputs
        cross = cross + inputs.T @ delta
        sx = sx + mx.sum(inputs, axis=0)
        sy = sy + mx.sum(delta, axis=0)
        mx.eval(gram, cross, sx, sy)
    weight, bias = fit_gram(
        *(np.asarray(a) for a in (gram, cross, sx, sy)), count=65536, penalty=0.05
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as f:
        np.savez(f, weight=weight.astype(np.float16), bias=bias.astype(np.float16))
    projection = Correction.load(path)
    errors = []
    for x, y in hold:
        errors.append(
            [
                mx.mean(mx.square(t.astype(mx.float32) - y.astype(mx.float32))).item()
                for t in (duplicate(x), projection.predict(x))
            ]
        )
    return dict(
        train_tokens=65536,
        validation_tokens=len(hold) * 1024,
        ridge=0.05,
        sha256=projection.sha256,
        bytes=path.stat().st_size,
        errors_copy_corrected=errors,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--corpus", type=Path, default=Path("results/raw/real/corpus"))
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    with GpuLock():
        adapter = UniformAdapter()
        try:
            adapter.load()
            start = perf_counter()
            ids = documentation(args.corpus, adapter.tokenizer)
            snap = Snapshot()
            report = dict(
                **git_info(),
                model=DEFAULT_MODEL,
                revision=DEFAULT_REVISION,
                input_sha256=sha256_tokens(ids),
                **calibrate(adapter, ids, args.weights),
                seconds=perf_counter() - start,
                telemetry=snap.finish(),
            )
        finally:
            adapter.close()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
