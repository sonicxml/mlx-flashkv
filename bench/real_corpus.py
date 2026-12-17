"""Rebuild the frozen background corpus. Only hashes and source URLs enter Git."""

import argparse
import hashlib
import random
import re
import tarfile
import urllib.request
from pathlib import Path

import numpy as np

from bench.run import DEFAULT_MODEL, DEFAULT_REVISION

SOURCES = Path(__file__).with_name("real_sources.tsv")
BLOCK = 4096
MIX = ("books", "python", "books", "git")


HASHES = {
    "books": "cf78188c8207b9957777b4eeb593d4e2197b08e9e621a6229c719acff59a2406",
    "python": "2d4a6c6df172b0bb7af2ea82fa1fc1f8cb6319196159baa1eb09f74909b0d303",
    "git": "d31caf2f62745ea7da80051a86b2f4cc0922b472b39a9b2ef33b652aac0d9365",
}


def fetch(folder):
    folder.mkdir(parents=True, exist_ok=True)
    for line in SOURCES.read_text().splitlines():
        name, digest, url = line.split()
        path = folder / name
        if not path.exists():
            with urllib.request.urlopen(url, timeout=120) as response:
                path.write_bytes(response.read())
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"source changed: {name}, expected {digest}")
        yield path


def sources(paths):
    for path in paths:
        if path.suffix == ".txt":
            text = path.read_text(encoding="utf-8-sig")
            parts = re.split(r"(?im)^\*\*\* (?:START|END) OF .*?\*\*\*.*$", text)
            if len(parts) != 3:
                raise ValueError(f"missing book boundaries: {path}")
            yield "books", parts[1]
            continue
        kind = path.name.split(".")[0]
        with tarfile.open(path) as archive:
            for item in archive:
                name = item.name.partition("/")[2]
                if kind == "python":
                    keep = name.startswith("Lib/") and name.endswith(".py") and "test" not in name
                else:
                    keep = name.endswith(".c") and not name.startswith(("t/", "compat/"))
                if keep and item.isfile() and item.size < 500000:
                    stream = archive.extractfile(item)
                    assert stream
                    yield kind, stream.read().decode(errors="replace")


def distinct(text, seen):
    """Drop boilerplate and near-duplicate paragraphs with shared 12-word runs."""
    for para in re.split(r"\n\s*\n", text):
        words = para.casefold().split()
        if not words or "<|" in para:
            continue
        marks = {
            hashlib.blake2s(" ".join(words[i : i + 12]).encode(), digest_size=12).digest()
            for i in range(max(1, len(words) - 11))
        }
        if len(marks & seen) * 4 >= len(marks):
            continue
        seen.update(marks)
        yield para


def prepare(folder, tokenizer):
    seen = set()
    buffers = {name: [] for name in set(MIX)}
    for kind, text in sources(fetch(folder)):
        clean = "\n\n".join(distinct(text, seen))
        buffers[kind].extend(tokenizer.encode(clean + "\n\n", add_special_tokens=False))
    # No replacement, even when a single group appears twice in the mix.
    for name, ids in buffers.items():
        a = np.asarray(ids[: len(ids) // BLOCK * BLOCK], dtype="<i4").reshape(-1, BLOCK)
        print(name, a.shape, hashlib.sha256(a.tobytes()).hexdigest(), flush=True)
        np.save(folder / f"{name}.npy", a)


def background(folder, length, seed):
    rng = random.Random(seed)
    pools = {}
    for name in sorted(set(MIX)):
        blocks = np.load(folder / f"{name}.npy", mmap_mode="r")
        if hashlib.sha256(blocks.tobytes()).hexdigest() != HASHES[name]:
            raise ValueError(f"wrong corpus hash for {name}")
        indices = list(range(len(blocks)))
        rng.shuffle(indices)
        pools[name] = blocks, indices
    parts = []
    for i in range((length + BLOCK - 1) // BLOCK):
        name = MIX[i % len(MIX)]
        blocks, indices = pools[name]
        if not indices:
            raise ValueError(f"insufficient distinct {name} text")
        parts.append(blocks[indices.pop()])
    return np.concatenate(parts)[:length].tolist()


def main():
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    args = p.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(
        snapshot_download(DEFAULT_MODEL, revision=DEFAULT_REVISION)
    )
    prepare(args.folder, tokenizer)


if __name__ == "__main__":
    main()
