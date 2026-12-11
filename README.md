# mlx-flashkv

Save an Inkling 2 Mini session to SSD and resume generation on Apple silicon without processing the prompt again.

At **130,993 prompt tokens**, the [recorded 8-bit run](results/phase3_ssd_io_opt.json) took **410 seconds** to process the prompt. Restoring the 2.30 GiB snapshot, verifying its contents, and computing the next token took **1.14 seconds**. The restored session matched all 256 tokens from the uninterrupted run.

This is a single-sequence research implementation built on MLX and mlx-vlm. The longest measured context is **128K**. One million tokens is the [design goal](SPEC.md).

[Quick start](#quick-start) · [Session example](#save-and-resume-a-session) · [Measurements](#measurements) · [Snapshot format](inkling_kv/SSD_FORMAT.md) · [Verification](#verification)

## Quick start

Use an Apple silicon Mac with Metal, Python 3.12, [uv](https://docs.astral.sh/uv/) and [Git LFS](https://git-lfs.com/). The snapshot path uses macOS uncached I/O and full device sync. The published runs used 48 GB of unified memory.

From the repository root, install the locked dependencies and run the small tests without downloading weights.

```sh
git lfs install --local
git lfs pull
uv sync --locked --python 3.12
uv run python -m bench.verify fast
```

Then try a 4K prompt with 8-bit global KV. On first use, the benchmark downloads the pinned [4-bit Inkling 2 Mini weights](https://huggingface.co/lmstudio-community/Inkling-2-Mini-MLX-4bit) (about 17 GB). The weight precision is independent of the KV precision.

```sh
uv run python -m bench.run --engine inkling-kv --ssd-roundtrip \
  --contexts 4096 --decode-tokens 256 --mask-budget-gb 1.5 --kv-bits 8
```

The benchmark processes the prompt once, saves a snapshot, and generates a reference continuation. It then reloads twice, first with SHA-256 verification and then with hashing disabled. Look for `identical=True` and `recall=4/4` in both rows. Omit `--kv-bits 8` for BF16.

The CLI removes its scratch snapshots and writes detailed JSONL to `results/raw/`. It takes an exclusive GPU lock. Run benchmarks one at a time.

## Save and resume a session

To keep a snapshot, use the Python adapter directly. This example clears the in-memory cache between saving and restoring. A fresh process can use the same model revision, KV settings and expected prompt hash.

```python
from pathlib import Path

from bench.adapters import InklingKVAdapter
from bench.io_utils import sha256_tokens
from bench.run import DEFAULT_MODEL, DEFAULT_REVISION, GpuLock

path = Path("kv_cache/session.kv")
with GpuLock():
    adapter = InklingKVAdapter(DEFAULT_MODEL, revision=DEFAULT_REVISION, kv_bits=8)
    try:
        adapter.load()
        ids = adapter.encode_chat("Why does the Moon have phases?")
        prompt_hash = sha256_tokens(ids)
        adapter.prefill(ids)
        adapter.save_kv(path)
        adapter.reset()

        adapter.load_kv(path, prompt_sha256=prompt_hash)
        answer = adapter.decode(256)
        tokens = answer["tokens"][: answer["eos_index"]]
        text = adapter.tokenizer.decode(tokens, skip_special_tokens=False)
        print(text.rsplit("<|content_text|>", 1)[-1].removesuffix("<|end_message|>").strip())
    finally:
        adapter.close()
```

Keep the expected prompt hash separately from the snapshot. Verification is enabled by default. Checksums detect corruption, but they do not authenticate the file. Treat snapshots as sensitive session data and load only files you trust.

## How it works

Inkling 2 Mini revisits layers during inference. Each of the 48 visits needs its own state, even when two visits use the same weights.

| State | Storage | What survives a reload |
| --- | --- | --- |
| 40 sliding visits | Fixed 1,024-row BF16 rings | Physical row order and logical position |
| 8 global visits | Preallocated BF16 or affine 8-bit KV | Full history, spare capacity and quantization parameters where applicable |
| Every visit | Four short-convolution slots | The per-visit convolution state |
| Session | Prompt and model identity, pending token | The token already selected by prefill |

[Cache updates](inkling_kv/cache.py) present chronological rows to attention. The [snapshot writer](inkling_kv/ssd_cache.py) saves the backing allocations in their original layout. The [reader](inkling_kv/slab_io.py) fills aligned buffers with parallel positional reads while hashing completed chunks. MLX shares those buffers through DLPack.

## Measurements

These are historical [cold SSD measurements](results/phase3_ssd_io_opt.json) on an Apple M5 Pro with a warmed model. Times exclude weight loading. **Verified load** includes reading, hashing and reconstructing the cache. **Resume** also includes computing the first new decode token.

| Prompt tokens | Global KV | Snapshot | Prefill | Verified load | Resume |
| ---: | :--- | ---: | ---: | ---: | ---: |
| 4,028 | BF16 | 0.316 GiB | 4.88 s | 0.200 s | 0.278 s |
| 4,028 | 8-bit | 0.244 GiB | 5.12 s | 0.173 s | 0.307 s |
| 32,707 | BF16 | 1.191 GiB | 47.00 s | 0.488 s | 0.599 s |
| 32,707 | 8-bit | 0.709 GiB | 51.71 s | 0.347 s | 0.442 s |
| 130,993 | BF16 | 4.191 GiB | 317.76 s | 1.512 s | 1.938 s |
| 130,993 | 8-bit | 2.302 GiB | 410.43 s | 0.874 s | 1.138 s |

At 128K, 8-bit KV reduced snapshot size by 45% and took longer to prefill. The upstream attention implementation still builds a dense relative-position mask. Smaller snapshots alone do not remove that memory or compute cost.

See the [benchmark history](STATUS.md) for memory pressure, baseline comparisons and the reader sweep. [Report provenance](results/README.md) explains the recorded revisions and measurement caveats.

## Verification

| Command | Coverage |
| --- | --- |
| `uv run python -m bench.verify fast` | Ruff, ty, unit tests, generated cache histories and injected failures |
| `uv run python -m bench.verify integration` | Fast suite, ten BF16 golden prompts, both 4K SSD formats, forced EOS rollback and continuation |
| `uv run python -m bench.compare --base BASE --out results/raw/comparison.json` | Alternating runs against a trusted baseline commit, both decode policies and synthetic 128K reads |

Replace `BASE` with the starting commit and commit the candidate before comparing. The comparison runs exported revisions in the current Python environment. It does not run a 128K model prefill.

Token identity compares a restored session with its own warm reference. BF16 and 8-bit generation can differ. Recall checks name–code pairs anywhere before EOS, including reasoning, so it does not establish final-answer quality.

For additional options run `uv run python -m bench.run --help`. The optional oMLX baseline requires a separate installation. Put `omlx` on `PATH` or set `OMLX_BIN` to its executable.
