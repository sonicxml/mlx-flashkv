# mlx-flashkv

**One million tokens on a 48 GB Mac.** The [real-document benchmark](REAL_EVAL.md) mixes 27 books and two codebases. Plain 4-bit KV with sampled attention averaged **24m 34s** for 1M ingestion across three seeds, peaked at 28.79 GiB Metal and recorded zero system swapouts. It answered **17/45** questions correctly, including only **2/18** distant joins. These results do not establish reliable million-token comprehension.

The [full-depth optimization](REAL_PREFILL.md) cut that mean to **23m 39s** while matching every generated answer token across all 18 documents. Two strategies under ten minutes scored only 9/45 each. No candidate met both goals.

See the [full comparison](results/real_documents.json) for 87 runs at 128K through 1M. The earlier [repetition experiment](results/phase3b_selective.json) used synthetic filler. Its speedup did not transfer to project text.

In an earlier synthetic SSD replay test on M5 Pro, [the full-window test](results/phase3b_million.json) processed a 1,048,268-token document in 24m 7s. Adding the question and generation used all 1,048,576 positions. The 10.20 GiB SSD snapshot reopened with verification in 3.51s. A direct follow-up on the loaded document reached its first token in 2.01s and returned four correct name–code pairs. Peak Metal was 28.42 GiB, with zero system swapouts.

This is one synthetic test using sampled attention and 4-bit KV. The ordinary question found all four pairs in reasoning but ran out of its 256-token budget before a visible answer. Use [direct output](#ask-questions-about-a-long-document) for the short-answer workflow. All 256 tokens of the ordinary response matched on both verified and unverified SSD replay. See [limitations](#limitations-and-roadmap) before relying on approximate inference.

[Measured results](#measured-results) · [Quick start](#quick-start) · [Python example](#save-and-resume-a-session) · [Verification](#verification) · [Roadmap](#limitations-and-roadmap)

## Why Apple Silicon needs a different I/O path

MiniMax’s [MFlashKV](https://github.com/MiniMax-AI/MFlashKV) tackles SSD-backed KV storage on accelerators including NVIDIA Hopper. On Apple Silicon, the GPU, CPU and macOS file cache all draw from the same physical memory. A buffered load of a multi-gigabyte snapshot can leave file pages resident alongside the live KV arrays. With the model already loaded, that extra pressure can trigger compression or swap.

Two decisions shape the restore path. First, instead of a buffered `mx.load()` of a safetensors file, the reader requests uncached I/O and fills the buffers that MLX will use. Second, worker threads issue OS reads and compute hashes without calling MLX, avoiding contention over Metal work. The main thread imports the buffers through zero-copy DLPack. **Zero-copy refers to the handoff to MLX**. The CPU still coordinates reads from SSD.

## Architecture

1. **Split KV cache · implemented.** Inkling 2 Mini reuses weights across layer visits. Each visit needs independent state. The [cache](inkling_kv/cache.py) preallocates full-history slabs for 8 global visits and keeps 40 sliding visits in fixed 1,024-row BF16 rings. Global KV supports BF16 and affine 4-bit or 8-bit values with a BF16 scale and bias per group. The [adapter](bench/adapters.py) sets and restores the Metal wired limit and clears unused allocator memory after prefill.
2. **SSD snapshots · implemented.** The generic [slab reader](inkling_kv/slab_io.py) uses `F_NOCACHE` and parallel `os.preadv` into page-aligned anonymous memory. By default, per-tensor and whole-payload SHA-256 checks overlap reads. The [Inkling snapshot layer](inkling_kv/ssd_cache.py) restores the physical rings, global allocations, convolution state, logical positions and pending token. Saves sync a temporary file before atomically replacing the destination. See the [v1 format](inkling_kv/SSD_FORMAT.md).
3. **Fused Metal attention · experimental.** The [Metal kernels](inkling_kv/fused_attention.py) compute relative bias and the query-dependent sink while streaming BF16 or packed 4-bit and 8-bit global KV. On M5, [prefill](inkling_kv/prefill.py) also fuses sliding attention and [expert reduction](inkling_kv/experts.py). Add `--attention fused` to an `inkling-kv` run. Reference stays the default because fused passed 9/10 greedy goldens.
4. **Sampled global prefill · approximate.** Select `--engine inkling-kv --attention sampled` on M5 to bound work over distant keys. This changes long-prompt outputs. It keeps the bias window, trailing prompt chunks and decode dense, but stored KV can differ from full attention. [Sampled snapshots](inkling_kv/SSD_FORMAT.md) require a matching policy and chunk size.
5. **Two-pass prefill · research only.** On M5, `--attention folded` skips one loop pass on sampled body chunks. [It lost three of four pairs at 256K](results/phase3b_folded.json). Keep the default for reference output.
6. **Shared document prefix.** [Reuse complete chunks](#ask-several-questions-about-one-document) across serial questions. With 8-bit full-history fused attention at 128K, the first question took 159.58 seconds. A follow-up took 1.74 seconds versus 161.99 seconds independently, with matching cache payloads and 256 tokens.

The project handles one sequence at a time. It uses MLX for execution, mlx-vlm for model loading and forward passes, and a Transformers tokenizer. It provides cache management and benchmarking, with no serving or request scheduling layer.

## Measured results

At 256K with 8-bit KV, [fused prefill](results/phase3b_residual_fusion.json) took **416.07 s** and [sampled prefill](results/phase3b_sampled_coverage.json) took **305.22 s**. Both peaked at **23.06 GiB** Metal and recalled 4/4 pairs. Only 50 of 256 greedy token IDs matched at the same positions. Use full attention when token drift is unacceptable. See [the benchmark history](STATUS.md) for the two earlier sampling policies that lost recall.

The earlier [Phase 3B measurements](results/phase3b_fused_attention.json) extend cold reload to 256K. The 8-bit run took **1,151.36 s** to prefill, peaked at **24.74 GiB** Metal and decoded at **15.96 tokens/s**. Verified restore took **1.625 s** at 2.92 GB/s and resumed in **1.850 s**. Both reload modes were byte-exact, matched 256/256 tokens and recalled 4/4 with zero reload swapouts. Prefill recorded **39,589 system swapouts**. See [the scaling table and gate details](STATUS.md#phase-3b-experimental-fused-global-attention).

The earlier [reference cold SSD runs](results/phase3_ssd_io_opt.json) used an Apple M5 Pro with 48 GB unified memory, macOS 27.2.1 arm64, Python 3.12.16, MLX 0.32.5 and mlx-vlm 0.8.4.

- **Model** — [lmstudio-community/Inkling-2-Mini-MLX-4bit](https://huggingface.co/lmstudio-community/Inkling-2-Mini-MLX-4bit), revision `af9152e595415dd13dce300f88fcadbc845fb659`. Both KV formats use the same 4-bit weights.
- **Generation** — warmed model and kernels, automatic prefill chunks, 1.5 GiB mask budget, recommended wired limit, four needles and 256 greedy decode tokens.
- **Storage** — four readers, 4 MiB chunks. Prompt lengths below are actual token counts. Prefill starts with empty KV and excludes weight loading. Both load columns include cache reconstruction. Verified resume includes verified load and the first new decode step beyond the saved pending token.

| Prompt tokens | Global KV | Snapshot | Prefill | Load without hashes | Verified load | Verified resume |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: |
| 4,028 | BF16 | 0.316 GiB | 4.88 s | 0.085 s | 0.200 s | 0.278 s |
| 4,028 | 8-bit | 0.244 GiB | 5.12 s | 0.081 s | 0.173 s | 0.307 s |
| 32,707 | BF16 | 1.191 GiB | 47.00 s | 0.158 s | 0.488 s | 0.599 s |
| 32,707 | 8-bit | 0.709 GiB | 51.71 s | 0.122 s | 0.347 s | 0.442 s |
| 130,993 | BF16 | 4.191 GiB | 317.76 s | 0.388 s | 1.512 s | 1.938 s |
| 130,993 | 8-bit | 2.302 GiB | 410.43 s | 0.320 s | 0.874 s | 1.138 s |

At 128K the verified MLX handoff took **5.4 ms** in both formats. Without hashing, end-to-end loads reached **11.61 GB/s for BF16** and **7.73 GB/s for 8-bit**. The smaller 8-bit file loaded sooner despite the lower rate, though its initial prefill took longer. SHA-256 dominated verified loads. The [timing breakdown and reader sweep](STATUS.md) separate raw I/O from reconstruction and hashing.

All 12 reload cases passed a separate byte-exact audit, matched **256/256** warm tokens at the same KV precision and scored **4/4** on the recorded needle check. The system recorded **zero swapouts** during those reload windows. The [report guide](results/README.md) maps these historical runs to source revisions. The [later integration run](results/verification_integration.json) exercised both formats at 4K with stricter recall and stopping checks.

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

To reproduce the full table, replace `--contexts 4096` with `--contexts 4096,32768,131072` and add `--ssd-sweep`. Run once per KV format and keep the 1.5 GiB mask budget. Each 128K prefill takes several minutes. An earlier BF16 run exhausted Metal memory with a 6 GiB budget.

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

## Ask questions about a long document

From the project root, pass a UTF-8 text file. Choose a new snapshot
path on a volume with at least 11 GiB free for a million-token session.

```sh
uv run python -m bench.document document.txt \
  --snapshot kv_cache/document.kv --direct --max-tokens 256
```

The first run processes the document and saves it. Type questions at
the prompt or pass one or more `--question` arguments. Each question
starts from the same document, with no previous answers in context.
A blank line exits. Repeat the command to verify and reload the file.
Keep the document and snapshot together. The loader checks the token
hash, model, KV format and sampling policy. Use a new snapshot path
when the document or settings change. Only open trusted snapshots.

The command defaults to sampled attention and 4-bit global KV with
32-value groups. Both can affect answers. `--direct` supplies the
assistant text header so generation can start with a visible answer.
Omit it for normal model formatting. Budget the question, chat template
and output inside the 1,048,576-position window. The command rejects
overflow. It never truncates your document. The first run reserves
4,096 positions plus the output budget in the saved allocation, within
which follow-ups also need at least 1,024 spare rows. The model's
position limit still applies even when capacity is larger.

Use `--terminal-kv` with the default sampled 4-bit document settings to skip unused last-layer work on interior chunks. This option keeps the existing snapshot format and all three recurrent passes. It cannot be combined with `--kv-fit`.

The following legacy experiment applies to highly repetitive inputs only.

```sh
uv run python -m bench.document document.txt --attention selective \
  --snapshot kv_cache/selective.kv --direct --max-tokens 256
```

It runs one of three recurrent passes on familiar chunks and uses a smaller
sample of distant keys. Every position remains in the cache. New token pairs
and longer runs of new text trigger the usual three passes. The last 1,024
document positions and short questions use full history. This approximation
requires M5 and 4-bit KV in groups of 32. Use the document API for reuse.
The generic shared-prefix API cannot resume the novelty detector.

The independent `--kv-fit` option refines 4-bit scales and codes in the same
storage budget. It reduced average divergence from BF16 on short
inputs. With selective prefill it lost two visible pairs at 128K and all
four at 1M. Avoid it for long-document retrieval. Both options can
change answers. Leave them off for the original sampled document policy.

For the adapter API, `InklingKVAdapter.document(ids, snapshot=path)`
builds or loads the checkpoint. Inside that context pass the full
document-plus-question IDs to `generate`. The document ends at its
own prefill boundary and includes its own dense tail. Its output can
differ from processing the combined prompt in one call. Use
`shared_prefix` below for comparison with a fresh, unsplit prompt.

Reproduce the [full-window audit](results/phase3b_million.json) with
`uv run python -m bench.document_probe --context 1048576 --out results/raw/million.json`.
Add `--attention selective` and optionally `--kv-fit` with separate output files
to reproduce the [faster runs](results/phase3b_selective.json).
This synthetic test writes a temporary snapshot and a separate byte
audit copy. Allow 22 GiB free for the two files.

## Ask several questions about one document

Use a loaded `InklingKVAdapter` under the same GPU lock as above. Supply
the common **token IDs after chat formatting**. Each call still takes the
full prompt. This example uses two different questions and returns to the
first. Use `attention="fused"` for full-history attention.

```python
a = adapter.encode_chat(document + "\n\nWhich cities are mentioned?")
b = adapter.encode_chat(document + "\n\nWhich dates are mentioned?")
shared = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
with adapter.shared_prefix(a[:shared], reserve=4096):
    first = adapter.generate(a, 256)
    second = adapter.generate(b, 256)
    again = adapter.generate(a, 256)
```

The first question pays full prefill cost. Subsequent calls reuse whole
chunks, validate the reused IDs and replay the suffix. Leave at least one
token after the aligned boundary for logits. Sampled and folded modes also
exclude the final 1,024 tokens from eligibility. Reserve covers the suffix
beyond the supplied common prefix plus at least 1,024 decode slots or
`max_tokens + 1`, whichever is larger. A mismatch or overflow raises an
error. Use serial calls on one adapter and keep its configuration fixed.
`reset()` drops the checkpoint. Exiting the context retains the latest
sequence. A snapshot saves that sequence alone.

`result.extra["reused_tokens"]` counts skipped prompt rows. Prefill throughput
counts only rows actually processed. Reproduce the [same-mode comparison](results/phase3b_prefix_reuse.json)
with `uv run python -m bench.prefix_probe --kv-bits 8 --contexts 32768 131072 --out results/raw/reuse.json`.
This benchmark writes and removes temporary snapshots to compare the entire
payload. Their I/O is outside prefill timing.

## Verification

| Command | Coverage |
| --- | --- |
| `uv run python -m bench.verify fast` | Ruff, ty, unit tests, generated cache histories and injected failures |
| `uv run python -m bench.verify integration` | Fast suite, ten BF16 golden prompts, both 4K SSD formats, forced EOS rollback and continuation |
| `uv run python -m bench.compare --base BASE --out results/raw/comparison.json` | Alternating runs against a trusted baseline commit, both decode policies and synthetic 128K reads |

Replace `BASE` with the starting commit and commit the candidate before comparing. The comparison runs exported revisions in the current Python environment. It does not run a 128K model prefill.

Token identity compares a restored session with its own warm reference. BF16, 8-bit and 4-bit generation can differ. Recall checks name–code pairs anywhere before EOS, including reasoning, so it does not establish final-answer quality.

For additional options run `uv run python -m bench.run --help`. The optional oMLX baseline requires a separate installation. Put `omlx` on `PATH` or set `OMLX_BIN` to its executable.

## Repository layout

| Path | Contents |
| --- | --- |
| [inkling_kv/](inkling_kv/) | KV storage, model patching, generic slab I/O and Inkling snapshots |
| [bench/](bench/) | Model adapters, benchmark CLI, telemetry, recall prompts and verification gates |
| [tests/](tests/) | Cache histories, snapshot corruption and failure cases, benchmark checks |
| [results/](results/) | Recorded measurements and provenance under Git LFS |
| [SPEC.md](SPEC.md) and [STATUS.md](STATUS.md) | Memory calculations, design constraints and experiment history |

## Limitations and roadmap

**Full global attention still takes quadratic prefill time.** Fused, sampled and folded modes use 1,024-token auto chunks. For 8-bit KV the full-history projection is 65.45 minutes at 1M. Sampled mode caps the zero-bias prefix at 96K keys per query head. Beyond 272K prefix keys some positions can be omitted by every head sharing the same KV. The measured 512K run peaked at 27.36 GiB Metal. The [measured 8-bit 1M runs](REAL_EVAL.md) averaged 25.01 minutes at 35.81 GiB and encountered system swapouts.

**Raw read estimates cover global KV only.** At [17 KiB per token](SPEC.md), one million tokens need 17.4 GB of 8-bit global KV including scales and biases. At the roughly 10–11.4 GB/s seen in the 128K raw read sweep, the data transfer alone would take about 1.5–2 seconds. This extrapolation excludes verification, other session state and decode. The 1M document control uses 4-bit KV with 32-value groups.

**Quality remains open.** The document command supports independent questions on the same saved prefix. The benchmark establishes recall on individual synthetic prompts. It does not measure broader comprehension, general instruction following or perplexity. The 256K and 512K direct responses returned the correct pairs but missed the requested alphabetical ordering.
