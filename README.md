# mlx-flashkv

mlx-flashkv runs [Inkling 2 Mini](https://huggingface.co/lmstudio-community/Inkling-2-Mini-MLX-4bit) with a **1,048,576-token window** on an Apple M5 Pro Mac mini with 48 GB of unified memory. It splits global and sliding KV, quantizes global KV, samples distant keys during prefill and saves document state to SSD for reuse.

**The first read took about 24 minutes.** With plain 4-bit KV, the real-document benchmark peaked at 28.79 GiB of Metal allocations and recorded zero system swapouts. A follow-up reached its first token in about 2 seconds with the document in memory. **Recall fell to 17/45 at 1M**, including only **2/18 distant joins**. Fitting the window says little about whether the model can connect facts across it.

[Quick start](#quick-start) · [Memory](#memory-at-1m) · [Latency](#latency-at-1m) · [Recall](#recall-on-real-documents) · [Reproduction](#reproduce-the-measurements) · [Design](#how-it-works)

## Quick start

Use Apple silicon with Metal and macOS. The sampled document path targets M5. Install [uv](https://docs.astral.sh/uv/) and [Git LFS](https://git-lfs.com/), then run these commands from the checkout. The fast tests need no model download.

```sh
git lfs install --local
git lfs pull
uv sync --locked --python 3.12
uv run python -m bench.verify fast
```

Try a small SSD round trip. The first model run downloads the pinned 4-bit weights (about 17 GB). Run model commands one at a time. They acquire a shared GPU lock.

```sh
uv run python -m bench.run --engine inkling-kv --ssd-roundtrip \
  --contexts 4096 --decode-tokens 256 --mask-budget-gb 1.5 --kv-bits 8
```

This saves a prompt, generates a warm continuation and replays it with and without SHA-256 verification. Look for `identical=True` and `recall=4/4` in both rows. This synthetic check counts pairs in reasoning too. The benchmark removes scratch snapshots and writes logs under `results/raw/`.

For your own UTF-8 document, leave room in the window for the question and answer.

```sh
mkdir -p kv_cache
uv run python -m bench.document document.txt --snapshot kv_cache/document.kv --direct --max-tokens 256
```

Ask questions interactively or repeat `--question "…"` for independent answers. The first run creates the snapshot. Rerun with the same document and settings to verify and reopen it. Use a fresh path when changing documents.

- The document CLI defaults to `--attention sampled --kv-bits 4`. Weight precision stays fixed. `--kv-bits 8` increases cache memory.
- `--direct` supplies the assistant text header so generation starts in the visible answer channel. `--max-tokens` caps each response.
- Add `--terminal-kv` with the default sampled, plain 4-bit settings to skip unused last-layer outputs on interior chunks. It retains all recurrent passes.

## Memory at 1M

The published runs used an Apple M5 Pro with 48 GB unified memory, macOS 27.2.1 arm64, Python 3.12.16, MLX 0.32.5 and mlx-vlm 0.8.4. The model was `lmstudio-community/Inkling-2-Mini-MLX-4bit` at revision `af9152e595415dd13dce300f88fcadbc845fb659`. Format names below describe global keys and values.

| Global KV | Peak Metal | System swapout pages |
| --- | ---: | ---: |
| 4-bit | 28.79 GiB | 0 |
| 8-bit | 35.81 GiB | 167,075 |
| K8/V4 | 32.80 GiB | 96,232 |
| K4/V8 | 32.80 GiB | 21,316 |
| BF16 | Exceeds capacity | Skipped |

Source — [real-document measurements](results/real_documents.json) and [capacity analysis](REAL_EVAL.md). BF16 global KV alone needs roughly 32 GiB at 1M, leaving too little for weights and workspaces. Peak Metal measures allocations within unified memory. System swapouts can include other applications, so affected runs are unreliable for timing comparisons.

![Peak Metal by context and KV format. Stars mark system swapouts.](docs/memory_vs_context.png)

## Latency at 1M

| Workload | Operation | Time or rate |
| --- | --- | ---: |
| Real documents | Mean first prefill, plain 4-bit | 1,474.46 s (24m 34s) |
| Real documents | Mean first prefill, `--terminal-kv` | 1,419.34 s (23m 39s) |
| Real documents | Mean follow-up to first token, in-memory restore with `--terminal-kv` | 2.08 s |
| Synthetic SSD replay | Direct follow-up to first token, already loaded | 2.01 s |
| Synthetic SSD replay | Verified load of 10.20 GiB snapshot | 3.51 s |
| Synthetic SSD replay | Cold resume through first token, including verified load | 6.07 s |
| Synthetic SSD replay | Direct answer decode | 6.78 tokens/s |

Sources — [real prefill trials](results/real_prefill.json), [control](results/real_documents.json), [synthetic replay](results/phase3b_million.json) and [timing definitions](STATUS.md). Prefill excludes model loading and tokenization. The real runs used 1,048,467 document tokens plus room for a question and response. The synthetic run used 1,048,268 document tokens with the model already warm. Its direct answer found all four pairs. The ordinary response exhausted its budget before giving a visible answer.

The [synchronized profile](REAL_PREFILL.md#full-prefill-profile) timed operations separately on one seed. Barriers raised total time to 1,629.84 s. The shares below describe that run. Other work includes ring updates, KV packing, instrumentation and chunk bookkeeping.

![Global attention took 35.68% of synchronized prefill and mixture-of-experts work took 31.65%.](docs/prefill_breakdown_1m.png)

## Recall on real documents

The corpus contains 12.30M deduplicated tokens from 27 Project Gutenberg books, CPython and Git. **The facts and questions are synthetic.** Each seed embeds inventory numbers and team assignments in real prose and code. A direct question names a depot. A join asks for a team's number, requiring the model to connect distant records. Comparisons ask which of two numbers is larger.

| Global KV | 128K | 256K | 512K | 1M |
| --- | ---: | ---: | ---: | ---: |
| 4-bit | 49/75 | 35/75 | 31/75 | **17/45 (37.8%)** |
| 8-bit | 55/75 | 42/75 | 35/75 | 15/45 |
| K8/V4 | 52/75 | 41/75 | 34/75 | 14/45 |
| K4/V8 | 47/75 | 40/75 | 33/75 | 16/45 |
| BF16 | 49/75 | 41/75 | 32/75 | Skipped |

Source — [real-document scores](results/real_documents.json), summed over seeds using the [six-digit decimal answer protocol](REAL_EVAL.md). Each seed has 15 independent questions. There were five seeds through 512K and three at 1M. The benchmark also scored unrestricted visible answers separately.

At 1M, plain 4-bit got **12/18 direct lookups, 2/18 joins and 3/9 comparisons**. Unrestricted answers also scored 17/45 overall. These tests measure retrieval of inserted facts. They do not establish comprehension of the books or code.

![Decimal recall declines with context length across all tested KV formats.](docs/recall_vs_context.png)

## Reproduce the measurements

Download and tokenize the [pinned sources](bench/real_sources.tsv) once, then run the plain 4-bit control. Use a fresh output directory for each policy. Existing seed files are protected against overwrite.

```sh
uv run python -m bench.real_corpus results/raw/real/corpus
uv run python -m bench.real_eval --context 1048576 --format 4 --out results/raw/control
```

See [REAL_EVAL.md](REAL_EVAL.md#how-to-reproduce) for the full format sweep and aggregation, [REAL_PREFILL.md](REAL_PREFILL.md#experiments-and-reproduction) for paired runs and profiling, and [STATUS.md](STATUS.md) for SSD experiments and historical controls. To regenerate just the figures from committed LFS results, run `uv run python -m bench.charts`.

## How it works

- **Split cache.** Inkling reuses weights across layer visits. The [cache](inkling_kv/cache.py) gives each visit its own state. Eight global visits retain full-history slabs. Forty sliding visits use fixed 1,024-row BF16 rings. Quantized global groups carry a BF16 scale and bias.
- **Sampled prefill.** [Metal kernels](inkling_kv/fused_attention.py) compute relative bias and attention sinks while streaming KV. Sampling bounds work on distant keys while keeping the local bias window, prompt tail and decode dense. Stored state and answers can differ from full attention. The [terminal optimization](inkling_kv/terminal.py) matched every answer token across all 18 paired documents.
- **SSD restore.** The CPU, GPU and file cache share physical memory. Buffered reads can leave file pages resident alongside live arrays. The [reader](inkling_kv/slab_io.py) uses `F_NOCACHE` and parallel `os.preadv` into aligned memory. Workers overlap reads and SHA-256 checks. The main thread hands buffers to MLX through zero-copy DLPack. The CPU still coordinates SSD reads.
- **Session state.** [Snapshots](inkling_kv/SSD_FORMAT.md) retain global KV, physical rings, convolution state, offsets and the pending token. Saves sync a temporary file before atomic replacement. Checksums detect corruption but cannot authenticate a file. Keep snapshots private and load only trusted files.

The harness handles one sequence at a time. It has no request scheduler.

## What did not work

- [Selective prefill](STATUS.md#selective-prefill-and-fitted-4-bit-kv) sped up repetitive synthetic filler by 3.07×. No chunk qualified on the project text sample. Selective took 21.11 s versus 20.93 s sampled.
- [Fitted 4-bit KV](results/phase3b_selective.json) reduced visible direct recall from 4/4 to 0/4 on the same 1M selective test.
- [Asymmetric KV](REAL_EVAL.md) improved on plain 4-bit at 256K. At 1M both variants scored lower and recorded swapouts. They support in-memory evaluation only.
- [One recurrent pass with a shorter attention prefix](REAL_PREFILL.md) took 479.32 s but scored 9/45. The experiment changed both recurrence and attention.
- [Learned cross-pass correction](REAL_PREFILL.md#experiments-and-reproduction) reduced calibration-sequence prediction error by 45.57%. It still scored 9/45 in 498.90 s.
- [Folded two-pass prefill](results/phase3b_folded.json) recovered only 1/4 synthetic pairs at 256K.
- [Adaptive depth](STATUS.md#adaptive-depth-experiment) remains experimental. It saved 16.6% at 256K but matched just 46/256 token positions. Neither run produced a visible pair within budget. There was no 1M trial.

## License

This project is released under the [MIT License](LICENSE).
