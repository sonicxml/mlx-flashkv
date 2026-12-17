# Benchmark history

These measurements document the implementation at each stage. See the [README](README.md) for current commands and the [report guide](results/README.md) for revision IDs. Earlier recall scores counted codes anywhere in the generated text. The current grader checks name–code pairs before EOS.

## Benchmark hardware
- Apple M5 Pro, 48 GB unified memory, macOS 27.2.1 arm64
- Metal `max_recommended_working_set_size` 37.44 GiB (40.2 GB); `iogpu.wired_limit_mb` = 0 (default)

## Model (benchmark target)
- **`lmstudio-community/Inkling-2-Mini-MLX-4bit` @ `af9152e595415dd13dce300f88fcadbc845fb659`**, 17.27 GB (16 GiB) on disk
- Quantization (same scheme as the official checkpoint): routed experts **NVFP4** (gs16) in layers 0–19 and **MXFP8** (gs32) in layers 20–23; attention, embeddings and LM head **4-bit affine gs64**
- Real config: 24 physical layers, hidden 2304, 24 Q heads / 8 KV heads, head_dim 128, 128 experts (top-8), sliding window 1024, loop `core_start=6, core_end=18, num_passes=3` → **48 layer visits**

## Reference engine
- **mlx-lm 0.32.2 has no Inkling 2 support.** `inkling2_loop` isn't a model type there.
- The working MLX implementation is **mlx-vlm 0.8.4** (`mlx_vlm/models/inkling2/`), now a project dependency. It's also what oMLX uses (its own pinned mlx-vlm 0.8.1).
- `bench` treats `--engine mlx-lm` as an alias for `MlxAdapter`. That adapter drives the mlx-vlm language model directly with our own chunked prefill and greedy decode loop.

## Inkling cache code (mlx-vlm 0.8.4)
Files under `mlx_vlm/models/`:
- `inkling2/config.py`: `TextConfig.layer_indices` expands the loop to 0–5, then (6–17)×3, then 18–23 = 48 visits. `layer_is_sliding(i)` uses `local_layer_ids`; global layers are **5, 11, 17, 23**.
- **Global visits (8):** visit indices 5, 11, 17, 23, 29, 35, 41, 47. Layer 5 runs once, layers 11 and 17 run 3× each (inside the loop), and layer 23 runs once. **Every visit gets its own cache** (`TextModel` raises an error if the counts don't match), so looped layers keep 3 separate KV caches.
- `inkling2/language.py`: `LanguageModel.make_cache()` builds one `CacheList(AttentionSinkKVCache(window), ArraysCache(4))` per visit, with `window=1024` for sliding visits and `None` for global ones. `ArraysCache(4)` holds the short-conv (sconv) state.
- `cache.py`: `AttentionSinkKVCache(KVCache)` stores K/V in chronological order plus a zero "sink" row. `Attention.__call__` adds relative-position logits through `banded_additive_mask` (`inkling/language.py`), and global layers apply log-scaling on queries (`log_scaling_n_floor=8192`).
- KV budget: 8 global visits × 8 KV heads × 128 × 2 (K,V) × 2 B = **32 KB/token in bf16** (32 GB at 1M), or about 17 KB/token at 8-bit.

**Storage and attention constraints**
1. **The attention mask is a dense array.** `banded_additive_mask` builds a full bf16 additive mask of shape `[B, 24 heads, chunk, S]` for every global visit. At 1M context with 2048-token chunks that's about 100 GB; at 128K it's about 12.9 GB. The harness keeps it inside `--mask-budget-gb` (default 6) by shrinking the prefill chunk. The real fix is a fused relative-bias attention kernel that computes the bias in-kernel.
2. **The global cache grows by concatenation.** When `AttentionSinkKVCache` runs out of room, it concatenates the whole history (steps of 256), so prefill copy traffic is O(N²/chunk) and memory briefly doubles. oMLX instead logs "Reserved prefill capacity for N tokens across 8 caches". Phase 2 should preallocate.
3. **8-bit KV is only allowed on global visits.** Sliding caches raise `NotImplementedError` in `to_quantized`. `--kv-bits 8` swaps the 8 global visits to `QuantizedKVCache`; at 4K it works with 4/4 recall (experimental).
4. **The template always emits a thinking block.** Even at `reasoning_effort="none"` ("Thinking effort level: 0"), the model opens `<|content_thinking|>`. The golden set's 64 tokens are all thinking tokens, which still works as a bit-exact gate. The needle grader scans the whole output.

## Phase 1 baseline (2026-12-11, harness commit 17a25f0, greedy, 256 decode tokens, bf16 KV)
| engine | prompt tok | TTFT s | prefill tok/s | decode tok/s | needle recall | Metal peak GiB | RSS GiB | swapouts | compressions |
|---|---|---|---|---|---|---|---|---|---|
| mlx (mlx-vlm 0.8.4, our loop) | 4,028 | 5.53 | 728 | 31.0 | 4/4 | 23.9 | 16.3 | 0 | 37.5K |
| mlx (mlx-vlm 0.8.4, our loop) | 32,707 | 53.50 | 611 | 25.8 | 4/4 | 29.1 | 16.2 | 0 | 235K |
| oMLX 0.8.6rc1 (`--no-cache`) | 4,028 | 2.66 | 1,513 | 49.7 | 4/4 | n/a | 8.2 (server) | 0 | 6.2K |
| oMLX 0.8.6rc1 (`--no-cache`) | 32,707 | 24.83 | 1,317 | 42.8 | 4/4 | n/a | 8.2 (server) | 0 | 0 |

- oMLX matches the published M5 Pro numbers: about 49 tok/s decode, and 32K TTFT of 24.8 s, which beats the published 32.9 s. Its server-reported stats agree with our client timings. An earlier oMLX run measured 5.25 s TTFT at 4K, because the first long prompt compiled kernels.
- Our plain mlx-vlm loop runs prefill at **about 0.5× oMLX** and decode at **about 0.6×**. `mlx_vlm.generate` itself does 30.5 tok/s at short context, so our loop isn't the bottleneck. oMLX's lead comes from its patches: prefill reservation, custom kernels, and its own scheduler.
- Global KV memory at 32K is 1.0 GB as predicted (32 KB/token). Metal peak at 32K is 29.1 GB: 16.3 GB weights plus prefill transients (mask, concatenation copies).
- **128K was skipped.** 32K prefill already takes 53.5 s at 611 tok/s. At 128K the mask budget forces 512-token chunks and attention cost grows quadratically, so the estimate is 5–6+ minutes, over the 5-minute bar. It's the first job for Phase 2 once the mask and cache fixes are in.

### Measurement lessons (already fixed in the harness)
1. **Wired limit.** Without `mx.set_wired_limit(max_recommended)`, macOS compressed and swapped GPU buffers during the run: 5.2 GB swapped out at 32K, 15.5M compressions, prefill 385 tok/s. With the limit: 0 swapouts and 611 tok/s. The telemetry caught this exactly as SPEC intended.
2. **Buffer cache after prefill.** MLX keeps 10–18 GB of freed prefill buffers in its cache at 32K. With the wired limit set, that made **decode collapse to 3.5–4.2 tok/s**. One `mx.clear_cache()` after prefill restores 24–27 tok/s.
3. **oMLX saves CLI flags.** `omlx serve --no-cache` writes `cache.enabled=false` into `~/.omlx/settings.json`. The adapter restores the prior settings when it closes.

## Phase 2: split KV measurements (2026-12-11)

Implemented `inkling_kv/cache.py` and `inkling_kv/__init__.py`; `bench/adapters.py`
adds `InklingKVAdapter`, selected by `bench/run.py --engine inkling-kv`.
Eight global visit caches allocate once at known prompt+decode capacity (BF16
or affine 8-bit, gs64). Forty sliding visits retain fixed 1,024-row rings;
chronological prefill/sink views are temporary. Each visit keeps its original
four short-convolution states. Capacity overflow raises instead of reallocating.
Wired-limit setup and post-prefill Metal cache clear are preserved.

In oMLX commit 5872dbca, reservation is only part of its advantage. Compact relative-bias/sink NAX/flash
attention, native sink decode, fused long decode and fused layer operations
avoid the dense mask and reduce dispatches. These kernels are not imported:
our storage refactor retains mlx-vlm 0.8.4 attention arithmetic.

**Golden gate: 10/10 token-identical**, BF16, all 64-token hashes match the
unchanged `bench/golden_baseline.json` (final run 20261211-105544-1a7968).
Three focused storage tests cover wrapped/oversized blocks, delayed lazy reads,
zero sinks, quantized reads and explicit capacity overflow. Format, ruff and ty
checks pass. An initial ring synchronization serialized decode; removing it
restored 4K decode from 23.3 to 30.3 tok/s. Only final measurements appear below.

| global KV | target | prompt tokens | TTFT s | prefill tok/s | decode tok/s | recall | Metal peak GiB | RSS GiB | swapouts | compressions |
|---|---|---|---|---|---|---|---|---|---|---|
| BF16 | 4K | 4,028 | 4.85 | 831.3 | 30.33 | 4/4 | 24.571 | 16.527 | 0 | 0 |
| BF16 | 32K | 32,707 | 46.34 | 705.8 | 26.57 | 4/4 | 29.778 | 16.158 | 0 | 243,051 |
| BF16 | 128K | 130,993 | 316.00 | 414.5 | 17.32 | 4/4 | 29.348 | 16.641 | 0 | 3,630 |
| 8-bit | 4K | 4,028 | 5.05 | 797.0 | 30.19 | 4/4 | 24.499 | 16.525 | 0 | 58,610 |
| 8-bit | 32K | 32,707 | 53.57 | 610.5 | 27.29 | 4/4 | 34.823 | 16.158 | 0 | 114,132 |
| 8-bit | 128K | 130,993 | 408.35 | 320.8 | 19.65 | 4/4 | 29.843 | 16.640 | 0 | 50,052 |

All runs: pinned Phase 1 model/revision and packages, greedy, reasoning effort
none, 256 generated tokens, warmup enabled, exclusive GPU flock, recommended
MLX wired limit (37.44 GiB); OS `iogpu.wired_limit_mb` stays 0. 4K/32K use
`--mask-budget-gb 6`; 128K uses `--mask-budget-gb 1.5` for both dtypes.
Memory units above are binary GiB (the harness JSON keys say `gb`). RSS is the
process resident size at measurement end; vm_stat counts are system-wide page
counter deltas, not solely model activity. Recall grades the entire output,
including thinking tokens; it is a four-needle synthetic quality check.

The first BF16 128K attempt with a 6 GiB mask budget failed with Metal OOM after
its last progress report at 49,152 tokens / 78.3 s. Retrying with 1.5 GiB bounded
transients completed. This is a dense-mask limitation, not global-cache growth.
**256K skipped:** BF16 128K TTFT is 316 s, so even linear doubling exceeds the
~8-minute bar; attention costs grow with context. No OS wired-limit change was
needed. Fused relative-bias attention remains open before further scaling.

Compared with the recorded Phase 1 BF16 32K baseline, TTFT improves from 53.50 s
to 46.34 s (~1.15x), while decode is similar (25.8 -> 26.57 tok/s). This does
not close oMLX's gap (24.83 s / 42.8 tok/s at 32K). These are separate runs,
not a controlled ablation. Persistent sliding KV is 0.156 GiB; the JSON records
both global allocations and full telemetry/config for every completed case.

Measured records and source hashes are committed in
`results/phase2_measurements.json`; the harness writes local JSONL to gitignored
`results/raw/`. Headers intentionally retain the pre-commit base SHA and dirty
flag. Reproduce using `uv run python -m bench.run --engine inkling-kv --needle
--contexts 4096,32768 --decode-tokens 256`, then `--contexts 131072
--mask-budget-gb 1.5`; repeat with `--kv-bits 8`. For BF16, add `--golden`.
Run `uv run python -m bench.verify fast` for storage tests.

## Phase 3A: cold SSD roundtrips (2026-12-11)

Implemented the versioned, 16 KiB-aligned snapshot format in `inkling_kv/ssd_cache.py`,
adapter save/load, and `bench.run --ssd-roundtrip`. Complete state includes all 48
visits: global BF16/quantized tuples, physical sliding rings, conv states, exact
logical offsets, spare capacity and pending greedy token. Both paths require
F_NOCACHE; writes full-fsync and atomically replace. Identity and tensor/payload
integrity gates reject mismatches, corruption and truncation with typed errors.
See `inkling_kv/SSD_FORMAT.md` for the format and timing definitions.

| KV | target | prompt tokens | cold TTFT s | save s | GiB | cold load s | GB/s | reload TTFT s | speedup | reload tok/s | exact / identical / recall |
|---|---|---|---|---|---|---|---|---|---|---|---|
| BF16 | 4K | 4,028 | 5.41 | 0.409 | 0.316 | 0.329 | 1.03 | 0.410 | 13.2x | 28.67 | pass / pass / 4/4 |
| BF16 | 32K | 32,707 | 48.41 | 1.041 | 1.191 | 1.049 | 1.22 | 1.137 | 42.6x | 24.97 | pass / pass / 4/4 |
| BF16 | 128K | 130,993 | 341.06 | 3.245 | 4.191 | 3.593 | 1.25 | 3.954 | 86.3x | 15.92 | pass / pass / 4/4 |
| 8 | 4K | 4,028 | 5.49 | 0.325 | 0.244 | 0.267 | 0.98 | 0.345 | 15.9x | 28.42 | pass / pass / 4/4 |
| 8 | 32K | 32,707 | 56.92 | 0.721 | 0.709 | 0.652 | 1.17 | 0.738 | 77.1x | 26.22 | pass / pass / 4/4 |
| 8 | 128K | 130,993 | 416.96 | 1.825 | 2.302 | 1.969 | 1.26 | 2.092 | 199.3x | 19.73 | pass / pass / 4/4 |

All six cases pass byte-exact KV SHA-256 and 256/256 greedy token identity.
All use the pinned model/revision, recommended MLX wired limit, exclusive GPU
lock, 1.5 GiB mask budget, and kernel warmup. Empty-cache TTFT excludes model
weight loading. Reload TTFT conservatively includes computing a new token
after restoring the already-computed prefill token. No warm/mmap readings are
mixed into these cold F_NOCACHE results. Effective GB/s includes verification
and MLX reconstruction and falls well below the ~12 GB/s raw SSD ceiling.

| KV | target | prefill Metal peak GiB | reload Metal peak GiB | reload RSS GiB | process peak RSS GiB | prefill / save / reload swapouts | reload compressions |
|---|---|---|---|---|---|---|---|
| BF16 | 4K | 24.571 | 16.624 | 16.659 | 16.659 | 0 / 0 / 0 | 0 |
| BF16 | 32K | 26.398 | 17.502 | 17.622 | 17.622 | 0 / 0 / 0 | 0 |
| BF16 | 128K | 29.348 | 20.501 | 20.811 | 20.811 | 0 / 0 / 0 | 0 |
| 8 | 4K | 24.499 | 16.552 | 16.422 | 16.633 | 0 / 0 / 0 | 0 |
| 8 | 32K | 28.262 | 17.023 | 16.954 | 16.954 | 0 / 0 / 0 | 0 |
| 8 | 128K | 29.843 | 18.634 | 18.795 | 18.795 | 0 / 0 / 0 | 0 |

Read CPU staging is bounded by one tensor (~258 MiB at 128K BF16), rather
than an additional whole 4.19 GiB snapshot. Peak RSS includes earlier prefill;
VM deltas include other machine activity. Full write throughput, all memory
counters, tokens, hashes, configs and reproducibility headers are retained in
`results/phase3_ssd_measurements.json` (Git LFS). Original JSONL is gitignored.
Harness scratch `kv_cache/` is empty after completion.

Validation: seven unittest methods pass, including both 48-visit dtype roundtrips,
wrapped-ring next-step equality, conv preservation, identity mismatch, corrupted
payload and truncated-file rejection. Ruff format/check and ty pass.

Reproduce: `uv run python -m bench.run --engine inkling-kv --ssd-roundtrip
--contexts 4096,32768,131072 --decode-tokens 256 --mask-budget-gb 1.5`;
repeat with `--kv-bits 8`. Each process acquires the shared GPU lock.

## Phase 3A.2: SSD load-path optimization (2026-12-11)

The first profile used the instrumented reader at `995acdd`. The baseline showed
SHA-256, rather than disk bandwidth, dominated: two serial passes consumed
2.799 s of BF16's 3.523 s and 1.515 s of 8-bit's 1.966 s at 128K.
Generic `slab_io.py` now reads directly into page-aligned anonymous buffers with
configurable positional preadv workers. Payload hashing and a separate tensor
hash worker overlap the reads. NumPy -> MLX uses supported no-copy DLPack;
the slab becomes tensor backing storage, with ownership retained by DLPack.
Both v1 SHA checks and v1 snapshot compatibility are preserved. Verification
remains enabled by default; trust-local mode skips byte hashes explicitly.

| KV | target | Phase 3A load s | verified load s | GB/s | verified TTFT s | unverified load s | GB/s | unverified TTFT s |
|---|---|---|---|---|---|---|---|---|
| BF16 | 4K | 0.329 | 0.200 | 1.70 | 0.278 | 0.085 | 3.97 | 0.164 |
| BF16 | 32K | 1.049 | 0.488 | 2.62 | 0.599 | 0.158 | 8.07 | 0.275 |
| BF16 | 128K | 3.593 | 1.512 | 2.98 | 1.938 | 0.388 | 11.61 | 0.772 |
| 8-bit | 4K | 0.267 | 0.173 | 1.51 | 0.307 | 0.081 | 3.25 | 0.159 |
| 8-bit | 32K | 0.652 | 0.347 | 2.20 | 0.442 | 0.122 | 6.23 | 0.217 |
| 8-bit | 128K | 1.969 | 0.874 | 2.83 | 1.138 | 0.320 | 7.73 | 0.583 |

128K exact wall-time attribution, milliseconds (optimized read and hash phases
overlap; do not add their values):

| KV / path | open/header | raw read | verify | MLX convert | total |
|---|---|---|---|---|---|
| BF16 baseline | 2.785 | 457.056 | 2799.232 | 262.229 | 3522.968 |
| BF16 verified | 0.648 | 425.223 | 1372.356 | 5.404 | 1512.301 |
| BF16 unverified | 2.805 | 377.254 | 0.000 | 4.199 | 387.587 |
| 8-bit baseline | 2.832 | 299.037 | 1514.710 | 147.982 | 1966.312 |
| 8-bit verified | 0.689 | 251.235 | 753.794 | 5.401 | 874.372 |
| 8-bit unverified | 0.812 | 310.912 | 0.000 | 4.629 | 319.988 |

### Load time breakdown

1. Aligned preadv avoids zero-filling/copy staging: BF16 read 457.056 -> 425.223 ms; 8-bit 299.037 -> 251.235 ms.
2. Two SHA-256 passes run concurrently: BF16 verify 2799.232 -> 1372.356 ms; 8-bit 1514.710 -> 753.794 ms.
3. Hashing overlaps reads: combined read/hash BF16 3256.287 -> 1503.759 ms; 8-bit 1813.747 -> 865.810 ms.
4. Shared DLPack removes NumPy -> MLX copies: BF16 262.229 -> 5.404 ms; 8-bit 147.982 -> 5.401 ms.
5. Trust-local mode removes the remaining SHA barrier: BF16 total 387.587 ms (11.61 GB/s); 8-bit 319.988 ms (7.73 GB/s).

The 16-setting sweep used two complete F_NOCACHE reads per setting for each
128K dtype. BF16 best/default **4 threads x 4 MiB: 11.41 GB/s**; single-reader
settings averaged 7.25–9.35 GB/s. 8-bit best **8 x 1 MiB: 10.11 GB/s**, versus
**9.95 GB/s** at 4 x 4 MiB (1.6% difference). Retained configurable **4 x 4 MiB**
defaults. More readers/larger chunks did not consistently help. The final
unverified 8-bit reload reached only 7.73 GB/s, below its raw sweep; individual
cold timings vary, so the complete samples are retained rather than replacing
that run with the best sweep sample.

BF16 verified missed the <1.5 s target by 12 ms; 8-bit verified met sub-second.
Against the instrumented baseline, verified 128K loads improve 2.33x BF16 and
2.25x 8-bit; trust-local loads improve 9.09x and 6.15x. Reload TTFT includes
first new decode, so the load gain does not remove first-decode overhead.

| KV | target | verify | file GiB | reload tok/s | prefill / reload TTFT | Metal peak GiB | RSS GiB | process peak RSS GiB | reload swapouts |
|---|---|---|---|---|---|---|---|---|---|
| BF16 | 4K | True | 0.316 | 30.72 | 17.5x | 16.643 | 16.525 | 16.841 | 0 |
| BF16 | 4K | False | 0.316 | 30.80 | 29.7x | 16.643 | 16.525 | 16.841 | 0 |
| BF16 | 32K | True | 1.191 | 26.78 | 78.5x | 17.575 | 16.535 | 17.862 | 0 |
| BF16 | 32K | False | 1.191 | 26.80 | 171.1x | 17.575 | 16.535 | 17.862 | 0 |
| BF16 | 128K | True | 4.191 | 17.03 | 163.9x | 20.957 | 16.641 | 20.922 | 0 |
| BF16 | 128K | False | 4.191 | 17.09 | 411.4x | 20.953 | 16.641 | 20.922 | 0 |
| 8-bit | 4K | True | 0.244 | 30.39 | 16.7x | 16.562 | 16.178 | 16.639 | 0 |
| 8-bit | 4K | False | 0.244 | 30.51 | 32.2x | 16.562 | 16.182 | 16.639 | 0 |
| 8-bit | 32K | True | 0.709 | 27.72 | 117.1x | 17.080 | 16.213 | 16.923 | 0 |
| 8-bit | 32K | False | 0.709 | 27.76 | 238.2x | 17.080 | 16.214 | 16.923 | 0 |
| 8-bit | 128K | True | 2.302 | 19.54 | 360.6x | 18.835 | 16.407 | 18.709 | 0 |
| 8-bit | 128K | False | 2.302 | 19.50 | 703.6x | 18.835 | 16.408 | 18.710 | 0 |

All 12 timed reloads: independent byte-exact reconstruction audit, 256/256
warm token identity, 4/4 needle recall and zero reload swapouts. One prefill and
snapshot per case serve both modes. Audits use a separate cold restoration and
re-save after timed decode, excluding audit I/O/hash work from timing/telemetry.
Metal and RSS account for shared buffers differently; read both counters.
Full phase/byte/rate data, tokens, hashes, telemetry, configs, source hashes,
Phase 3A comparison and all sweep samples are in
`results/phase3_ssd_io_opt.json` (Git LFS). Baseline phase rates were
payload-normalized; optimized header throughput uses actual header bytes.

Validation: 12 unittest methods; format, Ruff and ty pass. Tests cover both
dtypes, verification modes/configurations, corruption at tensor/payload level,
malformed manifests, short reads, odd/empty tails, truncation and DLPack GPU
lifetime/update behavior. No golden or quality tolerances were weakened.

Reproduce: `uv run python -m bench.run --engine inkling-kv --ssd-roundtrip
--contexts 4096,32768,131072 --decode-tokens 256 --mask-budget-gb 1.5 --ssd-sweep`;
repeat with `--kv-bits 8`. Optional `--ssd-read-threads 4
--ssd-read-chunk-mib 4` selects the measured defaults. GPU lock remains mandatory.

## Phase 3B experimental fused global attention

Candidate `aa79b94` against `5534914`, pinned Mini on the M5 Pro above.
[Consolidated report](results/phase3b_fused_attention.json) and
[implementation notes](NOTES_PHASE3B.md). Reference remains the default.
Use `--engine inkling-kv --attention fused` to opt in. Auto uses a fixed
1,024-token chunk. The global path ignores the dense mask budget. The
40 sliding visits retain their bounded upstream masks.

### Correctness

The BF16 fused gate passed 8/10 prompts. Same-process replay of each first
difference used identical prefixes and the unmodified baseline. Margins
are winner minus runner-up logits. Positions start at zero.

| Prompt | Position | Reference token | Margin | Fused token | Margin |
|---|---:|---:|---:|---:|---:|
| code-fizzbuzz | 52 | 150107 | 0.073996 | 150366 | 0.035767 |
| code-sql | 37 | 166910 | 0.017000 | 196980 | 0.062157 |

The first prototype also scored 8/10, with flips at code-sql 20 and
math-word 34. A second prototype flipped code-bug 51 and code-sql 20.
The report retains both sets of replay margins. The final rerun reproduced
all ten fused token hashes. The reference
integration passed 10/10 and both 4K snapshot formats. Maximum absolute
error against the small FP32 oracle was 0.004211 for BF16 and 0.006233
for packed KV. From 2,048 to 32,768 keys, Metal peak above live inputs
stayed at 6,395,908 bytes for decode and 98,308 bytes for Q=16 in both
formats. This counts outputs and split partials, excluding live slabs.

### Fused ladder

One warmed run per row, 256 greedy tokens, four name/code pairs before EOS.
RSS is sampled at prefill end for snapshot cases and after generation for
needle-only cases. Swapouts are system-wide pages during the measured case.
Timings include evaluation of the last chunk. A separate 4K 8-bit chunk
screen with eight generated tokens measured 5.24 s at 1,024, 5.38 s at
2,048 and 10.61 s at 4,096. The last incurred 279,056 swapouts (4.258 GiB).
The screen was for timing only.

| Actual tokens | KV | TTFT s | Prefill tok/s | Decode tok/s | Peak Metal GiB | RSS GiB | Swapouts | Recall |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 4,028 | BF16 | 5.38 | 749 | 27.10 | 20.62 | 16.53 | 0 | 4/4 |
| 4,028 | 8-bit | 5.87 | 686 | 27.19 | 20.55 | 16.53 | 0 | 4/4 |
| 32,707 | BF16 | 55.00 | 595 | 24.87 | 21.50 | 16.54 | 0 | 4/4 |
| 32,707 | 8-bit | 53.49 | 612 | 25.31 | 21.15 | 16.54 | 0 | 4/4 |
| 130,993 | BF16 | 375.51 | 349 | 18.35 | 24.50 | 16.65 | 1,172 | 4/4 |
| 130,993 | 8-bit | 394.51 | 332 | 19.82 | 22.61 | 16.65 | 0 | 4/4 |
| 262,061 | 8-bit | 1,151.36 | 228 | 15.96 | 24.74 | 16.15 | 39,589 | 4/4 |

Relative to historical 128K figures, peak Metal fell about 4.8 GiB for
BF16 and 7.2 GiB for 8-bit. BF16 prefill regressed from 317.76 s and
8-bit improved from 410.43 s. Both 32K prefills were slower. Treat these
as single-run observations, especially the BF16 case with swap activity.

| Tokens | KV | Snapshot GiB | Verified load s | GB/s | Resume s | Unverified load s | GB/s | Resume s |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 4,028 | BF16 | 0.316 | 0.199 | 1.70 | 0.246 | 0.080 | 4.22 | 0.131 |
| 4,028 | 8-bit | 0.244 | 0.186 | 1.40 | 0.231 | 0.081 | 3.24 | 0.124 |
| 262,061 | 8-bit | 4.427 | 1.625 | 2.92 | 1.850 | 0.420 | 11.33 | 0.783 |

All six cold reloads were byte-exact, matched 256/256 warm tokens, recalled
4/4 and had zero reload swapouts. The 256K save took 3.392 s. Its prefill
incurred 39,589 swapouts (0.604 GiB), so the full case failed the zero-swap
goal. No OOM occurred. Full-model scaling stopped here.

### Longer histories

Adding the incremental 17 KiB/token slab cost to the measured peak gives
about 28.99 GiB at 524,288 and 37.49 GiB at 1,048,576, versus 37.44 GiB
recommended. The largest packed slab is about 1 GiB, under the 28.08 GiB
buffer limit. A linear plus quadratic fit to 128K and 256K estimates 63
and 222 minutes of prefill respectively. These are projections. The host
already swapped at 256K. Test a quieter machine and smaller transient
allocations before scaling, then address quadratic attention time.

`uv run python -m bench.attention_probe` exercised one packed global visit at
both longer lengths with uniform scores, distinct per-head values and spare
capacity. Both matched the rounded analytical result with zero swapouts and
identical scratch (6,395,908 bytes for decode, 65,540 for Q=9). No full
model, needles or SSD reload was tested at those lengths.

Reproduce the ladder with `uv run python -m bench.run --engine inkling-kv
--attention fused --decode-tokens 256 --needle --contexts 32768,131072`
and repeat with `--kv-bits 8`. For cold cases replace the needle flag with
`--ssd-roundtrip` and use 4096 for both formats and 262144 only for 8-bit.
Run `--golden` separately, then `uv run python -m bench.attention_audit
<golden-jsonl>` for first differences.

The standard comparison of 5534914 and aa79b94 passed with three valid
alternating pairs. The probe uses each adapter's default, which remained
reference in both revisions. Fixed-length decode medians rose 3.83% for
BF16 and 3.68% for 8-bit. EOS-aware rates fell 1.34% and 2.08% respectively.
These samples check the default path only. The later 340bf7c commit
adds the long probe and tests and drops the premature final progress line.
The TTFT timer already waited for the logits and all cache writes.

## Phase 3B.2 — Long-context prefill

The [synchronized profile](NOTES_PHASE3B.md#profile--phase-3b2-before-optimization)
covers every chunk of all four 32K/128K baseline prompts. Global attention
accounted for 51–53% at 128K. The 40 sliding visits spent about 26 seconds
on masks and concatenation alone. The
[consolidated report](results/phase3b_prefill_opt.json) records timings,
per-call samples, generated tokens, telemetry and verification.

On M5, `--attention fused` now selects 64×32 Metal tensor tiles, four
SIMD groups per threadgroup and direct four-byte affine unpacking. One
kernel streams complete global tiles common to every query. The other
continues the FP32 reduction over the biased tail and the sink. Sliding
visits only run the latter, clipped to the 1,024-token window. No dense
history mask or unpacked prefix is built. A separate reduction gathers
sorted expert rows directly into a weighted FP32 sum. The unchanged
1,024-token auto chunk allows a 2 GiB buffer reuse budget between chunks.
A 2,048-token screen saved 0.29 s on 8,118 tokens but raised peak Metal
by 3.17 GiB. The buffer cache is cleared before decode. No oMLX dependency.

### Isolated global prefill

Q=1,024. Median of five synchronized calls after warm-up. Rates count
causally visible QK and PV work. Effective GB/s counts the logical KV
prefix once, including packed metadata. The empirical dense BF16 peak
was 24.65 TFLOP/s. Apple rates M5 Pro at up to 307 GB/s. See the profile
for sources and scope.

| S | KV | ms before → after | Speedup | TFLOP/s | Effective GB/s |
|---|---|---:|---:|---:|---:|
| 32K | BF16 | 79.28 → 24.89 | 3.19× | 5.12 → 16.31 | 1.69 → 5.39 |
| 128K | BF16 | 329.93 → 97.81 | 3.37× | 4.98 → 16.80 | 1.63 → 5.49 |
| 256K | BF16 | 752.15 → 200.42 | 3.75× | 4.38 → 16.43 | 1.43 → 5.36 |
| 32K | 8-bit | 85.83 → 37.36 | 2.30× | 4.73 → 10.86 | 0.83 → 1.91 |
| 128K | 8-bit | 351.55 → 155.82 | 2.26× | 4.67 → 10.54 | 0.81 → 1.83 |
| 256K | 8-bit | 800.19 → 321.61 | 2.49× | 4.11 → 10.24 | 0.71 → 1.77 |

The Q=1,024 path uses 69,599,500 bytes of peak scratch above live inputs,
including the output, bias band and aligned partials, up from 6,291,460.
The same byte count at 4,096, 32,768, 131,072 and 262,144 keys in both
formats confirms fixed workspace at fixed Q. Decode still uses 6,395,908
bytes in the two test lengths. The original SIMD path remains available
on earlier GPUs.

### Full-model results

Historical results shipped with f150380 (measured at aa79b94) → a83ffe6.
One warmed trial per row with fixed 256-token generation. Actual prompt
lengths were 32,707, 130,993 and 262,061. RSS and system swapout counts
cover generation for the new runs. The earlier 256K snapshot row sampled
at prefill end. The previous BF16 128K and packed 256K runs had swap
activity, so these observations include differences in memory pressure.

| Context | KV | TTFT s | Speedup | Prefill tok/s | Decode tok/s | Peak Metal GiB | RSS GiB | Swapouts | Recall |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 32K | BF16 | 55.00 → 34.44 | 1.60× | 594.7 → 949.8 | 24.87 → 27.58 | 21.50 → 21.49 | 16.54 → 16.18 | 0 → 0 | 4/4 → 4/4 |
| 32K | 8-bit | 53.49 → 36.03 | 1.48× | 611.5 → 907.8 | 25.31 → 27.99 | 21.15 → 21.01 | 16.54 → 16.54 | 0 → 0 | 4/4 → 4/4 |
| 128K | BF16 | 375.51 → 177.14 | 2.12× | 348.8 → 739.5 | 18.35 → 21.30 | 24.50 → 24.49 | 16.65 → 16.37 | 1,172 → 0 | 4/4 → 4/4 |
| 128K | 8-bit | 394.51 → 201.93 | 1.95× | 332.0 → 648.7 | 19.82 → 22.14 | 22.61 → 22.60 | 16.64 → 16.65 | 0 → 0 | 4/4 → 4/4 |
| 256K | 8-bit | 1151.36 → 554.05 | 2.08× | 227.6 → 473.0 | 15.96 → 17.36 | 24.74 → 24.73 | 16.15 → 17.12 | 39,589 → 0 | 4/4 → 4/4 |

Reproduce with `uv run python -m bench.run --engine inkling-kv --attention
fused --needle --contexts 32768,131072 --decode-tokens 256`. For packed KV
add `--kv-bits 8` and include 262144 in the context list.

Fitting T(N) = aN + bN² through the last two packed timings gives **28.49
minutes at 512K** and **97.01 minutes at 1M**. Adding 17 KiB per extra token
to the 256K peak yields 28.98 and 37.48 GiB. The 1M estimate exceeds the
37.44 GiB recommended working set before any margin. The 256K trial took
9.23 minutes and 512K projects above 20 minutes, so neither larger full
model ran.

### Verification

Reference remains the default. The independent greedy gate moved from
8/10 to **9/10 fused**, still a failure. Code-fizzbuzz now matches.
Code-sql still diverges at zero-based index 37. Identical-prefix replay
gave reference token 166910 over 196980 by 0.017000 and fused token
196980 over 166910 by 0.083284. The prior fused margin was 0.062157.

Reference passed 10/10 in integration. Both reference and fused 4K
roundtrips in both formats passed the forced-stop audit and both reload
modes, with byte-exact caches, 256/256 tokens, 4/4 recall and zero swapouts.
The default-path comparison of f150380 and a83ffe6 passed with two valid
alternating pairs and no noise flags. Reference fixed-length decode
changed by +0.43% BF16 and +0.25% packed. EOS-aware decode changed by
+0.12% and −0.03%. The reported long fused gains are separate measurements.

A second synchronized 32K profile measured BF16 / packed global attention
at 3.80 / 5.33 s and sliding attention at 2.39 / 2.33 s. MoE took
15.83 / 14.90 s and residual work took 10.28 / 10.40 s. Expert reduction
alone improved in isolation, but whole MoE timing did not consistently
improve. Prioritize expert projection throughput and loop-state traffic
at 32K, then packed prefix reuse as contexts grow.

## Phase 3B.3 — Packed KV reuse

Starting at 3a77f02, the packed global prefix at 5783351 unpacks a
32-key K/V tile once per threadgroup. Eight or sixteen SIMD groups
share 16 KiB of threadgroup memory across 128 or 256 query rows within
one head. XOR permutation of 16-channel blocks spreads matrix reads
across memory banks. Short queries below 128 rows and the biased tail
retain direct loads. The BF16, sliding, MoE and decode algorithms are
unchanged. An alternative that unpacked 2,048 keys per dispatch reached
similar speed but raised measured scratch to about 293 MiB at 128K.

### Isolated prefix and tail together

[Measurements](results/phase3b_packed_reuse.json) use identical seeded
inputs, Q=1,024, 8-bit affine groups of 64, capacity stride S+1,024 and
the same GPU lock. The two versions ran in base/candidate/candidate/base
order with a warm-up and five synchronized calls per block. Each median
uses ten timings. Full output tensors matched exactly. MLX scratch was
69,599,500 bytes above live inputs at all three lengths for both versions.
The last column compares useful QK and PV throughput with the previously
measured 24.65 TFLOP/s dense BF16 rate.

| Context | Before ms | After ms | Speedup | TFLOP/s | After / dense |
|---|---:|---:|---:|---:|---:|
| 32K | 37.49 | 26.87 | 1.40× | 10.83 → 15.11 | 61.3% |
| 128K | 148.23 | 102.25 | 1.45× | 11.08 → 16.07 | 65.2% |
| 256K | 305.78 | 204.48 | 1.50× | 10.77 → 16.10 | 65.3% |

### Full model with 8-bit global KV

One warmed run per context, 256 greedy tokens. The baseline is the
preceding Phase 3B.2 report. The final column compares token IDs against
those runs. Candidate decode rates varied by −1.3% to −5.0% from the
previous runs. Decode uses separate code and these single trials cannot
establish a decode regression.

| Context | TTFT seconds | Speedup | Prefill tok/s | Decode tok/s | Peak Metal GiB | RSS GiB | Swapouts | Recall | Matching tokens |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 32K | 36.03 → 35.42 | 1.02× | 923.3 | 27.64 | 21.008 | 16.160 | 0 | 4/4 | 256/256 |
| 128K | 201.93 → 180.77 | 1.12× | 724.6 | 21.03 | 22.601 | 16.301 | 0 | 4/4 | 256/256 |
| 256K | 554.05 → 464.62 | 1.19× | 564.0 | 16.97 | 24.726 | 16.541 | 0 | 4/4 | 256/256 |

The same two-point linear-plus-quadratic fit at the actual 128K and 256K
prompt lengths projects 22.36 minutes at 512K and 72.19 minutes at 1M.
The projected peaks remain 28.98 and 37.48 GiB. Neither length was run.

All 66 tests passed. Reference integration passed 10/10 goldens and both
4K snapshot formats. The separate fused BF16 gate still failed on
`code-sql` (9/10), with every generated sequence unchanged from Phase 3B.2.
The paired default-path comparison passed with two valid pairs. Fixed-length
decode changed by +0.10% BF16 and +1.45% packed, and EOS-aware decode
by −0.61% and −0.46% respectively. This comparison uses reference attention.

## Phase 3B.2 follow-up 2 — NAX scheduling on M5 Pro

[Step 2 measurements](results/phase3b_nax_schedule.json) compare `8226206` with
`f411232`. The packed prefix primes one 32-key tile and reads the next
tile into registers before the current probability × value products.
The final tile never reads ahead. Both threadgroup barriers and the
single 16 KiB shared tile pair remain. In the bias band, complete tiles
whose distances all lie in [0, 1023] load four biases per lane without
checking individual positions. Partial, sink, future and expiration
tiles keep the original masks. The order of the FP32 reduction is unchanged.

At 64K with packed KV, separate K and V staging took 58.62 ms and double
buffering took 51.79 ms against 51.35 ms at baseline. Prefetching before
the value products took 49.54 ms in a separate sweep. The dense prefix
keeps its previous schedule. Wider query groups and explicit value
prefetching did not improve it.

### Paired kernel measurements

Global Q=1,024, 24 heads, D=128, capacity stride S+1,024. Both revisions
ran in the same locked process for each sweep. Five timed calls followed
a warm-up in each block. The first sweep ran base, candidate, candidate,
base. The second reversed the block and context orders. Sliding used
1,023 previous keys and 1,024 queries. To reduce clock variation for this
short call, each sample averaged 12 calls with one synchronization.
The table gives medians of 20 samples per revision. TFLOP/s counts
visible QK and PV products. The dense comparator is the previously
measured 24.65 TFLOP/s BF16 GEMM rate.

| KV | Keys | Before ms | After ms | Speedup | TFLOP/s | After / dense |
|---|---:|---:|---:|---:|---:|---:|
| bf16 | 32768 | 25.008 | 24.731 | 1.011× | 16.23 → 16.41 | 66.6% |
| bf16 | 131072 | 99.716 | 101.068 | 0.987× | 16.48 → 16.25 | 65.9% |
| bf16 | 262144 | 204.324 | 204.803 | 0.998× | 16.11 → 16.07 | 65.2% |
| 8bit | 32768 | 26.293 | 25.077 | 1.048× | 15.44 → 16.19 | 65.7% |
| 8bit | 131072 | 101.189 | 96.245 | 1.051× | 16.24 → 17.07 | 69.2% |
| 8bit | 262144 | 201.806 | 191.733 | 1.053× | 16.31 → 17.17 | 69.7% |
| sliding | 2047 | 1.448 | 1.190 | 1.217× | 8.90 → 10.83 | 43.9% |

All isolated BF16 outputs matched bit for bit, including those using
packed KV. Global scratch above live inputs was 69,599,500 bytes across
all histories. The unit test with separately allocated inputs measured
69,615,884 bytes at both 4K and 32K. The sliding batch holds 12 calls'
allocations at once and is used only for timing. BF16 global timing
varied by block and showed no consistent speedup.

### Full-model results

One warmed run per case with 256 greedy tokens. Prior 8-bit figures
come from Step 1, BF16 from Phase 3B.2 because Step 1 changed only packed
KV. These are historical comparisons. The reduction column is the
percentage of prior TTFT saved.

| KV | Context | TTFT seconds | Reduction | Prefill tok/s | Decode tok/s | Metal GiB | RSS GiB | Swapouts | Recall | Matching IDs |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BF16 | 32K | 34.44 → 37.42 | -8.68% | 873.9 | 27.14 | 21.490 | 16.540 | 0 | 4/4 | 256/256 |
| BF16 | 128K | 177.14 → 176.86 | 0.16% | 740.7 | 20.92 | 24.490 | 16.648 | 0 | 4/4 | 256/256 |
| 8-bit | 32K | 35.42 → 34.54 | 2.51% | 947.1 | 27.73 | 21.007 | 16.542 | 0 | 4/4 | 256/256 |
| 8-bit | 128K | 180.77 → 174.77 | 3.32% | 749.5 | 21.92 | 22.601 | 16.648 | 0 | 4/4 | 256/256 |
| 8-bit | 256K | 464.62 → 441.82 | 4.91% | 593.1 | 17.26 | 24.726 | 17.120 | 0 | 4/4 | 256/256 |

The 256K run saved 22.80 s at the same Metal peak. Every generated
token matched the earlier runs. VM counters are system-wide. All five
runs had zero swapouts, though 256K recorded 2,359 swapins.
Fitting seconds per token as a linear function of actual prompt length
at 128K and 256K projects 20.88 minutes at 512K and 66.36 minutes at 1M
with 8-bit KV. Adding 17 KiB per token gives 28.98 and 37.48 GiB peak
Metal. Neither was run. The 512K estimate exceeds 20 minutes and 1M
exceeds the device's 37.44 GiB recommended working set.

The initial BF16 32K slowdown prompted four more runs from committed
exports under the same lock. In order, Step 1 took 34.78 s, Step 2 took
35.27 and 35.09 s, and Step 1 took 34.89 s. The two-run medians were
34.83 and 35.18 s. This leaves a small observed 0.99% slowdown with
too few trials to establish its cause. All four runs matched the original
256 tokens with 4/4 recall and zero swapouts.

### Verification

Ruff formatting, lint, ty and 68 tests passed. The reference gate
passed 10/10. Fused BF16 still fails the independent gate at 9/10.
All ten fused sequences match Step 1. In a replay of `code-sql` at
index 37 the reference favored 166910 by 0.017000 and fused favored
196980 by 0.083284. The default remains reference.

At 4K, both attention paths passed forced EOS continuation and both
cold reload modes in both KV formats, with exact cache bytes, 256/256
tokens, 4/4 recall and zero swapouts. The committed default-path
comparison passed with two valid pairs. BF16 and 8-bit fixed-length
decode rates changed by +0.29% and +0.22% respectively. EOS-aware rates
changed by +0.47% and +0.38%. No expert or residual changes were made.

## Phase 3B.2 follow-up 3 — Expert gathers and residual fusion

[Step 3 measurements](results/phase3b_residual_fusion.json) compare
`9270f1f` to `39dee37`. The fused path uses a token-axis gather for sorted
expert inputs. Expert routing, quantized projections and activation stay
unchanged. The loop controller casts each normalized input before joining
the pair, then compiles the two gates and the message blend together.
A four-tap convolution reads previous history directly, rounds the skip
result to BF16 before the residual add, and writes three FP32 history rows
to a separate allocation. This avoids keeping entire prefill chunks alive
through small cache views. Decode, masked and speculative convolution
retain the original implementation.

### Synchronized first chunk

Medians of four warm trials on 1,024 tokens, 8-bit KV. Timings include
profiling barriers. Total includes other work. Residual mixing itself
was unchanged. In separate seven-sample probes, the expert input gather
fell from 0.531 to 0.330 ms on NVFP4 layer 6 and from 0.540 to 0.320 ms on
MXFP8 layer 23. The three expert projections still dominate MoE time.

| Component | Before ms | After ms | Speedup |
|---|---:|---:|---:|
| Short convolutions | 92.38 | 23.64 | 3.91× |
| Residual mixing | 117.52 | 105.11 | 1.12× |
| MoE | 445.02 | 425.86 | 1.05× |
| Message controllers | 118.85 | 83.93 | 1.42× |
| Whole chunk | 1198.68 | 1033.52 | 1.16× |

### Full-model results

One warm fused run per case and revision, 256 greedy tokens. The previous
32K BF16 run was unusually slow. Step 2's additional two-trial median was
35.18 s, so the Step 3 reduction against that median is about 2%.

| KV | Context | TTFT seconds | Reduction | Prefill tok/s | Decode tok/s | Metal GiB | RSS GiB | Swapouts | Recall | Matching IDs |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BF16 | 32K | 37.42 → 34.49 | 7.84% | 948.3 | 27.45 | 19.868 | 16.540 | 0 | 4/4 | 256/256 |
| BF16 | 128K | 176.86 → 166.45 | 5.89% | 787.0 | 21.24 | 22.833 | 16.644 | 0 | 4/4 | 256/256 |
| 8-bit | 32K | 34.54 → 30.94 | 10.41% | 1057.1 | 28.08 | 19.386 | 16.541 | 0 | 4/4 | 256/256 |
| 8-bit | 128K | 174.77 → 160.88 | 7.95% | 814.2 | 22.15 | 20.944 | 16.650 | 0 | 4/4 | 256/256 |
| 8-bit | 256K | 441.82 → 416.07 | 5.83% | 629.9 | 17.33 | 23.062 | 17.128 | 0 | 4/4 | 256/256 |

At 256K, peak Metal fell from 24.73 to 23.06 GiB. Fitting seconds per
token against the actual 128K and 256K prompt sizes gives 20.16 minutes
at 512K and 65.45 minutes at 1M. Adding 17 KiB per token gives estimated
peaks of 27.31 and 35.81 GiB. The 512K estimate is still above 20 minutes,
so neither larger case was run.

All 72 tests passed. In a separate two-chunk run, 480 individual outputs
and all convolution histories matched the pinned modules exactly.
Both attention paths passed both 4K SSD reload modes with exact bytes,
256 matching tokens, 4/4 recall and zero swapouts for each KV format.
Reference goldens passed 10/10. All ten fused sequences matched Step 2,
including the existing failure on code-sql at index 37 (margins 0.017000
reference and 0.083284 fused). The default-path regression check passed
with two valid pairs. Fixed-length decode changed by −0.32% BF16 and
+0.27% packed. EOS-aware decode changed by +0.58% and −0.18%.

## Phase 3B.2 follow-up 4 — Experimental sampled prefill

Step 3 (`e303f5d`) is the full-attention baseline. Sampled prefill is a
separate opt-in experiment. The reference default and fused policy still
read all relevant keys. Scores are approximate on sampled steps and the
stored hidden states can change. An exact restore preserves those changes.

The [first experiment](results/phase3b_sampled_tiles.json) at `7211737`
kept 16,384 prefix keys. It took a contiguous 32-key tile from the
center of each of 256 equally spaced regions in the distant middle.
At 128K it took 128.87 s BF16 and 126.06 s packed, with only 2/4 and
3/4 recall respectively. At 256K it took 250.26 s packed with 2/4.
This policy was rejected. Its 32K SSD roundtrips passed in both formats.

The [second experiment](results/phase3b_strided_prefill.json) at `7f004a0`
keeps up to 32,768 keys from the zero-bias prefix. It always includes the
first 1,024 keys and the most recent 7,168 in that prefix. For longer
prefixes it divides the middle into 768 groups of whole tiles and each
group into 32 equal intervals. Each query head takes one key per interval
at one sixth, one half or five sixths of its width, rounded down. The
three heads sharing a KV head use different phases where possible. Adding
log2(interval width) to base-two logits gives each sampled key its
interval's weight. This improved 128K results to 4/4 in both formats, but at 256K the 272.78 s packed run still recalled
only 3/4. The 40K reload tests passed in both formats.

The [coverage experiment](results/phase3b_sampled_coverage.json) at
`5535bed` keeps the strided approach and adjusts the sample count to
the available history. With M complete 32-key tiles between dense edges,
use ceil(M/3) groups, clamped between 768 and 2,816. This keeps the
interval width at three or less through 272K prefix keys. Together the
three sibling query heads then read every distant key, each with its
own query and weights. This does not reproduce dense attention for
any single head. Beyond 272K the fixed budget of 96K prefix reads
per head can omit keys from all siblings. The kernel calculates indices
in registers. Storage and positions in the KV cache are unchanged.

Sliding layers, the bias band, causal edges and sink remain dense.
Every chunk overlapping the last 1,024 prompt tokens and every decode
step reads all available global keys. At fixed chunk size, the sampled
work per middle chunk is bounded. The constant number of full trailing
chunks adds linear work in prompt length. Global KV storage still grows
linearly. The extension is M5-only and never selected automatically.

### Isolated global calls

Medians of ten synchronized timings per shape and variant at Q=1,024.
One warm-up and five samples per block in Step 3, current dense, sampled,
sampled, current dense, Step 3 order. The speedup compares sampled to
Step 3. Relative L2 divides the norm of the output difference by the norm
of the Step 3 output on the same seeded random tensors. It does not
predict retrieval accuracy. Current dense outputs were byte-identical
to Step 3. Scratch above live inputs was 69,599,500 bytes at Step 3 and 69,599,508 bytes in both current modes
at all four lengths. The 512K entries are isolated calls.

| KV | Keys | Step 3 ms | Current dense ms | Sampled ms | Speedup | Relative L2 |
|---|---:|---:|---:|---:|---:|---:|
| BF16 | 32K | 24.62 | 24.57 | 24.60 | 1.00× | 0.0000 |
| BF16 | 128K | 97.62 | 97.43 | 39.65 | 2.46× | 0.0051 |
| BF16 | 256K | 199.66 | 199.94 | 73.95 | 2.70× | 0.0049 |
| BF16 | 512K | 397.79 | 398.22 | 78.91 | 5.04× | 0.0069 |
| 8-bit | 32K | 24.97 | 25.08 | 25.05 | 1.00× | 0.0000 |
| 8-bit | 128K | 95.82 | 96.14 | 39.82 | 2.41× | 0.0051 |
| 8-bit | 256K | 190.29 | 190.48 | 73.19 | 2.60× | 0.0049 |
| 8-bit | 512K | 385.34 | 385.74 | 79.17 | 4.87× | 0.0070 |

### Full-model results

One warmed run per shape with 256 fixed greedy tokens. The comparison
uses the Step 3 model measurements. Matching IDs compares corresponding
positions. The first difference uses zero-based indexing. Recall counts
correct name/code pairs anywhere in the generated text, including reasoning.
Both 32K prompts are shorter than the sampling threshold and therefore
serve as dense controls.

| KV | Context | TTFT seconds | Reduction | Prefill tok/s | Decode tok/s | Metal GiB | RSS GiB | Swapouts | Recall | Matching IDs | First difference |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BF16 | 32K | 34.49 → 33.57 | 2.66% | 974.2 | 27.59 | 19.868 | 16.540 | 0 | 4/4 | 256/256 | — |
| BF16 | 128K | 166.45 → 142.32 | 14.50% | 920.4 | 21.38 | 22.833 | 16.647 | 0 | 4/4 | 149/256 | 149 |
| 8-bit | 32K | 30.94 → 30.95 | -0.05% | 1056.7 | 28.00 | 19.386 | 16.541 | 0 | 4/4 | 256/256 | — |
| 8-bit | 128K | 160.88 → 138.42 | 13.96% | 946.4 | 22.16 | 20.944 | 16.645 | 0 | 4/4 | 46/256 | 45 |
| 8-bit | 256K | 416.07 → 305.22 | 26.64% | 858.6 | 17.34 | 23.062 | 17.154 | 0 | 4/4 | 50/256 | 50 |
| 8-bit | 512K | — → 684.45 | — | 765.9 | 11.79 | 27.364 | 16.178 | 0 | 4/4 | — | — |

The optional 512K run used 524,232 prompt tokens. No dense model run
was attempted at 512K. All six final sampled-mode cases had zero
swapouts and no other seven-digit numbers. The 512K case recorded
239,726 compressions and 280 swapins system-wide.

### Additional validation

A separate 8-bit 128K prompt generated with seed 2026 contained 130,971
tokens. The current dense run took 159.66 s and the sampled run took
137.35 s. Both found all four pairs, generated no other seven-digit
numbers and recorded zero swapouts. The original 128K and 256K cases
informed policy selection. These synthetic checks cannot establish
general retrieval or generation quality.

All 77 tests passed, including the independent weighted FP32 oracle,
coverage and scratch tests, snapshot isolation and failure cleanup.
Reference integration passed the short 10/10 golden and 4K reload gates.
All ten sampled-mode golden sequences matched the Step 3 outputs, with
the same 9/10 result and code-sql disagreement at index 37 (margins
0.017000 and 0.083284). The short prompts never activate sampling.

The 40K sampled tests exercised both cold reload modes and both KV
formats, with exact bytes, 256 matching continuation tokens, 4/4 recall,
forced EOS rollback and zero swapouts. Only sampled snapshots use
the new magic and policy tag. All three Step 4 default-path comparisons
passed with two valid pairs each. On the last revision, fixed-length
decode changed by −0.33% BF16 and −0.05% packed, EOS-aware decode by
−0.30% and −0.35%. These checks use reference attention. Kernel and
model comparisons above use Step 3 as the baseline.

### Projection method

The initial fit used the 8-bit 128K and 256K results, a linear cost per
token and a cost per evaluated causal query/key pair. The pair count
includes the 96K cap and the full chunks overlapping the final 1,024
queries. This predicted 11.29 minutes at 512K and 23.73 minutes at 1M.
Peak estimates add 17 KiB per token. The estimates do not include
thermal throttling, swap or other memory pressure.

The measured 512K time was 11.41 minutes. Anchoring the incremental
estimate at that measurement gives **23.81 minutes and 35.86 GiB**
for 1,048,576 tokens. This leaves only about 1.58 GiB under the
recommended Metal working set. The 1M case was not run.

To reproduce the optional sampled run on the benchmark Mac, use

```sh
uv run python -m bench.run --engine inkling-kv --attention sampled \
    --kv-bits 8 --needle --contexts 524288 --decode-tokens 256
```

## Experimental two-pass document prefill

[Folded results](results/phase3b_folded.json) compare `1864216` with the
adaptive sampled implementation at `5fe9cec`. **Failed 256K recall.**
This remains an opt-in research mode. Removing two of the three loop
passes on body chunks produced only 3/4 on both 32K prototype seeds.
Removing one retained 4/4 on those two prompts and one 128K prototype.
The timing below uses the committed implementation.

On complete chunks before the final 1,024 prompt tokens, `--attention folded`
runs two passes through the twelve repeated layers and skips unused logits.
At the transition, pass three inherits pass two's physical rings, global KV
and convolution state. Separate graph handles allow independent writes.
Every chunk touching the last 1,024 tokens and all decode steps run all
48 visits with full attention. This does not reconstruct the omitted pass.
Both the hidden states and greedy tokens can differ from sampled prefill.

One run per shape. The comparison uses historical sampled timings, the same
prompts and 256 fixed greedy tokens. Recall counts name–code pairs before
EOS, including reasoning. All five runs reached the token limit without EOS,
with zero swapouts and no extra seven-digit codes. RSS is sampled after
generation. The last column counts matching token positions against sampled.

| KV | Target | Sampled → folded TTFT (s) | Prefill tok/s | Decode tok/s | Peak Metal GiB | RSS GiB | Recall | IDs |
|---|---|---|---|---|---|---|---|---|
| BF16 | 32K | 33.57 → 26.17 | 1249.6 | 27.18 | 19.87 | 16.54 | 4/4 | 32/256 |
| BF16 | 128K | 142.32 → 107.26 | 1221.3 | 21.20 | 22.83 | 16.65 | 4/4 | 33/256 |
| 8-bit | 32K | 30.95 → 23.03 | 1420.3 | 27.95 | 19.39 | 16.54 | 4/4 | 33/256 |
| 8-bit | 128K | 138.42 → 101.75 | 1287.4 | 22.05 | 20.94 | 16.65 | 4/4 | 50/256 |
| 8-bit | 256K | 305.22 → 223.25 | 1173.8 | 17.35 | 23.06 | 17.12 | **1/4** | 30/256 |

The 256K response repeated filler sentences and recovered only Ophelia's
code. No 512K folded run followed. A timing fit to 128K and 256K predicts
8.22 minutes at 512K and 17.24 minutes at 1M. These estimates assume the
same sampling cap and ignore memory pressure. They give no evidence of
useful recall. The earlier sampled run remains the largest 4/4 result.

The fast suite passed 80 tests. Integration passed, including reference
10/10, and two regression pairs passed. The folded golden output matched
sampled on all ten short prompts, with 9/10 against the independent baseline.
The `code-sql` flip remains at index 37, with reference margin 0.017000 and
candidate margin 0.083284. These prompts do not exercise the shortened loop.
Both 4K KV formats passed both reload modes, 256-token identity, byte
checks, forced EOS rollback and 4/4 recall with zero swapouts.

## Reuse across questions on the same document

[Prefix results](results/phase3b_prefix_reuse.json) compare fresh and
shared execution on `9cf456c`. One loaded adapter processes the same
document with the original question A and a variation B requesting
alphabetical order. The probe runs B independently, then A, B, A in one
shared context. All calls use full prompts, matching allocation sizes,
256 fixed greedy tokens and the same mode within each experiment.
Each shape was measured once. Only the question suffix changes.

The first shared call builds A and checkpoints the last eligible whole
chunk. Subsequent calls reuse the global slabs, clear previously appended
rows and restore the sliding rings and convolution histories. The adapter
retains the reused IDs on the host for exact validation. Added persistent
GPU state is bounded by the rings and histories, without a second global
KV checkpoint. Sampled and folded reserve at least 1,024 trailing tokens
for dense processing. Branching preserves the selected mode's behavior,
including any errors already present in it.

Fused 8-bit, full-history attention. The ratio is fresh B divided by
shared B. Times include the rewind and first-token argmax. Peak Metal,
RSS and decode rate are for shared B. Snapshot I/O is outside the timing.

| Target | Build A (s) | Fresh B (s) | Shared B (s) | Repeat A (s) | B speedup | Reused / B tokens | Peak GiB | RSS GiB | Decode tok/s |
|---|---|---|---|---|---|---|---|---|---|
| 32K | 32.251 | 33.956 | 1.189 | 1.182 | 28.6× | 31,744 / 32,718 | 19.51 | 17.40 | 28.06 |
| 128K | 159.578 | 161.993 | 1.736 | 1.727 | 93.3× | 130,048 / 131,004 | 21.06 | 19.13 | 22.11 |

Including prompt validation, hashing, tensor setup and cache cleanup,
B took 33.967 → 1.198 seconds at 32K and 162.005 → 1.750 seconds at
128K. The 128K build plus one follow-up cost 161.31 seconds of prefill.
The initial document read still costs full prefill time. Benefits depend
on branch position and suffix length. Decode still reads full history.

The 4K cases covered BF16 and 8-bit in fused, sampled and folded modes.
Across those six cases and the two longer ones, both replay comparisons
per case matched the SHA-256 of all stored tensors (including unused rows
and pending token) and 256/256 greedy tokens. All 32 generations scored
4/4 before EOS including reasoning, with zero swapouts. The probe checks
identity under a changed instruction. Broader question-answering quality remains untested.

The fast suite passed 82 tests. Integration passed, including 10/10
reference goldens and both snapshot formats. The default-path comparison
against `1864216` passed with 2 valid pairs. The comparison's synthetic
128K reads are separate from the real model runs above.

## Full 1,048,576-position document session on M5 Pro

[Recorded runs](results/phase3b_million.json) at `a9266f2` include one
synthetic document at each window size. The largest run used **1,048,268
document tokens, 52 question tokens and 256 generated tokens**. The input
includes chat framing. Generation stayed inside Mini's declared context
limit. Each document contained four name–code pairs near 20%, 40%, 60%
and 80% depth. The probe trimmed only introductory filler and checked that
every fact survived. The user command rejects overflow.

### Memory and attention

An initial 8-bit capacity check allocated 1,049,600 rows but processed
only 4,096 real tokens, then advanced offsets to stress long reads. It
peaked at 35.77 GiB Metal and recorded 3.29 GiB of system swapouts.
`9ff800d` added direct Metal reads of 4-bit affine KV in the M5, fallback
and decode paths. Low nibbles come first. Two lanes read separate halves
of each packed word. The 32-value groups used here cost 10 KiB per token
across eight global visits, down from 17 KiB at 8 bits with 64-value
groups. Sliding rings remain BF16. A later 4-bit capacity check peaked at
28.93 GiB with no new swapouts. These were sequential pressure checks,
with different OS memory conditions. The long runs below measured real
context rather than advanced offsets.

Full depth throughout. Document prefill uses Step 4 sampling with a
96K distant-prefix cap per head. It keeps the full global KV history.
All chunks overlapping the last 1,024 document tokens, the two short
questions and decode use full attention. Quantization and sampling can
change answers. The short questions are separate prefill calls. The
checkpoint captures the final partial chunk as well as the dense tail.
Bit identity is checked within this protocol. There is no 1M BF16 or
dense-attention equivalence claim.

### First read and follow-ups

Model loaded and warmed. One run per size, seed 1234. Document prefill
excludes preparation, save, and question processing. Cold first token
includes checkpoint creation, snapshot write and the standard question.
Question times include ID validation, hashing, rewind and cache cleanup.
The direct follow-up requests the pairs in name order and includes the
assistant text header in its 21 suffix tokens. Speed during decode excludes
token zero. RSS is sampled after document build and save.

| Window | Doc prefill s | Doc tok/s | Save s | Cold first token s | Standard question s | Direct follow-up s | Direct decode tok/s | Peak Metal GiB | RSS GiB | Swapouts |
|---|---|---|---|---|---|---|---|---|---|---|
| 256K | 309.94 | 844.8 | 2.04 | 313.01 | 1.007 | 0.645 | 17.27 | 20.92 | 19.69 | 0 |
| 512K | 688.81 | 760.7 | 3.90 | 694.27 | 1.514 | 1.097 | 11.62 | 23.42 | 22.26 | 0 |
| 1M | 1447.06 | 724.4 | 7.62 | 1457.13 | 2.363 | 2.006 | 6.78 | 28.42 | 26.40 | 0 |

The standard prompt found all four pairs in reasoning but never emitted
a visible final answer within the 256-token budget at any of these sizes.
The direct follow-up returned all four visibly with no extra codes.
It reached EOS at zero-based indices 30, 33 and 31 respectively. Only
the 1M response was alphabetical. The benchmark continues to 256 tokens
for comparability and grades only the pre-EOS text. The interactive
command stops at EOS. Two different questions about a small text file
gave the expected answers in both a new and reopened CLI session.
There is no independent speed ratio for a changed question at 1M.
The prompts differ and a second full ingest of the same document was
unnecessary for measuring direct latency.

### Cold SSD restart

Each replay begins with the loaded model and an empty adapter cache.
Reads use F_NOCACHE. Verified mode checks both SHA-256 levels. Time
through first token includes rebuilding the in-memory checkpoint and
appending the original question. An independent reload and re-save
checks the physical tensor payload after each timed trial.

| Window | File GiB | Verified load s | Verified first token s | Unverified load s | Unverified first token s |
|---|---|---|---|---|---|
| 256K | 2.698 | 1.043 | 1.923 | 0.290 | 1.342 |
| 512K | 5.198 | 1.887 | 3.288 | 0.670 | 2.215 |
| 1M | 10.198 | 3.508 | 6.074 | 0.886 | 3.478 |

The repeat after changing questions and both SSD reloads reproduced
256/256 standard-prompt tokens at every size. Both reload modes matched
each original payload byte-for-byte by SHA-256. The full case includes
the byte audits and recorded zero swapouts. Pre-existing system swap
usage and some swap-ins remained. All temporary snapshots were removed.
The document command always verifies the file. The unverified figures
are diagnostic only.

### Adaptive depth experiment

[Separate depth probe](results/phase3b_adaptive_depth.json), `fd85197`.
The probe tracks the mean cosine distance of the 1% most changed tokens
between the first and second passes. After four calibration chunks it
skips the third pass when drift is below the two-thirds quantile of the
previous 64 chunks. It copies only the new global rows from pass two,
takes its rings, convolution states and residual blocks, and preserves
earlier pass-three global rows. The final tail and decode retain full
depth. The experiment has no snapshot path and is excluded from the
document command and all reported million-token timings.

These comparisons use the ordinary single-prompt harness, sampled
attention, 4-bit global KV with 32-value groups, 256 fixed tokens and one
run per shape. The document workflow above has a different prompt split.
Each control and candidate got 4/4 in pre-EOS text, zero visible pairs in
the generation budget and zero swapouts. ID counts compare matching
positions to the full-depth control. No speedup is claimed at 1M.

| Target | Skipped / eligible chunks | Full depth s | Adaptive s | Time saved | Matching IDs |
|---|---|---|---|---|---|
| 32K | 18/30 | 30.97 | 27.28 | 11.9% | 34/256 |
| 128K | 67/126 | 137.78 | 120.34 | 12.7% | 45/256 |
| 256K | 154/254 | 306.78 | 255.83 | 16.6% | 46/256 |

### Checks and limits

Ruff, ty and 86 tests passed. The 4-bit kernel paths were compared
to independently dequantized attention with causal edges, padding,
bias, sinks, GQA and 32/64/128-channel groups. Measured 1,024-query
attention scratch remained 69,615,892 bytes at both 4,096 and 32,768
history lengths. These measurements exclude persistent KV. The
4K 4-bit ordinary snapshot passed both reload modes and the forced
EOS rollback audit. The default verification suite covers BF16 and
8-bit KV separately. No golden files were regenerated.

Short-prompt token identity against the independent BF16 baseline
was 9/10 for fused BF16 and **4/10** for sampled 4-bit KV. None of the
short prompts reach the sampling threshold. The latter comparison
includes both KV quantization and fused arithmetic. It measures greedy
sequence identity, not correctness of final answers. No general quality
claim follows from a passing retrieval test.

First disagreement after teacher-forcing the same prefix. Indices are
zero based. Margins are the differences between the two highest logits
within each model run.

| Candidate | Prompt | Index | Reference margin | Candidate margin |
|---|---|---|---|---|
| Fused BF16 | code-sql | 37 | 0.01700 | 0.08328 |
| Sampled 4-bit | code-bug | 28 | 0.09248 | 0.06575 |
| Sampled 4-bit | code-sql | 41 | 0.40342 | 0.30010 |
| Sampled 4-bit | math-word | 34 | 0.17210 | 0.44809 |
| Sampled 4-bit | reason-logic | 60 | 0.39847 | 0.04206 |
| Sampled 4-bit | recall-list | 32 | 0.14087 | 0.01087 |
| Sampled 4-bit | recall-copy | 10 | 0.09612 | 0.38647 |

Default-path integration passed with 10/10 reference goldens. The
comparison of `8a76b82` and `fd85197` passed with three valid pairs
and no remaining noise flags. Fixed-length and EOS-aware throughput
changed by +0.18% and +0.17% in BF16 and +0.22% and −0.27% in 8-bit.
Those are regression checks on existing modes, separate from the long
4-bit measurements.

## Selective prefill and fitted 4-bit KV

[Measurements and rejected variants](results/phase3b_selective.json) on the M5 Pro.
The starting revision was `1903cae`. Cache fitting landed in `f0d395a`,
selective processing in `ddd8c33` and the distribution probe in `e0837eb`.
No default changed. The pinned model was loaded and warmed before timing.
The 1M input contains 1,048,268 document tokens. Question A adds 52 tokens
and 256 generated tokens fill the window. Question B independently appends
21 tokens including a direct text header.

### Where the speedup comes from

The benchmark assembles prose from a small set of subjects, verbs, objects
and endings. Almost all later token sequences have appeared before. Each
1,024-token body chunk with a new token pair, over 10% new four-grams or a
streak of eight new four-grams keeps all 48 visits. Other chunks use 24
visits with a 12,288-key distant prefix budget per head. The omitted
passes inherit only the new global rows plus bounded local state from
the first pass. Earlier global history stays intact. The detector clears
its sets at a chunk boundary after 65,536 distinct grams. The last 1,024
positions or more, short questions and decode all use full depth and dense
history. The algorithm uses no question, fact locations or answer labels.

This shortened 1,002/1,024 chunks on seed 1234. Prefill improved 3.07×
over [sampled prefill](results/phase3b_million.json) on the same token hash.
Snapshot creation and question A brought time to first token to 481.15 s
after tokenization, down from 1,457.13 s. Verified cold resume to first
token took 6.14 s, versus 6.07 s previously. Project text gave a different
result. On the 21,394-token STATUS.md from `1903cae`, no chunk qualified.
Sampled and selective took 20.93 and 21.11 s with identical payload SHA
and 64 output tokens. Both answered the hardware question correctly.
A sub-ten-minute result on general text remains open.

### Recall and latency

Each row is one session. Prefill includes online detection and excludes
snapshot creation. B latency includes validating the loaded document and
obtaining the first output token. A counts pairs in any text before EOS.
B counts only pairs in the visible answer. Decode rates use 255 steps
after token zero.

| Window / seed | Mode | Prefill s | tok/s | A pairs | B pairs | B first s | B tok/s | Peak Metal GiB | Build RSS high GiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 128K / 2026 | Selective | 71.31 | 1834 | 4 | 4 | 0.42 | 22.33 | 19.67 | 18.16 |
| 128K / 2026 | Selective + fit | 74.62 | 1753 | 4 | 2 | 0.42 | 22.08 | 19.67 | 17.96 |
| 1M / 1234 | Sampled baseline | 1447.06 | 724 | 4 | 4 | 2.01 | 6.78 | 28.42 | 26.40 |
| 1M / 1234 | Selective | 470.96 | 2226 | 2 | 4 | 2.00 | 6.80 | 28.42 | 25.08 |
| 1M / 1234 | Selective + fit | 475.43 | 2205 | 3 | 0 | 2.01 | 6.80 | 28.42 | 25.29 |
| 1M / 314159 | Selective | 480.55 | 2181 | 0 | 2 | 2.00 | 6.82 | 28.42 | 26.43 |

For seeds 1234 and 2026, A produced no visible pairs within the budget.
B retrieved the four correct pairs with plain selective KV but missed
the requested name order. Fit omitted two names at 128K and attached
codes to unrelated names at 1M. The last 1M run used a fresh seed after all changes
and regression checks. Its direct response included two correct pairs
in a discussion of the request and ran out of tokens. A found none.
There is no paired sampled baseline on this seed. Both 1M plain runs
shortened the same number of chunks, with different retrieval outcomes.

All new document sessions repeated A exactly after B and after both
cold reload modes. Each reload reproduced the serialized payload hash
and all 256 tokens. The 1M file used 10.20 GiB with either quantizer.
There were zero new system swapouts. Existing swap usage was nonzero.
These checks establish replay fidelity within the same mode.
No comparison to full-history BF16 generation at 1M was performed.

### 4-bit refinement

The optional Metal fitter alternates least squares and nearest codes
three times for each new 32-channel group, retaining improvements under
the stored BF16 scales and biases. Storage is unchanged. On ten golden
histories the mean KL divergence from fused BF16 fell from 0.003980 to
0.003245 nats per position with 630/640 top-1 matches in both modes.
Across twenty non-overlapping 1,024-token project-text histories, mean
KL fell from 0.010030 to 0.009720 and matches rose from 1,209 to 1,211
of 1,280. Only nine of twenty blocks had lower KL. Reproduce with
`uv run python -m bench.fit_probe --text FILE --out results/raw/fit.json`
using the original STATUS.md from `1903cae`. Each comparison scores
64 predictions after a common token history.

Greedy exact matches against independent BF16 increased from 4/10 to
5/10 for both sampled and selective 4-bit. These short prompts never
take the reduced path. Fitting recovered reason-logic. The other first
differences with fitting were as follows.

| Prompt | Index | Reference margin | Fit margin |
|---|---:|---:|---:|
| code-bug | 28 | 0.09248 | 0.09049 |
| code-sql | 41 | 0.40342 | 0.09822 |
| math-word | 12 | 0.17940 | 0.00649 |
| recall-list | 32 | 0.14087 | 0.02537 |
| recall-copy | 10 | 0.09612 | 0.02346 |

Keep fitting experimental. The gains on short histories failed to
predict long-document retrieval. Fitted 4K SSD replay passed with
4/4 recall and both load modes. Default integration passed 10/10 BF16
goldens and both 4K replay formats. The default regression comparison
between `1903cae` and `e0837eb` passed with two valid pairs and no
noisy metrics. Fixed and EOS-aware throughput changed by −0.10% and
−0.23% in BF16 and +0.20% and +0.07% in 8-bit.

## Real-document evaluation

[Protocol, scores and run commands](REAL_EVAL.md) supersede synthetic filler as the headline benchmark. All five formats ran on five identical seeds per length at 128K, 256K and 512K. At 1M four formats ran three seeds each. BF16 KV exceeds capacity. The 1M mean/worst visible score for plain 4-bit was 37.8%/26.7% with both unrestricted and decimal output. K8/V4 scored 31.1%/26.7% and K4/V8 scored 35.6%/26.7%. Plain 4-bit is the quality and memory control. The earlier selective mode remains a repetition experiment only.

## First-read prefill under a recall constraint

[Full 1M profile, roofline and candidate measurements](REAL_PREFILL.md) cover all 1,024 chunks and 54 additional document builds. Opt-in `--terminal-kv` cut the mean from 1,474.46 to 1,419.34 seconds. Peak Metal stayed at 28.79 GiB with no swapouts. All 540 answer streams across both modes and all lengths matched plain 4-bit. The two reduced-depth strategies averaged 479.32 and 498.90 seconds at 1M and scored 9/45 each. Both failed the paired recall gate. The ten-minute target remains open.
