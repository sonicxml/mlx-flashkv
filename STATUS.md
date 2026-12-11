# STATUS: inkling-1m-kv

**Current phase:** Phase 2 split KV and verification complete (2026-12-11). Fused attention / 256K remain follow-up work.

## Machine
- Apple M5 Pro, 48 GB unified memory, macOS 27.2.1 arm64
- Metal `max_recommended_working_set_size` 37.44 GiB (40.2 GB); `iogpu.wired_limit_mb` = 0 (default)

## Model (benchmark target)
- **`lmstudio-community/Inkling-2-Mini-MLX-4bit` @ `af9152e595415dd13dce300f88fcadbc845fb659`**, 17.27 GB (16 GiB) on disk
- Quantization (same scheme as the official checkpoint): routed experts **NVFP4** (gs16) in layers 0–19 and **MXFP8** (gs32) in layers 20–23; attention, embeddings and LM head **4-bit affine gs64**
- Real config: 24 physical layers, hidden 2304, 24 Q heads / 8 KV heads, head_dim 128, 128 experts (top-8), sliding window 1024, loop `core_start=6, core_end=18, num_passes=3` → **48 layer visits**

## Engine reality check (important)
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

**Gotchas that shape Phase 2–3:**
1. **The attention mask is a dense array.** `banded_additive_mask` builds a full bf16 additive mask of shape `[B, 24 heads, chunk, S]` for every global visit. At 1M context with 2048-token chunks that's about 100 GB; at 128K it's about 12.9 GB. The harness keeps it inside `--mask-budget-gb` (default 6) by shrinking the prefill chunk. The real fix is a fused relative-bias attention kernel that computes the bias in-kernel.
2. **The global cache grows by concatenation.** When `AttentionSinkKVCache` runs out of room, it concatenates the whole history (steps of 256), so prefill copy traffic is O(N²/chunk) and memory briefly doubles. oMLX instead logs "Reserved prefill capacity for N tokens across 8 caches". Phase 2 should preallocate.
3. **8-bit KV is only allowed on global visits.** Sliding caches raise `NotImplementedError` in `to_quantized`. `--kv-bits 8` swaps the 8 global visits to `QuantizedKVCache`; at 4K it works with 4/4 recall (experimental).
4. **The template always emits a thinking block.** Even at `reasoning_effort="none"` ("Thinking effort level: 0"), the model opens `<|content_thinking|>`. The golden set's 64 tokens are all thinking tokens, which still works as a bit-exact gate. The needle grader scans the whole output.

## Harness (`bench/`)
- `run.py`: `uv run python -m bench.run --engine mlx-lm|omlx --golden [--golden-save] --needle --contexts 4096,32768 --decode-tokens N --kv-bits none|8`. It takes an exclusive **GPU flock** at `~/.cache/inkling-1m-kv/gpu.lock`, writes JSONL to `results/raw/` (gitignored) and prints a markdown table.
- `adapters.py`: `EngineAdapter` with `MlxAdapter` and `OmlxAdapter`. `OmlxAdapter` starts `omlx serve --no-cache`, runs one warm request, measures streaming TTFT, then kills the process group. It restores `~/.omlx/settings.json`, because `omlx serve` saves CLI flags into it.
- `telemetry.py`: Metal peak/active/cache memory, RSS, `vm_stat` deltas (compressions, swapouts, compressor), `kern.memorystatus_level`, `iogpu.wired_limit_mb`, git SHA, package versions.
- `io_utils.py`: `F_NOCACHE` (fcntl 48) uncached read/write and SHA-256 token and tensor hashing, ready for Phase 3.
- `needles.py`: deterministic synthetic haystack with 4 needles at depths 20/40/60/80%, sized by real token count, plus a grader (recall and false positives).
- `golden_prompts.json` and `golden_baseline.json`: 10 prompts (code, math, reasoning, recall), greedy, 64 tokens. **The gate passes 10/10 token-identical across separate processes** (checked 3 times).
- Tooling: `uv`, `ruff` (lint + format) and `ty` are configured in `pyproject.toml`; all three pass cleanly on `bench/`.

## Phase 1 baseline (2026-12-11, harness commit 17a25f0, greedy, 256 decode tokens, bf16 KV)
| engine | prompt tok | TTFT s | prefill tok/s | decode tok/s | needle recall | Metal peak GB | RSS GB | swapouts | compressions |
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
3. **oMLX saves CLI flags.** `omlx serve --no-cache` writes `cache.enabled=false` into `~/.omlx/settings.json`. The values were restored by hand once and the adapter now restores them automatically.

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
`results/phase2_measurements.json`; original JSONL remains in gitignored
`results/raw/`. Headers intentionally retain the pre-commit base SHA and dirty
flag. Reproduce using `uv run python -m bench.run --engine inkling-kv --needle
--contexts 4096,32768 --decode-tokens 256`, then `--contexts 131072
--mask-budget-gb 1.5`; repeat with `--kv-bits 8`. Golden: add `--golden`.
Storage tests: `uv run python -m unittest discover -s tests` (take GPU lock first).
