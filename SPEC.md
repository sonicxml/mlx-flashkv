# SPEC: inkling-1m-kv

## Goal
Run Inkling 2 Mini (26.4B MoE; 48 layer passes: 40 sliding-window with 1,024-token window + 8 global-KV) at up to 1M-token context on Apple silicon, persisting the 8-bit global KV cache (17 KiB/token with 64-element groups) to SSD so sessions reload in seconds instead of re-prefilling.

## Memory budget
- ~17 GB weights
- ~17.4 GB 8-bit global KV at 1M tokens
- ~0.2 GB sliding-window state
- Total ≈ 34 GB

## Harness & verification bar
- **Pluggable adapter interface:** Thin `EngineAdapter` (`prefill`, `save_kv`, `load_kv`, `decode`, `reset`) shared across `mlx-lm`, `oMLX`, and our custom Phase 2–3 engine, logging `prefill_s`, `kv_save_s`, `kv_load_s`, `ttft_s`, and steady-state `decode_tok_s` (skipping token 0).
- **Honest cold-SSD reload:** Measure cold-disk reload using uncached reads (`F_NOCACHE`) so macOS page cache doesn't fake SSD bandwidth, and report end-to-end TTFT after reload (load + first decode token) so lazy `mmap` page faults are counted.
- **Two separate correctness gates:**
  1. *Bit-exact / token-identical gate:* Same-dtype layout refactors, chunked prefill, and SSD save/reload must match exact greedy token IDs (plus byte-exact KV tensor hashes on save/reload).
  2. *Quality / recall gate:* Multi-needle-in-a-haystack and code Q&A accuracy at 32K / 128K / 256K / 512K / 1M to catch degradation from 8-bit KV quantization or long-context bugs.
- **Unified-memory telemetry:** Log MLX Metal peak memory alongside process RSS, `vm_stat` compressor/swap-out deltas, and `iogpu.wired_limit_mb` on every run so silent memory compression is visible.
- **Reproducibility:** Every JSONL result logs git SHA, machine/GPU info, context length, KV dtype, and full config.
