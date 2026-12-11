# Phase 3B research before implementation

Base 5534914, mlx-vlm 0.8.4, Mini af9152e5. NOTES_OMLX.md was absent from
this tree. Sources inspected include SPEC, STATUS, cache and SSD code,
bench/adapters.py, installed inkling2 language/config/kernels and inkling
language mask, and the local oMLX custom kernel tree.

* Inkling2 Attention._prepare_heads owns clipping, learned scales and value
  normalization. Mini overrides config defaults. Both layer types have 24 Q
  heads, eight KV heads (h // 3), D=128. Global layers 5/11/17/23 account
  for eight independent visits. For one-based absolute position p, multiply
  both Q and R in FP32 by 1 + 0.1 log(max(p/8192,1)), then cast back.
* For chronological K index j and query i, d=S-Q+i-j. Exclude d<0 and
  sliding d>=1024. Score = Q.K/sqrt(128) plus the model-dtype rounded
  FP32 dot of R[0,i,h,:] with rel_proj[:,d] for d<1024, zero bias
  otherwise. The learned 16 by 1024 projection is shared across heads
  within a layer. No buckets. The independent sink_proj(x)[0,i,h] adds
  one softmax denominator term with zero value, never scaled or clipped.
  Preserve sigmoid gate and output projection.
* Global BF16 storage includes a spare zero sink row. Packed global K and V
  each use [1,8,capacity,32] uint32 (low byte first), plus BF16 scales
  and additive biases [1,8,capacity,2] for groups of 64. Prefix views retain
  capacity strides. Never compact these views or materialize decoded slabs.
  Sliding rings return chronological window-1 history plus the new chunk.
  Snapshots persist physical slabs, convolution slots and pending token.
* Local oMLX attention/fast.py and csrc/sdpa_decode_kernels.h expose
  mask/sink SDPA and FP32 split reductions. I found no Inkling-specific
  fused distance projection or packed Inkling flash decode there. nax.py
  delegates hardware detection to quant_matmul, whose affine_quantized.h
  covers packed arithmetic. include/omlx contains a binary path helper.
  Implement independently with MLX Metal JIT, no oMLX code or dependency.
* Plan bounded split partials for decode and SIMD matrix products for
  prefill. Keep sliding on the upstream implementation initially because
  history is bounded. Expect BF16 differences from reduction order and
  probability rounding. Keep the original path selectable and gate default
  changes on the independent golden file.

## Implementation and numerical contract

GlobalAttention wraps only the four global attention objects after loading.
The wrapper uses the installed projections and short convolutions and leaves
each visit's cache, SSD payload format and sliding layers unchanged. The
kernel API expects the physical layout returned by these caches, with unit
inner stride and tightly packed rows inside each head. The head stride may
exceed the logical length. It is specific to unsharded BF16 Mini on Metal.

Three SIMD groups process eight query rows per sibling, cooperatively loading
32 keys and values into 16 KiB of threadgroup memory. They skip fully future
tiles and put the zero sink in the last tile or a spare tile. The matrix
fragment lane layout was checked on the M5 Pro. Accumulators, running max and
sum are FP32. As in the measured M5 SDPA path, limiting the probability
operand of P×V to ten explicit mantissa bits improves agreement. On a
synthetic 60 by 60 BF16 test this reduced the fraction of different output
elements from about 11% to below 0.04% after matching tile boundaries.
Packed prefill rounds reconstructed values to BF16 in shared memory.
Decode keeps them in FP32 and uses one SIMD group per KV head and partition.
It loads four channels per lane once for all three heads. The reduction
combines 32 short or 512 long partitions with FP32 normalization. Only the
partition containing index S consumes the sink. Neither path writes scores
to device memory. Scratch is bounded in history length for fixed Q.

The FP32 oracle uses ordinary MLX array operations on small cases, with
BF16-rounded relative bias and MLX dequantization. Tests require maximum
absolute error below 0.01 and mean below 0.001 for the seeded input scale.
Neither tolerance promises greedy identity after 48 visits. See STATUS.md
for the independent gate and first differing positions.

## PROFILE — Phase 3B.2, before optimization

Starting tree f150380, pinned Mini, M5 Pro 16 GPU cores. Run
`uv run python -m bench.prefill_probe --model --out results/raw/profile.jsonl`
with the original runtime and
`uv run python -m bench.prefill_probe --out results/raw/before.jsonl`
for the isolated kernel. Both acquire GpuLock. Times below are wall seconds
and shares of **instrumented** TTFT. Serial evaluation charges each stage
for its own dispatch and wait, changes buffer lifetimes and forces even
otherwise lazy outputs. These percentages do not partition a different,
unprofiled run. Each prompt uses the standard four-needle builder, a
1,024-token warm-up and every chunk through final logits and argmax.

Sliding includes mask, sink/concatenation and SDPA. Projection time includes
Q/K/V, relative features, head preparation, K/V convolutions, gates and
output projection. Mini uses relative logits and global log scaling here,
with no RoPE operation. Residual includes embeddings, loop messages, norms
and residual convolutions between attention and expert calls. Overhead
includes global updates (including packing), ring writes, chunk orchestration,
remaining evaluation including the final logits and inter-chunk cache
clears. The JSON separates these substeps. The last post-TTFT clear is excluded.

### Architectural comparison

Inspected local oMLX 5872dbc as a reference only. Its generic
`custom_kernels/attention/fast.py` decode entry is not the Mini prefill
implementation. The Inkling 2 model and kernel dispatch under
`patches/inkling2` can route D=128 prefill to `utils/nax_attention.py`
after a device check. It uses Metal tensor operations with 16-row SIMD
fragments, 64-query by 32-key blocks, a bounded distance band and explicit
window bounds. It also has a SIMD matrix fallback. The scheduler starts
from 2,048 tokens and can adjust the step. The model combines projection
work, sorts expert routes and specializes residual and convolution work.
Our starting implementation uses eight query rows per sibling, two
threadgroup barriers per 32 keys, and 40 upstream sliding visits that
materialize and concatenate masks. At 32K even eliminating all global
attention would save only 10–11 s. The historical 24.83 s vs 53.50 s
Phase 1 comparison spans different implementations and versions. No trace
establishes the exact historical dispatch or a causal split of that gap.

### Component timings

| Context | KV | TTFT | Global | Sliding | MoE | Projections | Residual | Overhead |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 32K | BF16 | 50.82 | 10.32 (20.3%) | 8.49 (16.7%) | 15.40 (30.3%) | 5.50 (10.8%) | 9.96 (19.6%) | 1.14 (2.2%) |
| 32K | 8-bit | 51.85 | 11.23 (21.7%) | 8.50 (16.4%) | 15.41 (29.7%) | 5.53 (10.7%) | 10.00 (19.3%) | 1.18 (2.3%) |
| 128K | BF16 | 329.51 | 167.80 (50.9%) | 34.36 (10.4%) | 61.13 (18.6%) | 22.01 (6.7%) | 40.04 (12.2%) | 4.18 (1.3%) |
| 128K | 8-bit | 342.99 | 181.36 (52.9%) | 34.34 (10.0%) | 61.10 (17.8%) | 22.00 (6.4%) | 39.96 (11.7%) | 4.22 (1.2%) |

Isolated Q=1,024, S=32K / 128K / 256K, one warm-up then five calls.
BF16 medians 79.28 / 329.93 / 752.15 ms, 8-bit 85.83 / 351.55 / 800.19 ms.
Useful causal QK and PV rates span 4.11–5.12 TFLOP/s. The local empirical
BF16 roof is 24.65 TFLOP/s (best of ten warmed 4096-square MLX GEMMs,
`bench.prefill_probe --dense`). [Apple lists up to 307 GB/s](https://www.apple.com/newsroom/2026/03/apple-debuts-m5-pro-and-m5-max-to-supercharge-the-most-demanding-pro-workflows/)
for M5 Pro. Logical KV throughput counts the prefix once per call, including
8-bit metadata. Cache reuse and repeated loads prevent inferring actual
DRAM traffic from this number. See the report for per-shape samples.

## Phase 3B.2 implementation notes

The M5 path uses Metal Performance Primitives with the cooperative tensor
layout of the installed MLX Metal 4 headers. Each SIMD group handles
16 rows of one query head, with lanes covering two rows by four channels
in each 16×16 fragment. Four groups use the same chronological key bounds.
The common prefix ends on a 32-key boundary before the first query's
1,024-distance band. Its separate dispatch keeps bounds checks and bias
loads out of the long loop. Passing 128 numerator floats, max, denominator
and two alignment floats per query/head preserves the online reduction.
The second dispatch clips future tiles, reads a fixed BF16 projected band
and accounts for a zero-value sink exactly once. The first sliding chunk
can have transposed K/V, so only the bounded sliding views are compacted.
The g17 path reads global slabs with capacity strides in both formats.

Unlike the earlier kernel, the packed path decodes four adjacent bytes in
registers per lane. Explicitly staging shared tiles and keeping the whole
query in registers both lost time in the early 32K screens. Small unrolled
query loads and a barrier halfway through the value channels improved
throughput in the selected variant. The fused expert reducer disables
multiply-add contraction to match the upstream rounded products. The
expert projections and routing stay with the pinned model. No profiling
barriers run in production.

The Q=1,024 scratch bound includes a 48 MiB band, 12.375 MiB carry and
6 MiB output. It depends on chunk size and stays constant with history.
For exact timings and the still-failing greedy gate see
[Phase 3B.2](STATUS.md#phase-3b2--long-context-prefill).
