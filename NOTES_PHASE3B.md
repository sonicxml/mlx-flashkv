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
