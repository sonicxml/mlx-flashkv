"""Optional 4-bit affine refinement for BF16 global KV with groups of 32."""

from functools import cache

import mlx.core as mx


@cache
def _kernel():
    return mx.fast.metal_kernel(
        name="inkling_affine_fit",
        input_names=["X", "Codes", "Scales", "Biases"],
        output_names=["Q", "S", "B"],
        source=r"""
        // A SIMD group fits one 32-channel affine map. Use the original
        // quantizer as the incumbent, including its exact BF16 parameters.
        uint i=thread_position_in_grid.x, g=i/32, lane=thread_index_in_simdgroup;
        uint shift=(lane%8)*4;
        float x=float(X[i]);
        float code=float((Codes[i/8]>>shift)&15u);
        float scale=float(Scales[g]), bias=float(Biases[g]);
        float residual=x-(scale*code+bias);
        float best=simd_sum(residual*residual);
        uint winner=uint(code);
        float s=scale, b=bias;
        float mean=simd_sum(x)*(1.f/32);
        // Alternating least squares: fit the affine map, then choose
        // nearest codes under the actual rounded storage parameters.
        #pragma clang loop unroll(full)
        for (uint step=0; step<3; ++step) {
            float center=simd_sum(code)*(1.f/32);
            float dc=code-center, var=simd_sum(dc*dc);
            if (var==0.f) break;
            float slope=float(bfloat(simd_sum(dc*(x-mean))/var));
            if (slope==0.f || !isfinite(slope)) break;
            float intercept=float(bfloat(mean-slope*center));
            code=clamp(rint((x-intercept)/slope),0.f,15.f);
            float e=x-(slope*code+intercept);
            float loss=simd_sum(e*e);
            if (loss<best) {
                best=loss; winner=uint(code); s=slope; b=intercept;
            }
        }
        uint word=winner<<shift;
        word |= simd_shuffle_xor(word,1);
        word |= simd_shuffle_xor(word,2);
        word |= simd_shuffle_xor(word,4);
        if ((lane&7)==0) Q[i/8]=word;
        if (lane==0) { S[g]=bfloat(s); B[g]=bfloat(b); }
        """,
    )


def fit(x):
    """Fit only new rows, with the same size and packed layout as MLX."""
    if x.dtype != mx.bfloat16 or x.shape[-1] % 32:
        raise ValueError("expected BF16 groups of 32")
    parts = mx.quantize(x, group_size=32, bits=4)
    return tuple(
        _kernel()(
            inputs=[x, *parts],
            grid=(x.size, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[p.shape for p in parts],
            output_dtypes=[p.dtype for p in parts],
        )
    )
