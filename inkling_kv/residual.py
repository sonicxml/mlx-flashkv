"""Prefill fast paths for Inkling 2 Mini's convolution and loop messages."""

from functools import cache

import mlx.core as mx


@cache
def _conv():
    return mx.fast.metal_kernel(
        name="mini_conv_residual",
        input_names=["X", "History", "W", "Residual"],
        output_names=["Y", "Next"],
        source=r"""
        uint t = thread_position_in_grid.y, c = thread_position_in_grid.x;
        uint width = X_shape[2]/4, n = X_shape[1], i = t*width+c;
        auto rows = (const device bfloat4*)X;
        auto history = (const device float4*)History;
        float4 x = float4(rows[i]), sum = 0.f;
        #pragma clang loop unroll(full)
        for (uint j=0; j<4; ++j) {
            float4 v = t+j<3 ? history[(t+j)*width+c] : float4(rows[(t+j-3)*width+c]);
            float4 w = float4(W[c*16+j], W[c*16+4+j], W[c*16+8+j], W[c*16+12+j]);
            sum = fma(v,w,sum);
        }
        // Round the convolution and skip connection before adding the residual.
        float4 out = float4(bfloat4((sum+x)/2.23606797749979f));
        if constexpr (Add) out += float4(((const device vec<R,4>*)Residual)[i]);
        ((device vec<T,4>*)Y)[i] = vec<T,4>(out);
        if (t>=n-3) ((device float4*)Next)[(t+3-n)*width+c] = x;
        """,
    )


class PrefillConvolution:
    """Write exactly three FP32 history rows without retaining the chunk."""

    def __init__(self, original):
        self.original = original

    def __call__(self, x, cache=None, mask=None, residual=None, output_dtype=None):
        layer = self.original
        b, n, width = x.shape
        dtype = x.dtype if output_dtype is None else output_dtype
        state = cache[layer.conv_idx] if cache is not None else None
        if (
            b != 1
            or n <= 8
            or width % 4
            or layer.training
            or layer.kernel_size != 4
            or layer.conv.weight.shape != (width, 4, 1)
            or mask is not None
            or getattr(cache, "is_speculating", False)
            or x.dtype != mx.bfloat16
            or dtype not in (mx.bfloat16, mx.float32)
            or (state is not None and (state.shape != (1, 3, width) or state.dtype != mx.float32))
            or (
                residual is not None
                and (residual.shape != x.shape or residual.dtype not in (mx.bfloat16, mx.float32))
            )
        ):
            return layer(x, cache, mask, residual, output_dtype)

        if state is None:
            state = mx.zeros((1, 3, width), mx.float32)
        skip = x if residual is None else residual
        y, history = _conv()(
            inputs=[x, state, layer.conv.weight, skip],
            template=[("Add", residual is not None), ("R", skip.dtype), ("T", dtype)],
            grid=(width // 4, n, 1),
            threadgroup=(min(192, width // 4), 1, 1),
            output_shapes=[x.shape, state.shape],
            output_dtypes=[dtype, mx.float32],
        )
        if cache is not None:
            cache[layer.conv_idx] = history
        return y


@mx.compile
def _blend(x, message, forget, gain):
    return (1 - mx.tanh(forget)) * x + mx.tanh(gain) * message


class PrefillController:
    """Narrow the two normalized inputs before joining and fuse the final blend."""

    def __init__(self, original):
        self.original = original

    def __call__(self, x, message):
        layer = self.original
        if x.shape[1] <= 8 or layer.training:
            return layer(x, message)
        dtype = layer.down_weight.dtype
        inputs = [mx.fast.rms_norm(v, None, layer.eps).astype(dtype) for v in (x, message)]
        hidden = (mx.concatenate(inputs, axis=-1) @ layer.down_weight.T).astype(mx.float32)
        return _blend(x, message, hidden @ layer.forget_weight.T, hidden @ layer.gain_weight.T)
