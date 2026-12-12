"""Fuse the inverse route permutation with Mini's weighted expert reduction."""

from functools import cache

import mlx.core as mx


@cache
def _combine():
    return mx.fast.metal_kernel(
        name="mini_combine_routes",
        input_names=["Rows", "Order", "Weights"],
        output_names=["Out"],
        source=r"""
        // MLX rounds the individual products before summing in route order.
        #pragma clang fp contract(off)
        uint token = thread_position_in_grid.y, col = thread_position_in_grid.x;
        uint width = Rows_shape[2]/4;
        float4 sum = 0.f;
        #pragma clang loop unroll(full)
        for (uint i=0;i<8;++i) {
            uint slot = token*8+i;
            uint src = Order[slot]*width+col;
            float4 value = float4(((const device bfloat4*)Rows)[src]);
            sum += value*Weights[slot];
        }
        ((device bfloat4*)Out)[token*width+col] = bfloat4(sum);
        """,
    )


class PrefillMoE:
    """Keep pinned routing, activation and expert projections, including NVFP4 scales."""

    def __init__(self, original):
        self.original = original

    def __call__(self, x, speculative_verify=False):
        from mlx_vlm.models.inkling2.language import _route

        a = self.original
        batch, n, width = x.shape
        if (
            speculative_verify
            or n <= 8
            or a.top_k != 8
            or batch != 1
            or a.training
            or a.sharding_group is not None
            or width % 4
            or x.dtype != mx.bfloat16
        ):
            return a(x, speculative_verify=speculative_verify)

        indices, weights = _route(x, a.gate_weight, a.e_score_correction_bias, 8, a.route_scale)
        ids = indices.flatten()
        order = mx.argsort(ids)
        experts = ids[order]
        rows = mx.take(x[0], order // 8, axis=0)[:, None, :]
        mlp = a.switch_mlp
        up = mlp.up_proj(rows, experts, sorted_indices=True)
        gate = mlp.gate_proj(rows, experts, sorted_indices=True)
        down = mlp.down_proj(mlp.activation(up, gate), experts, sorted_indices=True)
        return _combine()(
            inputs=[down, mx.argsort(order), weights],
            grid=(width // 4, n, 1),
            threadgroup=(192, 1, 1),
            output_shapes=[x.shape],
            output_dtypes=[x.dtype],
        )[0]
