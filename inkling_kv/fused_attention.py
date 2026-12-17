"""Batch-one Inkling Mini attention. Prefix views keep their slab strides."""

from functools import cache

import mlx.core as mx

# Three SIMD groups share a 32-row KV tile, one group per GQA sibling.
# Each lane owns two adjacent columns of each 8x8 matrix fragment.
_TILE = r"""
uint t = thread_index_in_threadgroup, lane = thread_index_in_simdgroup;
uint g = simdgroup_index_in_threadgroup, kv = threadgroup_position_in_grid.z;
uint h = kv * 3 + g, s = K_shape[2], n = Q_shape[2];
uint row = (lane >> 4)*4 + ((lane >> 1)&3), col = ((lane&8)>>1)+(lane&1)*2;
uint i = threadgroup_position_in_grid.y*8 + row, safe = min(i,n-1);
int pos = int(safe) + offset[0];
uint hi = min(s+1,uint(max(0,offset[0]+int(threadgroup_position_in_grid.y)*8+8)));
// Skip fully future tiles. Place the sink after the final live tile.
hi = min(((hi+31)/32)*32,s)+1;
threadgroup bfloat kt[32*128], vt[32*128];
simdgroup_bfloat8x8 q[16];
simdgroup_float8x8 acc[16];
#pragma clang loop unroll(full)
for (uint a=0;a<16;a++) {
#pragma clang loop unroll(full)
    for (uint b=0;b<2;b++)
        q[a].thread_elements()[b] = Q[(h*n+safe)*128+a*8+col+b];
    acc[a] = make_filled_simdgroup_matrix<float,8,8>(0.f);
}
float m = -1e30f;
float l = 0.f;
for (uint start=0;start<hi;start+=32) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint z=t;z<1024;z+=96) {
        uint j = start+z/32, d = (z%32)*4;
        if (j>=hi-1) {
            for (uint b=0;b<4;b++) kt[z*4+b]=vt[z*4+b]=bfloat(0);
            continue;
        }
        // LOAD
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 scores[4];
    float top = m;
#pragma clang loop unroll(full)
    for (uint u=0;u<4;u++) {
        scores[u] = make_filled_simdgroup_matrix<float,8,8>(0.f);
#pragma clang loop unroll(full)
        for (uint a=0;a<16;a++) {
            simdgroup_bfloat8x8 k;
            simdgroup_load(k, kt+u*1024+a*8,128,ulong2(0),true);
            simdgroup_multiply_accumulate(scores[u],q[a],k,scores[u]);
        }
#pragma clang loop unroll(full)
        for (uint b=0;b<2;b++) {
            uint j = start+u*8+col+b;
            int dist = pos-int(j);
            float bias = 0.f;
            if (uint(dist)<1024) {
#pragma clang loop unroll(full)
                for (uint a=0;a<16;a++)
                    bias += float(R[(safe*24+h)*16+a])*float(W[a*1024+dist]);
            }
            float x = scores[u].thread_elements()[b]*(0.088388347648f*M_LOG2E_F)
                      +M_LOG2E_F*float(bfloat(bias));
            x = (dist>=0 && j<hi-1) ? x : -1e30f;
            if (j==hi-1) x=M_LOG2E_F*float(Sink[h*n+safe]);
            scores[u].thread_elements()[b] = x;
            top = max(top,x);
        }
    }
    top = max(top,simd_shuffle_xor(top,1));
    top = max(top,simd_shuffle_xor(top,8));
    float rescale = fast::exp2(m-top), sum = 0.f;
    simdgroup_float8x8 prob[4];
#pragma clang loop unroll(full)
    for (uint u=0;u<4;u++) {
#pragma clang loop unroll(full)
        for (uint b=0;b<2;b++) {
            float x = scores[u].thread_elements()[b];
            float p = x == -1e30f ? 0.f : fast::exp2(x-top);
            sum += p;
            // Match M5 SDPA product precision (10 mantissa bits), keeping
            // the normalizer and matrix accumulators in FP32.
            prob[u].thread_elements()[b] = as_type<float>(as_type<uint>(p) & 0xffffe000u);
        }
    }
    sum += simd_shuffle_xor(sum,1);
    sum += simd_shuffle_xor(sum,8);
    l = l*rescale+sum;
    m = top;
#pragma clang loop unroll(full)
    for (uint a=0;a<16;a++) {
#pragma clang loop unroll(full)
        for (uint b=0;b<2;b++) acc[a].thread_elements()[b] *= rescale;
#pragma clang loop unroll(full)
        for (uint u=0;u<4;u++) {
            simdgroup_bfloat8x8 vb; simdgroup_float8x8 v;
            simdgroup_load(vb,vt+u*1024+a*8,128);
            for(uint f=0;f<2;f++) v.thread_elements()[f]=float(vb.thread_elements()[f]);
            simdgroup_multiply_accumulate(acc[a],prob[u],v,acc[a]);
        }
    }
}
if (i<n) {
    uint base = (h*n+i)*128;

#pragma clang loop unroll(full)
    for (uint a=0;a<16;a++)
#pragma clang loop unroll(full)
        for (uint b=0;b<2;b++)
            Out[base+a*8+col+b] = bfloat(acc[a].thread_elements()[b]/l);
}
"""
_DENSE = r"""
#pragma clang loop unroll(full)
for (uint b=0;b<4;b++) {
    kt[z*4+b] = K[kv*K_strides[1]+j*128+d+b];
    vt[z*4+b] = V[kv*V_strides[1]+j*128+d+b];
}
"""
_PACKED = r"""
uint k = K[kv*K_strides[1]+j*(4*KBits)+d*KBits/32] >> ((d*KBits)%32);
uint v = V[kv*V_strides[1]+j*(4*VBits)+d*VBits/32] >> ((d*VBits)%32);
uint a = kv*KS_strides[1]+j*(128/G)+d/G;
#pragma clang loop unroll(full)
for (uint b=0;b<4;b++) {
    kt[z*4+b] = bfloat(float((k>>(KBits*b))&((1u<<KBits)-1))*float(KS[a])+float(KB[a]));
    vt[z*4+b] = bfloat(float((v>>(VBits*b))&((1u<<VBits)-1))*float(VS[a])+float(VB[a]));
}
"""
# Each SIMD group streams every P-th key once for the three sibling heads.
# Store partials with the split index contiguous for coalesced reduction.
_DECODE = r"""
uint lane=thread_index_in_simdgroup, d=lane*4, kv=threadgroup_position_in_grid.z;
uint part=threadgroup_position_in_grid.x, s=K_shape[2];
float4 q[3], acc[3];
float m[3], l[3];
for (uint g=0;g<3;g++) {
    q[g]=float4(((const device bfloat4*)Q)[(kv*3+g)*32+lane])*0.088388347648f;
    acc[g]=0.f; m[g]=-1e30f; l[g]=0.f;
}
for (uint j=part;j<=s;j+=P) {
    if (j<s && int(j)>offset[0]) continue;
    float4 key=0.f, value=0.f;
    if (j<s) {
        // LOAD
    }
    int dist=offset[0]-int(j);
#pragma clang loop unroll(full)
    for (uint g=0;g<3;g++) {
        uint h=kv*3+g;
        float x=simd_sum(dot(q[g],key));
        if (j==s) x=float(Sink[h]);
        else if (uint(dist)<1024) {
            float bias=0.f;
            for (uint a=0;a<16;a++) bias+=float(R[h*16+a])*float(W[a*1024+dist]);
            x+=float(bfloat(bias));
        }
        float top=max(x,m[g]), a=fast::exp(m[g]-top), b=fast::exp(x-top);
        acc[g]=acc[g]*a+value*b;
        l[g]=l[g]*a+b; m[g]=top;
    }
}
for (uint g=0;g<3;g++) {
    uint base=(kv*3+g)*130*P+part;
    if (!lane) { Out[base+128*P]=m[g]; Out[base+129*P]=l[g]; }
    for (uint b=0;b<4;b++) Out[base+(d+b)*P]=acc[g][b];
}
"""
_DECODE_DENSE = r"""
key=float4(*(const device bfloat4*)(K+kv*K_strides[1]+j*128+d));
value=float4(*(const device bfloat4*)(V+kv*V_strides[1]+j*128+d));
"""
_DECODE_PACKED = r"""
uint a=kv*KS_strides[1]+j*(128/G)+d/G;
uint k=K[kv*K_strides[1]+j*(4*KBits)+d*KBits/32];
uint v=V[kv*V_strides[1]+j*(4*VBits)+d*VBits/32];
auto unpack = [&](uint word,uint bits) -> float4 {
    if (bits == 4)
        return float4((uint4(word >> ((d & 4)*4)) >> uint4(0,4,8,12)) & 15u);
    return float4(as_type<uchar4>(word));
};
key=unpack(k,KBits)*float(KS[a])+float(KB[a]);
value=unpack(v,VBits)*float(VS[a])+float(VB[a]);
"""
_REDUCE = r"""
uint h=threadgroup_position_in_grid.y, d=threadgroup_position_in_grid.x;
uint lane=thread_index_in_simdgroup, base=h*130*P+lane;
float m=-1e30f, l=0.f, acc=0.f;
for (uint p=0;p<P;p+=32) m=max(m,A[base+128*P+p]);
m=simd_max(m);
for (uint p=0;p<P;p+=32) {
    float f=fast::exp(A[base+128*P+p]-m);
    acc+=A[base+d*P+p]*f;
    l+=A[base+129*P+p]*f;
}
float x=simd_sum(acc)/simd_sum(l);
if (!lane) Out[h*128+d]=bfloat(x);
"""


@cache
def _kernel(packed, decode):
    body, loads = (
        (_DECODE, (_DECODE_DENSE, _DECODE_PACKED)) if decode else (_TILE, (_DENSE, _PACKED))
    )
    return mx.fast.metal_kernel(
        name=f"mini_{int(packed)}_{int(decode)}",
        input_names=["Q", "R", "W", "Sink", "offset", "K", "V"]
        + (["KS", "KB", "VS", "VB"] if packed else []),
        output_names=["Out"],
        source=body.replace("// LOAD", loads[packed]),
        ensure_row_contiguous=False,
    )


@cache
def _reduce():
    return mx.fast.metal_kernel(
        name="mini_reduce", input_names=["A"], output_names=["Out"], source=_REDUCE
    )


@cache
def supports_mpp():
    return str(mx.device_info()["architecture"]).startswith("applegpu_g17")


def attention(q, k, v, r, w, *, sinks, offset, sliding=False, sampled=False, compact=False):
    """Use chronological prefix views returned by the fixed-capacity caches."""
    n = q.shape[2]
    packed = isinstance(k, (tuple, list))
    keys, values = (k[0], v[0]) if packed else (k, v)
    s = keys.shape[2]
    group = 64
    if packed:
        if len(k) != 3 or len(v) != 3 or k[1].shape[-1] not in (1, 2, 4):
            raise ValueError("expected affine groups of 32, 64 or 128")
        group = 128 // k[1].shape[-1]
        if any(
            a.shape != (1, 8, s, 128 // group) or a.dtype != mx.bfloat16 for a in (*k[1:], *v[1:])
        ):
            raise ValueError("invalid scale or bias slab")
    if (
        q.shape != (1, 24, n, 128)
        or keys.shape[:3] != (1, 8, s)
        or keys.shape[-1] not in ((16, 32) if packed else (128,))
        or values.shape[:3] != keys.shape[:3]
        or values.shape[-1] not in ((16, 32) if packed else (128,))
        or r.shape != (1, n, 24, 16)
        or w.shape != (16, 1024)
        or sinks.size != 24 * n
        or min(n, s) < 1
        or any(a.dtype != mx.bfloat16 for a in (q, r, w, sinks))
        or keys.dtype != (mx.uint32 if packed else mx.bfloat16)
        or values.dtype != keys.dtype
    ):
        raise ValueError("expected Mini BF16 attention geometry")
    if n > 1 and supports_mpp():
        from .prefill import prefill

        return prefill(
            q,
            k,
            v,
            r,
            w,
            sinks=sinks,
            offset=offset,
            group=group,
            sliding=sliding,
            sampled=sampled,
            compact=compact,
        )
    if sliding:
        raise ValueError("sliding prefill requires Metal 4 on M5 and multiple queries")
    parts = (32 if s < 1024 else 512) if n == 1 else 1
    threads = 32 if n == 1 else 96
    dtype = mx.float32 if parts > 1 else q.dtype
    inputs = [mx.contiguous(x) for x in (q, r, w, sinks)]
    inputs.extend([mx.array([offset], mx.int32), keys, values])
    if packed:
        inputs.extend([*k[1:], *v[1:]])
    out = _kernel(packed, n == 1)(
        inputs=inputs,
        template=[
            ("P", parts),
            ("G", group),
            ("KBits", keys.shape[-1] // 4 if packed else 8),
            ("VBits", values.shape[-1] // 4 if packed else 8),
        ],
        grid=(threads * parts, (n + 7) // 8, 8),
        threadgroup=(threads, 1, 1),
        output_shapes=[(24, parts, 130) if parts > 1 else q.shape],
        output_dtypes=[dtype],
    )[0]
    if parts == 1:
        return out
    return _reduce()(
        inputs=[out],
        template=[("P", parts)],
        grid=(128 * 32, 24, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[q.shape],
        output_dtypes=[q.dtype],
    )[0]


def scale_queries(q, r, offset, config):
    floor = config.log_scaling_n_floor
    if floor is None:
        return q, r
    positions = mx.arange(q.shape[1]) + offset + 1
    tau = 1 + config.log_scaling_alpha * mx.log(mx.maximum(positions / floor, 1))
    return tuple((a.astype(mx.float32) * tau[:, None, None]).astype(a.dtype) for a in (q, r))


class FusedAttention:
    """Per-instance callable forwarding projections to the pinned Mini module."""

    def __init__(self, original):
        self.original = original
        self.sample_until = 0
        self.compact = False

    def __call__(self, x, key_input=None, value_input=None, cache=None, conv_mask=None):
        a = self.original
        if cache is None:
            raise ValueError("fused attention requires a cache")
        if a.is_sliding and x.shape[1] == 1:
            return a(x, key_input, value_input, cache, conv_mask)
        kv, conv = cache
        ki = x if key_input is None else key_input
        vi = x if value_input is None else value_input
        k = a._project(a.k_proj, ki)
        v = a._project(a.v_proj, vi)
        if a.is_sliding:
            k = a.k_sconv(k, conv, conv_mask)
            v = a.v_sconv(v, conv, conv_mask)
        else:
            k = a.k_sconv(k, ki, conv, conv_mask)
            v = a.v_sconv(v, vi, conv, conv_mask)
        q, k, v, r = a._prepare_heads(x, k, v)
        offset = kv.offset
        if not a.is_sliding:
            q, r = scale_queries(q, r, offset, a.config)
        q, k, v = (t.transpose(0, 2, 1, 3) for t in (q, k, v))
        k, v = kv.update_and_fetch(k, v)
        if a.is_sliding:
            offset = k.shape[2] - x.shape[1]
            # The first chunk can be a transposed view. These copies are
            # bounded by window + chunk, unlike a global prefix.
            k, v = mx.contiguous(k), mx.contiguous(v)
        sinks = a.sink_proj(x).transpose(0, 2, 1)
        out = attention(
            q,
            k,
            v,
            r,
            a.rel_proj.astype(x.dtype),
            sinks=sinks,
            offset=offset,
            sliding=a.is_sliding,
            compact=self.compact,
            sampled=not a.is_sliding and offset + x.shape[1] <= self.sample_until,
        )
        out = out.transpose(0, 2, 1, 3).reshape(1, x.shape[1], -1)
        gate = mx.sigmoid(a._project(a.gate_proj, x).astype(mx.float32))
        return a._project(a.o_proj, (out.astype(mx.float32) * gate).astype(x.dtype))
