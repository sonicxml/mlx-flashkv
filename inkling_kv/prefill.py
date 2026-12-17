"""Metal 4 attention for Mini's 128-channel heads on Apple M5.

Run the common prefix separately so the compiler can omit mask and tail
logic from the long loop. Continue the same FP32 online reduction over
the remaining keys. Sliding queries only need the second dispatch.
"""

from functools import cache

import mlx.core as mx


def _sample_groups(cut: int, *, compact=False) -> int:
    """Count 32-key samples in the middle, excluding both dense edges.

    Through 272K prefix keys, every interval contains at most three
    keys. Three sibling query heads then cover all of them collectively.
    Cap at 96K prefix reads per head to bound work at longer contexts.
    """
    if compact:
        # Allow gaps between sibling heads on low-novelty chunks only.
        return 128 if cut > 12288 else 0
    middle = cut // 32 - 256
    return min(2816, max(768, (middle + 2) // 3)) if middle > 768 else 0


_HEADER = r"""
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

// M5 cooperative tensor layout: a lane holds two rows eight apart and
// four contiguous channels per 16x16 fragment. Pair adjacent fragments
// to issue a 16x32 product with FP32 accumulation.
template<bool transpose, typename T>
inline void product(thread const vec<T,4>* lhs, thread const bfloat4* rhs,
                    thread float4* dest) {
    using namespace mpp::tensor_ops;
    constexpr auto shape = matmul2d_descriptor(
        16,32,16,false,transpose,true,matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<shape, execution_simdgroup> op;
    auto a = op.template get_left_input_cooperative_tensor<T,bfloat,float>();
    auto b = op.template get_right_input_cooperative_tensor<T,bfloat,float>();
    auto c = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(a)>,
                                                   remove_addrspace_t<decltype(b)>,float>();
    #pragma clang loop unroll(full)
    for (int i=0; i<16; ++i) {
        if (i<8) a[i] = lhs[i/4][i%4];
        b[i] = rhs[i/4][i%4];
        c[i] = dest[i/4][i%4];
    }
    op.run(a,b,c);
    #pragma clang loop unroll(full)
    for (int i=0; i<16; ++i) dest[i/4][i%4] = c[i];
}

inline float rowsum(float4 x) {
    float partial = (x.x+x.y)+(x.z+x.w);
    partial += simd_shuffle_xor(partial,1);
    return partial + simd_shuffle_xor(partial,8);
}

// Index a 32 x 128 BF16 tile in bfloat4 units. Permute the eight
// 16-channel blocks by row so the eight rows of a matrix fragment
// access different blocks instead of hitting the same banks.
inline int tile_index(int row, int channel) {
    return row*32 + ((channel/4) ^ ((row & 7)*4));
}
"""

_DENSE = r"""
return *(const device bfloat4*)(data + head + j*128 + d);
"""
_PACKED = r"""
uint index = kv*KS_strides[1] + j*(128/G) + d/G;
// Each lane needs four consecutive channels. Paired lanes share one
// 32-bit word at four bits per channel. MLX packs low nibble first.
uint word = data[head + j*(4*Bits) + d*Bits/32];
float4 x;
if (Bits == 4) {
    x = float4((uint4(word >> ((d & 4)*4)) >> uint4(0,4,8,12)) & 15u);
} else {
    x = float4(as_type<uchar4>(word));
}
return bfloat4(x*float(scales[index]) + float(biases[index]));
"""

_BODY = r"""
const int h = threadgroup_position_in_grid.z, kv = h/3;
const int n = Q_shape[2], s = K_shape[2];
// All SIMD groups must agree on loop bounds at the barriers. Clamp
// reads for partial query tiles and predicate only the final stores.
const int block = threadgroup_position_in_grid.y*BQ;
const int first = block + simdgroup_index_in_threadgroup*16;

const int lane = thread_index_in_simdgroup;
const int row = (lane>>4)*4 + ((lane>>1)&3);
const int col = (lane&8) + (lane&1)*4;
const int base = block + offset[0];
const int lo = Sliding ? max(0,base-1023)/32*32 : 0;
const int end = min(s, max(0,base+BQ+31)/32*32);
const device bfloat4* q0=(const device bfloat4*)(Q+(h*n+min(n-1,first+row))*128+col);
const device bfloat4* q1=(const device bfloat4*)(Q+(h*n+min(n-1,first+row+8))*128+col);
auto read4 = [&](const device auto* data, uint head, int j, int d, bool tail
                 // PARAMS
                 ) -> bfloat4 {
    if (tail && j>=end) return bfloat4(0);
    // LOAD
};

float4 out[16] = {};
float2 denom = 0.f, peak = -1e30f;
const int carry = (h*n+first+row)*132+col;
if constexpr (Resume) {
    #pragma clang loop unroll(full)
    for(int r=0;r<2;++r) {
        if(first+row+8*r<n) {
            int p = carry + r*8*132;
            peak[r] = State[p-col+128];
            denom[r] = State[p-col+129];
            #pragma clang loop unroll(full)
            for (int d=0;d<8;++d) out[2*d+r]=*(const device float4*)(State+p+d*16);
        }
    }
}
// Only the packed, fully visible prefix uses wider query tiles.
constexpr bool reuse = BQ > 64;
threadgroup bfloat4 keys[reuse ? 1024 : 1], values[reuse ? 1024 : 1];
// Prime one tile, then unpack the next into registers before P @ V.
// The two barriers still protect the single shared pair of K/V tiles.
constexpr int chunks = 1024 / (2*BQ);
bfloat4 nextK[chunks], nextV[chunks];
auto prefetch = [&](int2 location) {
    #pragma clang loop unroll(full)
    for (int i=0;i<chunks;++i) {
        int z=thread_index_in_threadgroup+i*2*BQ;
        int j=location.x+(z/32)*location.y, d=4*(z%32);
        nextK[i]=read4(K,kv*K_strides[1],j,d,false /* KQ */);
        nextV[i]=read4(V,kv*V_strides[1],j,d,false /* VQ */);
    }
};
// Map a logical tile to (start, stride). Keep the first 32 and last
// 224 tiles. Each middle tile represents 32 equal-width
// strata. Sample one key in each, varying the phase across GQA heads.
// Stride is also the number of keys represented by each sample.
const int groups = Sampled ? offset[2] : 0;
const int stop = Sampled ? (groups+256)*32 : offset[1];
auto locate = [&](int pos) -> int2 {
    if constexpr (Sampled) {
        int tile = pos/32;
        if (tile>=groups+32) return int2(offset[1]-stop+pos,1);
        if (tile>=32) {
            int middle = offset[1]/32-256;
            int left = (tile-32)*middle/groups, right = (tile-31)*middle/groups;
            int stride = right-left;
            int phase = ((h%3)*2+1)*stride/6;
            return int2(1024+32*left+phase,stride);
        }
    }
    return int2(pos,1);
};
auto consume = [&](int pos, bool tail) {
    int2 location = locate(pos);
    int start = location.x;
    if constexpr (reuse) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (int i=0;i<chunks;++i) {
            int z=thread_index_in_threadgroup+i*2*BQ;
            int dst=tile_index(z/32,4*(z%32));
            keys[dst]=nextK[i];
            values[dst]=nextV[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float4 tile[4] = {};
    #pragma clang loop unroll_count(4)
    for (int d=0;d<8;++d) {
        bfloat4 key[4];
        #pragma clang loop unroll(full)
        for (int i=0;i<4;++i) {
            int j = row+i*8, c = d*16+col;
            key[i] = reuse ? keys[tile_index(j,c)]
                           : read4(K,kv*K_strides[1],start+j*location.y,c,tail /* KQ */);
        }
        bfloat4 sq[2] = {q0[d*4], q1[d*4]};
        product<true>(sq,key,tile);
    }

    float2 adjust;
    #pragma clang loop unroll(full)
    for (int r=0;r<2;++r) {
        int qi = min(n-1,first+row+8*r);
        float4 top = peak[r];
        #pragma clang loop unroll(full)
        for (int i=r;i<4;i+=2) {
            tile[i] *= 0.088388347648f * M_LOG2E_F;
            // exp2(logit + log2(count)) gives the sampled keys the mass
            // of their stratum, including relative to the unscaled sink.
            if constexpr (Sampled) tile[i] += fast::log2(float(location.y));
            if constexpr (!Prefix) {
                // A complete tile spans distances [base-start-31,
                // base-start+BQ-1]. Only edge tiles need lane masks.
                if (!tail && base-start>=31 && base+BQ-start<=1024) {
                    int dist0 = qi+offset[0]-start-col-(i/2)*16;
                    const device bfloat* addr=Band+(qi*24+h)*1024;
                    float4 bias;
                    #pragma clang loop unroll(full)
                    for (int f=0;f<4;++f) bias[f]=float(addr[dist0-f]);
                    tile[i]+=bias*M_LOG2E_F;
                } else {
                    #pragma clang loop unroll(full)
                    for (int f=0;f<4;++f) {
                        int j=start+col+(i/2)*16+f;
                        int dist=qi+offset[0]-j;
                        if (j==end) tile[i][f]=float(Sink[h*n+qi])*M_LOG2E_F;
                        else if (j>end || dist<0 || (Sliding && dist>=1024)) tile[i][f]=-INFINITY;
                        else if (dist<1024)
                            tile[i][f]+=float(Band[(qi*24+h)*1024+dist])*M_LOG2E_F;
                    }
                }
            }
            top = max(top,tile[i]);
        }
        float m = max(max(top.x,top.y),max(top.z,top.w));
        m = max(m,simd_shuffle_xor(m,1));
        m = max(m,simd_shuffle_xor(m,8));
        adjust[r] = fast::exp2(peak[r]-m);
        peak[r] = m;
        denom[r] *= adjust[r];
        #pragma clang loop unroll(full)
        for (int i=r;i<4;i+=2) {
            tile[i] = fast::exp2(tile[i]-m);
            denom[r] += rowsum(tile[i]);
        }
    }

    if constexpr (reuse) {
        if (pos+32<stop) prefetch(locate(pos+32));
    }
    simdgroup_barrier(mem_flags::mem_none);
    #pragma clang loop unroll(full)
    for (int d=0;d<4;++d) {
        if (!reuse && d==2) threadgroup_barrier(mem_flags::mem_none);
        #pragma clang loop unroll(full)
        for (int i=0;i<4;++i) out[d*4+i] *= adjust[i%2];
        #pragma clang loop unroll(full)
        for (int u=0;u<2;++u) {
            bfloat4 value[4];
            #pragma clang loop unroll(full)
            for (int i=0;i<4;++i) {
                int j = u*16+row+(i%2)*8, c = d*32+(i/2)*16+col;
                value[i] = reuse ? values[tile_index(j,c)]
                                 : read4(V,kv*V_strides[1],start+j*location.y,c,tail /* VQ */);
            }
            product<false>(tile+u*2,value,out+d*4);
        }
    }
};
if constexpr (Prefix) {
    if constexpr (reuse) prefetch(locate(0));
    for (int j=0;j<stop;j+=32) consume(j,false);
} else {
    int j=max(offset[1],min(lo,end/32*32));
    for (;j+32<=end;j+=32) consume(j,false);
    // The sink follows the live keys and has zero V.
    consume(j,true);
}
#pragma clang loop unroll(full)
for (int r=0;r<2;++r) {
    int qi=first+row+8*r;
    if(qi>=n) continue;
    if constexpr (Prefix) {
        int p = carry + r*8*132;
        if(!col) *(device float4*)(Out+p+128)=float4(peak[r],denom[r],0.f,0.f);
        #pragma clang loop unroll(full)
        for(int d=0;d<8;++d) *(device float4*)(Out+p+d*16)=out[2*d+r];
    } else {
        #pragma clang loop unroll(full)
        for(int d=0;d<8;++d)
            *(device bfloat4*)(Out+(h*n+qi)*128+col+d*16)=bfloat4(out[2*d+r]*(1.f/denom[r]));
    }
}
"""


@cache
def _kernel(packed):
    body = _BODY.replace("// LOAD", _PACKED if packed else _DENSE)
    names = ["Q", "Band", "Sink", "offset", "K", "V", "State"]
    if packed:
        names.extend(["KS", "KB", "VS", "VB"])
        body = (
            body.replace(
                "// PARAMS", ", uint Bits, const device bfloat* scales, const device bfloat* biases"
            )
            .replace("/* KQ */", ", KBits, KS, KB")
            .replace("/* VQ */", ", VBits, VS, VB")
        )
    return mx.fast.metal_kernel(
        name=f"mini_mpp_{int(packed)}",
        input_names=names,
        output_names=["Out"],
        header=_HEADER,
        source=body,
        ensure_row_contiguous=False,
    )


def prefill(q, k, v, r, w, *, sinks, offset, group, sliding, sampled=False, compact=False):
    packed = isinstance(k, (tuple, list))
    keys, values = (k[0], v[0]) if packed else (k, v)
    n = q.shape[2]
    # Project exactly 1024 backward distances per query regardless of S.
    # All earlier complete tiles have zero bias and are fully visible.
    band = mx.contiguous(r @ w)
    cut = 0 if sliding else max(0, min(keys.shape[2], offset - 1023)) // 32 * 32
    groups = _sample_groups(cut, compact=compact) if sampled else 0
    inputs = [
        mx.contiguous(q),
        band,
        mx.contiguous(sinks),
        mx.array([offset, cut, groups], mx.int32),
        keys,
        values,
    ]
    scales = [*k[1:], *v[1:]] if packed else []

    def run(prefix, state):
        # One SIMD group processes 16 queries. Use 16 groups only if
        # pairing 128-row tiles adds no padding and leaves enough work.
        rows = 64
        if prefix and packed and n >= 128:
            rows = 256 if n > 384 and (n + 127) // 128 % 2 == 0 else 128
        threads = 2 * rows
        return _kernel(packed)(
            inputs=[*inputs, state, *scales],
            template=[
                ("G", group),
                ("KBits", keys.shape[-1] // 4 if packed else 8),
                ("VBits", values.shape[-1] // 4 if packed else 8),
                ("BQ", rows),
                ("Sliding", sliding),
                ("Sampled", prefix and bool(groups)),
                ("Prefix", prefix),
                ("Resume", not prefix and bool(cut)),
            ],
            grid=(threads, (n + rows - 1) // rows, 24),
            threadgroup=(threads, 1, 1),
            output_shapes=[(1, 24, n, 132) if prefix else q.shape],
            output_dtypes=[mx.float32 if prefix else q.dtype],
        )[0]

    # Keep the unused argument in Metal's device address space too. Each
    # live row is 128 accumulators, max, sum and two float4 alignment slots.
    state = mx.zeros((64,), mx.float32)
    if cut:
        state = run(True, state)
    return run(False, state)
