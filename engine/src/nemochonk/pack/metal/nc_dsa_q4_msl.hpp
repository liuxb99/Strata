// Experimental opt-in supplemental Metal library. Official metallib is unchanged.
#pragma once
static constexpr const char* nc_dsa_q4_msl = R"MSL(
#include <metal_stdlib>
using namespace metal;
// Nano CUDA c09449a6a block ABI. Metal source input is F32, rounded to the
// same FP16 cache boundary as legacy Metal before quantization.
#if defined(NC_DSA_Q8)
#define nc_q4_dsa_kv_write nc_q8_dsa_kv_write
#define nc_q4_dsa_attn nc_q8_dsa_attn
#define nc_q4_dsa_attn_part nc_q8_dsa_attn_part
#define NC_KV_ROW 272u
#define NC_KV_BLOCK 34u
inline void nc_q4_write(device const float* src,device uchar* dst,uint tid,uint lane) {
    float x=float(half(src[tid]));
    float a=simd_max(abs(x));
    float d=a*(1.0f/127.0f);
    float id=a>0.0f ? 127.0f/a : 0.0f;
    int q=clamp(int(rint(x*id)),-127,127);
    if(lane==0) {
        ushort bits=as_type<ushort>(half(d));
        dst[0]=uchar(bits & 255);dst[1]=uchar(bits>>8);
    }
    dst[2+lane]=as_type<uchar>(char(q));
}
inline float nc_q4_get(device const uchar* row,uint i) {
    device const uchar* b=row+(i>>5)*NC_KV_BLOCK;
    ushort bits=ushort(b[0]) | ushort(ushort(b[1])<<8);
    return float(as_type<half>(bits))*float(as_type<char>(b[2+(i&31u)]));
}
#else
#define NC_KV_ROW 144u
#define NC_KV_BLOCK 18u
inline void nc_q4_write(device const float* src,device uchar* dst,uint tid,uint lane) {
    float x=float(half(src[tid]));
    float a=simd_max(abs(x));
    float m=simd_max(abs(x)==a ? x : -INFINITY);
    float d=m*(-0.125f);
    float id=d!=0.0f ? 1.0f/d : 0.0f;
    uint xi=uint(clamp(int(rint(x*id+8.0f)),0,15));
    uint hi=simd_shuffle_down(xi,16);
    if(lane==0) {
        ushort bits=as_type<ushort>(half(d));
        dst[0]=uchar(bits & 255);dst[1]=uchar(bits>>8);
    }
    if(lane<16) dst[2+lane]=uchar(xi | (hi<<4));
}
inline float nc_q4_get(device const uchar* row,uint i) {
    device const uchar* b=row+(i>>5)*18u;
    ushort bits=ushort(b[0]) | ushort(ushort(b[1])<<8);
    uint j=i&31u, pkt=b[2u+(j&15u)];
    uint q=j<16u ? pkt&15u : pkt>>4;
    return float(as_type<half>(bits))*float(int(q)-8);
}
#endif
inline float4 nc_q4_get4(device const uchar* row,uint i) {
    return float4(nc_q4_get(row,i),nc_q4_get(row,i+1),nc_q4_get(row,i+2),nc_q4_get(row,i+3));
}


inline float nc_tg_sum(float v, threadgroup float* sm, uint tid, uint nthr) {
    v = simd_sum(v);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if ((tid & 31u) == 0u) sm[tid >> 5] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float a = 0.0f;
    const uint nw = (nthr + 31u) >> 5;
    for (uint i = 0; i < nw; ++i) a += sm[i];
    return a;
}

kernel void nc_q4_dsa_kv_write(device const float* k [[buffer(0)]], device const float* v [[buffer(1)]],
                            device const float* ikraw [[buffer(2)]], device const float* ikw [[buffer(3)]],
                            device const float* ikb [[buffer(4)]], device uchar* kc [[buffer(5)]],
                            device uchar* vc [[buffer(6)]], device half* ikc [[buffer(7)]],
                            constant uint& pos0 [[buffer(8)]], uint t [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sm[8];
    const ulong pos = ulong(pos0) + t;
    nc_q4_write(k+ulong(t)*256,kc+pos*NC_KV_ROW+(tid>>5)*NC_KV_BLOCK,tid,tid&31u);
    nc_q4_write(v+ulong(t)*256,vc+pos*NC_KV_ROW+(tid>>5)*NC_KV_BLOCK,tid,tid&31u);
    float x = (tid < 128u) ? ikraw[ulong(t) * 128 + tid] : 0.0f;
    const float mu = nc_tg_sum(x, sm, tid, 256) * (1.0f / 128.0f);
    const float d = (tid < 128u) ? (x - mu) : 0.0f;
    const float var = nc_tg_sum(d * d, sm, tid, 256) * (1.0f / 128.0f);
    const float r = 1.0f / sqrt(var + 1e-6f);
    if (tid < 128u) ikc[pos * 128 + tid] = half(d * r * ikw[tid] + ikb[tid]);
}

kernel void nc_q4_dsa_attn(device const float* q [[buffer(0)]], device const uchar* kc [[buffer(1)]],
                        device const uchar* vc [[buffer(2)]], device const int* sel [[buffer(3)]],
                        device float* out [[buffer(4)]], constant uint& pos0 [[buffer(5)]],
                        uint t [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
    const uint n = pos0 + t + 1u;
    const bool use_sel = n > 2048u;
    const uint cnt = use_sel ? 2048u : n;
    const uint h = sg;  // head
    float qv[8];
    for (int j = 0; j < 8; ++j) qv[j] = q[ulong(t) * 4096 + h * 256 + lane * 8 + j];
    float m = -INFINITY, l = 0.0f;
    float acc[8];
    for (int j = 0; j < 8; ++j) acc[j] = 0.0f;
    const float scale = 0.0625f;
    // four keys per iteration: the four K/V loads and the four 32-lane reductions are independent (they overlap), and the running
    // softmax maximum / rescale is updated once per group (one exp for the rescale, four for the weights) instead of once per key
    for (uint i = 0; i < cnt; i += 4u) {
        float dd[4];
        float4 v0[4], v1[4];
        for (uint g = 0; g < 4u; ++g) {
            const uint ii = min(i + g, cnt - 1u);
            const uint kj = use_sel ? uint(sel[ulong(t) * 2048 + ii]) : ii;
            device const uchar* kp = kc+ulong(kj)*NC_KV_ROW;
            const float4 k0 = nc_q4_get4(kp,lane*8u), k1 = nc_q4_get4(kp,lane*8u+4u);
            dd[g] = qv[0] * k0.x + qv[1] * k0.y + qv[2] * k0.z + qv[3] * k0.w + qv[4] * k1.x + qv[5] * k1.y + qv[6] * k1.z + qv[7] * k1.w;
            device const uchar* vp = vc+ulong(kj)*NC_KV_ROW;
            v0[g] = nc_q4_get4(vp,lane*8u);
            v1[g] = nc_q4_get4(vp,lane*8u+4u);
        }
        float mn = m;
        for (uint g = 0; g < 4u; ++g) {
            dd[g] = simd_sum(dd[g]) * scale;
            if (i + g >= cnt) dd[g] = -INFINITY;
            mn = max(mn, dd[g]);
        }
        const float corr = exp(m - mn);
        float pw[4];
        float psum = 0.0f;
        for (uint g = 0; g < 4u; ++g) {
            pw[g] = exp(dd[g] - mn);
            psum += pw[g];
        }
        l = l * corr + psum;
        float4 a0 = float4(acc[0], acc[1], acc[2], acc[3]) * corr, a1 = float4(acc[4], acc[5], acc[6], acc[7]) * corr;
        for (uint g = 0; g < 4u; ++g) {
            a0 += pw[g] * v0[g];
            a1 += pw[g] * v1[g];
        }
        acc[0] = a0.x; acc[1] = a0.y; acc[2] = a0.z; acc[3] = a0.w;
        acc[4] = a1.x; acc[5] = a1.y; acc[6] = a1.z; acc[7] = a1.w;
        m = mn;
    }
    const float inv = 1.0f / l;
    for (int j = 0; j < 8; ++j) out[ulong(t) * 4096 + h * 256 + lane * 8 + j] = acc[j] * inv;
}

kernel void nc_q4_dsa_attn_part(device const float* q [[buffer(0)]], device const uchar* kc [[buffer(1)]],
                             device const uchar* vc [[buffer(2)]], device const int* sel [[buffer(3)]],
                             device float* part_acc [[buffer(4)]], device float* part_ml [[buffer(5)]],
                             constant uint& pos0 [[buffer(6)]], constant uint& nsplit [[buffer(7)]],
                             uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                             uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint BK = 16u;
    const uint t = tg.x, sp = tg.y, h = sg;
    const uint n = pos0 + t + 1u;
    const bool use_sel = n > 2048u;
    const uint cnt = use_sel ? 2048u : n;
    const uint lo = (sp * cnt) / nsplit, hi = ((sp + 1u) * cnt) / nsplit;
    const float4 qa = *(device const float4*)(q + ulong(t) * 4096 + h * 256 + lane * 4) * 0.0625f;
    const float4 qb = *(device const float4*)(q + ulong(t) * 4096 + h * 256 + 128 + lane * 4) * 0.0625f;
    float m = -INFINITY, l = 0.0f;
    float4 acc_a = float4(0.0f), acc_b = float4(0.0f);
    threadgroup float sm_k[BK][256];
    threadgroup float sm_v[BK][256];
    const uint ld_r = tid >> 5;
    const uint ld_c = (tid & 31u) * 4u;
    for (uint base = lo; base < hi; base += BK) {
        const uint count = min(BK, hi - base);
        if (ld_r < count) {
            const uint kj = use_sel ? uint(sel[ulong(t) * 2048 + base + ld_r]) : (base + ld_r);
            *(threadgroup float4*)(&sm_k[ld_r][ld_c]) = nc_q4_get4(kc+ulong(kj)*NC_KV_ROW,ld_c);
            *(threadgroup float4*)(&sm_k[ld_r][128u + ld_c]) = nc_q4_get4(kc+ulong(kj)*NC_KV_ROW,128u + ld_c);
            *(threadgroup float4*)(&sm_v[ld_r][ld_c]) = nc_q4_get4(vc+ulong(kj)*NC_KV_ROW,ld_c);
            *(threadgroup float4*)(&sm_v[ld_r][128u + ld_c]) = nc_q4_get4(vc+ulong(kj)*NC_KV_ROW,128u + ld_c);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint r = 0u; r < count; ++r) {
            const float4 ka = float4(*(threadgroup const float4*)(&sm_k[r][lane * 4u]));
            const float4 kb = float4(*(threadgroup const float4*)(&sm_k[r][128u + lane * 4u]));
            const float d = simd_sum(dot(qa, ka) + dot(qb, kb));
            const float mn = max(m, d);
            const float corr = (m == -INFINITY) ? 0.0f : exp(m - mn);
            const float p = exp(d - mn);
            l = l * corr + p;
            const float4 va = float4(*(threadgroup const float4*)(&sm_v[r][lane * 4u]));
            const float4 vb = float4(*(threadgroup const float4*)(&sm_v[r][128u + lane * 4u]));
            acc_a = acc_a * corr + p * va;
            acc_b = acc_b * corr + p * vb;
            m = mn;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const ulong base = (ulong(t) * nsplit + sp) * 16 + h;
    *(device float4*)(part_acc + base * 256 + lane * 4) = acc_a;
    *(device float4*)(part_acc + base * 256 + 128 + lane * 4) = acc_b;
    if (lane == 0u) {
        part_ml[base * 2] = m;
        part_ml[base * 2 + 1] = l;
    }
}
)MSL";
