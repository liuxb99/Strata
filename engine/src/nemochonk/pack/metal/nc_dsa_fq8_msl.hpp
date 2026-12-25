// Research-only opt-in supplemental Metal library (`--kv fq8_0`, R0 long-generation study).
// Emulated Q8_0 DSA KV: K and V are rounded through the GGML Q8_0 grid (block 32, FP16 scale
// d = amax/127, q = roundf(x/d) as GGML quantize_row_q8_0_ref) and stored back as FP16, so the
// official FP16 attention kernels read exactly the values a Q8_0 cache would dequantize to.
// Storage and memory stay FP16 (512 B/row): this isolates Q8 *numerics* from Q8 *storage*.
// The indexer key path is byte-identical to nc_dsa_kv_write (FP16, LayerNorm).  Official metallib,
// nc_dsa_q4_msl and every default path are unchanged.  UNBUILT in the cloud: build and fixture on Mac.
#pragma once
static constexpr const char* nc_dsa_fq8_msl = R"MSL(
#include <metal_stdlib>
using namespace metal;
// Same FP16 input boundary as nc_dsa_kv_write / nc_q4_write: round the F32 projection to half first.
inline half nc_fq8_value(float xin, uint lane) {
    float x = float(half(xin));
    float a = simd_max(abs(x));             // one 32-lane SIMD group == one Q8_0 block of 32 values
    float d = a / 127.0f;                   // GGML quantize_row_q8_0_ref: id from the F32 d ...
    float id = d != 0.0f ? 1.0f / d : 0.0f;
    float q = clamp(round(x * id), -127.0f, 127.0f);   // roundf: half away from zero
    return half(q * float(half(d)));        // ... dequantized with the stored FP16 d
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
kernel void nc_fq8_dsa_kv_write(device const float* k [[buffer(0)]], device const float* v [[buffer(1)]],
                                device const float* ikraw [[buffer(2)]], device const float* ikw [[buffer(3)]],
                                device const float* ikb [[buffer(4)]], device half* kc [[buffer(5)]],
                                device half* vc [[buffer(6)]], device half* ikc [[buffer(7)]],
                                constant uint& pos0 [[buffer(8)]], uint t [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sm[8];
    const ulong pos = ulong(pos0) + t;
    const uint lane = tid & 31u;
    kc[pos * 256 + tid] = nc_fq8_value(k[ulong(t) * 256 + tid], lane);
    vc[pos * 256 + tid] = nc_fq8_value(v[ulong(t) * 256 + tid], lane);
    float x = (tid < 128u) ? ikraw[ulong(t) * 128 + tid] : 0.0f;
    const float mu = nc_tg_sum(x, sm, tid, 256) * (1.0f / 128.0f);
    const float d = (tid < 128u) ? (x - mu) : 0.0f;
    const float var = nc_tg_sum(d * d, sm, tid, 256) * (1.0f / 128.0f);
    const float r = 1.0f / sqrt(var + 1e-6f);
    if (tid < 128u) ikc[pos * 128 + tid] = half(d * r * ikw[tid] + ikb[tid]);
}
)MSL";
