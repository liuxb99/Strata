// engine/src/nemochonk/nc_mmproj.hpp - Native Pixtral vision encoder (mmproj tensors in a GGUF file) for NemoChonk.
#pragma once

#include "nc_mmproj_common.hpp"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#if defined(NC_MMPROJ_STB_IMPL) && !defined(STB_IMAGE_IMPLEMENTATION)
#define STB_IMAGE_IMPLEMENTATION
#define STBI_NO_FAILURE_STRINGS
#endif
#include "third_party/stb/stb_image.h"

namespace strata::nemochonk {

#ifdef __CUDACC__
__global__ void k_mmproj_softmax_rows(float* __restrict__ scores, int N, float scale) {
    const int row = blockIdx.x;
    float* r = scores + (int64_t)row * N;
    float mx = -1e30f;
    for (int j = threadIdx.x; j < N; j += blockDim.x) {
        float v = r[j] * scale;
        r[j] = v;
        if (v > mx) mx = v;
    }
    __shared__ float s_red[32];
    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
    if (lane == 0) s_red[wid] = mx;
    __syncthreads();
    if (wid == 0) {
        float v = (threadIdx.x < (blockDim.x >> 5)) ? s_red[threadIdx.x] : -1e30f;
        for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
        s_red[0] = v;
    }
    __syncthreads();
    const float row_max = s_red[0];
    __syncthreads();  // all threads must read row_max before s_red is reused for the sum

    float sum_e = 0.0f;
    for (int j = threadIdx.x; j < N; j += blockDim.x) {
        float e = __expf(r[j] - row_max);
        r[j] = e;
        sum_e += e;
    }
    for (int off = 16; off > 0; off >>= 1) sum_e += __shfl_xor_sync(0xFFFFFFFFu, sum_e, off);
    if (lane == 0) s_red[wid] = sum_e;
    __syncthreads();
    if (wid == 0) {
        float v = (threadIdx.x < (blockDim.x >> 5)) ? s_red[threadIdx.x] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
        s_red[0] = v;
    }
    __syncthreads();
    const float inv_sum = 1.0f / fmaxf(s_red[0], 1e-12f);
    for (int j = threadIdx.x; j < N; j += blockDim.x) r[j] *= inv_sum;
}
#endif

class NcMmprojEncoder {
public:
    ~NcMmprojEncoder() { unload(); }

    bool is_loaded() const { return loaded_; }
    const NcMmprojConfig& config() const { return cfg_; }

    bool load(const std::string& path, int cuda_dev, std::string& err) {
        unload();
        cuda_dev_ = cuda_dev;
        if (!gguf_.open(path, err)) return false;
        if (!parse_mmproj_config(gguf_, cfg_, err)) { gguf_.close(); return false; }

        // Preload small F32 vectors (norms, patch_embd, img_break); stream quantized block weights on demand
        if (!gguf_.read_tensor_f32("v.patch_embd.weight", patch_embd_, err)) return false;
        if (!gguf_.read_tensor_f32("v.pre_ln.weight", pre_ln_, err)) return false;
        if (!gguf_.read_tensor_f32("mm.input_norm.weight", mm_input_norm_, err)) return false;
        if (!gguf_.read_tensor_f32("mm.patch_merger.weight", mm_patch_merger_, err)) return false;
        if (gguf_.has("v.token_embd.img_break")) {
            if (!gguf_.read_tensor_f32("v.token_embd.img_break", img_break_, err)) return false;
        }
        ln1_.resize((size_t)cfg_.block_count);
        ln2_.resize((size_t)cfg_.block_count);
        for (int i = 0; i < cfg_.block_count; ++i) {
            std::string p = "v.blk." + std::to_string(i);
            if (!gguf_.read_tensor_f32(p + ".ln1.weight", ln1_[(size_t)i], err)) return false;
            if (!gguf_.read_tensor_f32(p + ".ln2.weight", ln2_[(size_t)i], err)) return false;
        }
        loaded_ = true;
        return true;
    }

    void unload() {
        loaded_ = false;
        gguf_.close();
        patch_embd_.clear();
        pre_ln_.clear();
        mm_input_norm_.clear();
        mm_patch_merger_.clear();
        img_break_.clear();
        ln1_.clear();
        ln2_.clear();
    }

    bool encode_image_file(const std::string& path, std::vector<uint16_t>& out_bf16,
                           int& out_tokens, std::string& err) const {
        int w = 0, h = 0, ch = 0;
        uint8_t* rgb = stbi_load(path.c_str(), &w, &h, &ch, 3);
        if (!rgb) {
            err = "failed to decode image file: " + path;
            return false;
        }
        bool ok = encode_rgb(rgb, w, h, out_bf16, out_tokens, err);
        stbi_image_free(rgb);
        return ok;
    }

    bool encode_image_url(const std::string& url, std::vector<uint16_t>& out_bf16,
                          int& out_tokens, std::string& err) const {
        if (url.rfind("data:image/", 0) == 0) {
            size_t comma = url.find(',');
            if (comma == std::string::npos) { err = "invalid data URI image"; return false; }
            std::vector<uint8_t> raw = decode_base64(url.data() + comma + 1, url.size() - comma - 1);
            int w = 0, h = 0, ch = 0;
            uint8_t* rgb = stbi_load_from_memory(raw.data(), (int)raw.size(), &w, &h, &ch, 3);
            if (!rgb) { err = "failed to decode base64 image"; return false; }
            bool ok = encode_rgb(rgb, w, h, out_bf16, out_tokens, err);
            stbi_image_free(rgb);
            return ok;
        }
        err = "image_url over HTTP must use a data:image/...;base64,... URI";
        return false;
    }

    bool encode_rgb(const uint8_t* rgb, int src_w, int src_h,
                    std::vector<uint16_t>& out_bf16, int& out_tokens, std::string& err) const {
        if (!loaded_) { err = "mmproj encoder not loaded"; return false; }
        if (!rgb || src_w <= 0 || src_h <= 0) { err = "invalid RGB image"; return false; }

        int dst_w = 0, dst_h = 0;
        std::vector<float> img;
        nc_mmproj_preprocess_rgb(rgb, src_w, src_h, cfg_, dst_w, dst_h, img);

        const int ps = cfg_.patch_size;
        const int nh = dst_h / ps;
        const int nw = dst_w / ps;
        const int N = nh * nw;
        const int H = cfg_.hidden_size;
        const int F = cfg_.ffn_size;
        const int n_heads = cfg_.head_count;
        const int hd = H / n_heads;

        // Patch embedding conv2d: [N, H]
        std::vector<float> x((size_t)N * H, 0.0f);
        const int patch_elems = 3 * ps * ps;
        for (int py = 0; py < nh; ++py) {
            for (int px = 0; px < nw; ++px) {
                float* dst = x.data() + (size_t)(py * nw + px) * H;
                for (int oc = 0; oc < H; ++oc) {
                    const float* w_oc = patch_embd_.data() + (size_t)oc * patch_elems;
                    double acc = 0.0;
                    for (int c = 0; c < 3; ++c) {
                        for (int ky = 0; ky < ps; ++ky) {
                            const float* im_row = img.data() + ((size_t)c * dst_h + py * ps + ky) * dst_w + px * ps;
                            const float* wk_row = w_oc + ((size_t)c * ps + ky) * ps;
                            for (int kx = 0; kx < ps; ++kx) acc += (double)im_row[kx] * wk_row[kx];
                        }
                    }
                    dst[oc] = (float)acc;
                }
            }
        }
        nc_mmproj_rmsnorm_inplace(x.data(), pre_ln_.data(), N, H, cfg_.norm_eps);

        // Precompute 2D RoPE cos/sin [N, hd]
        std::vector<float> rope_cos((size_t)N * hd), rope_sin((size_t)N * hd);
        nc_mmproj_build_2d_rope(nh, nw, hd, cfg_.rope_freq_base, rope_cos.data(), rope_sin.data());

        // Set CUDA device and cuBLAS handle for fast linear projections (BF16-TC on sm_80+, FP32 on sm_75; 0 permanent VRAM)
        cudaSetDevice(cuda_dev_);
        int cc_major = 8;
        cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, cuda_dev_);
        const bool use_bf16_tc = (cc_major >= 8);
        cublasHandle_t cublas = nullptr;
        if (cublasCreate(&cublas) != CUBLAS_STATUS_SUCCESS) {
            err = "mmproj cublasCreate failed";
            return false;
        }
        const size_t max_w_elems = (size_t)std::max(H, F) * std::max(H, std::max(F, cfg_.projection_dim));
        const size_t max_act_elems = (size_t)N * std::max(H, F);
        const size_t elem_sz = use_bf16_tc ? 2u : 4u;
        void* d_w = nullptr;
        void* d_a = nullptr;
        void* d_b = nullptr;
        float* d_qh = nullptr;
        float* d_kh = nullptr;
        float* d_vh = nullptr;
        float* d_oh = nullptr;
        float* d_scores = nullptr;
        if (cudaMalloc(&d_w, max_w_elems * elem_sz) != cudaSuccess ||
            cudaMalloc(&d_a, max_act_elems * elem_sz) != cudaSuccess ||
            cudaMalloc(&d_b, max_act_elems * elem_sz) != cudaSuccess ||
            cudaMalloc(&d_qh, (size_t)N * H * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&d_kh, (size_t)N * H * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&d_vh, (size_t)N * H * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&d_oh, (size_t)N * H * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&d_scores, (size_t)N * N * sizeof(float)) != cudaSuccess) {
            if (d_w) cudaFree(d_w);
            if (d_a) cudaFree(d_a);
            if (d_b) cudaFree(d_b);
            if (d_qh) cudaFree(d_qh);
            if (d_kh) cudaFree(d_kh);
            if (d_vh) cudaFree(d_vh);
            if (d_oh) cudaFree(d_oh);
            if (d_scores) cudaFree(d_scores);
            cublasDestroy(cublas);
            err = "mmproj temporary CUDA alloc failed";
            return false;
        }

        auto gpu_linear = [&](const std::string& tname, const std::vector<float>& in, int rows, int in_d, int out_d,
                              std::vector<float>& out) -> bool {
            std::vector<float> wf;
            if (!gguf_.read_tensor_f32(tname, wf, err)) return false;
            if ((int)wf.size() != out_d * in_d) {
                err = "mmproj linear dim mismatch for " + tname;
                return false;
            }
            float alpha = 1.0f, beta = 0.0f;
            if (use_bf16_tc) {
                std::vector<uint16_t> wb(wf.size()), ab((size_t)rows * in_d), bb((size_t)rows * out_d);
                for (size_t i = 0; i < wf.size(); ++i) wb[i] = nc_dq::f32_to_bf16_rn(wf[i]);
                for (size_t i = 0; i < ab.size(); ++i) ab[i] = nc_dq::f32_to_bf16_rn(in[i]);
                cudaMemcpy(d_w, wb.data(), wb.size() * 2, cudaMemcpyHostToDevice);
                cudaMemcpy(d_a, ab.data(), ab.size() * 2, cudaMemcpyHostToDevice);
                cublasStatus_t st = cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                                                 out_d, rows, in_d, &alpha,
                                                 d_w, CUDA_R_16BF, in_d,
                                                 d_a, CUDA_R_16BF, in_d, &beta,
                                                 d_b, CUDA_R_16BF, out_d,
                                                 CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                if (st != CUBLAS_STATUS_SUCCESS) { err = "mmproj cublasGemmEx failed"; return false; }
                cudaMemcpy(bb.data(), d_b, bb.size() * 2, cudaMemcpyDeviceToHost);
                out.resize(bb.size());
                for (size_t i = 0; i < bb.size(); ++i) {
                    uint32_t u = (uint32_t)bb[i] << 16;
                    std::memcpy(&out[i], &u, 4);
                }
            } else {
                cudaMemcpy(d_w, wf.data(), wf.size() * 4, cudaMemcpyHostToDevice);
                cudaMemcpy(d_a, in.data(), (size_t)rows * in_d * 4, cudaMemcpyHostToDevice);
                cublasStatus_t st = cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                                                 out_d, rows, in_d, &alpha,
                                                 d_w, CUDA_R_32F, in_d,
                                                 d_a, CUDA_R_32F, in_d, &beta,
                                                 d_b, CUDA_R_32F, out_d,
                                                 CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
                if (st != CUBLAS_STATUS_SUCCESS) { err = "mmproj cublasGemmEx(F32) failed"; return false; }
                out.resize((size_t)rows * out_d);
                cudaMemcpy(out.data(), d_b, out.size() * 4, cudaMemcpyDeviceToHost);
            }
            return true;
        };

        std::vector<float> hnorm((size_t)N * H), q, k, v, attn_out((size_t)N * H), proj, gate, up, ff_in((size_t)N * F), ff_out;
        bool ok = true;
        for (int bi = 0; bi < cfg_.block_count && ok; ++bi) {
            const std::string bp = "v.blk." + std::to_string(bi);
            std::memcpy(hnorm.data(), x.data(), (size_t)N * H * sizeof(float));
            nc_mmproj_rmsnorm_inplace(hnorm.data(), ln1_[(size_t)bi].data(), N, H, cfg_.norm_eps);

            ok = gpu_linear(bp + ".attn_q.weight", hnorm, N, H, H, q) &&
                 gpu_linear(bp + ".attn_k.weight", hnorm, N, H, H, k) &&
                 gpu_linear(bp + ".attn_v.weight", hnorm, N, H, H, v);
            if (!ok) break;

            nc_mmproj_apply_2d_rope(q.data(), N, n_heads, hd, rope_cos.data(), rope_sin.data());
            nc_mmproj_apply_2d_rope(k.data(), N, n_heads, hd, rope_cos.data(), rope_sin.data());

            // Bidirectional multi-head attention on GPU (per-head cublasGemmEx + CUDA softmax)
            const float inv_sqrt_d = 1.0f / std::sqrt((float)hd);
            std::vector<float> qh((size_t)N * H), kh((size_t)N * H), vh((size_t)N * H), oh((size_t)N * H);
            for (int h = 0; h < n_heads; ++h) {
                for (int i = 0; i < N; ++i) {
                    std::memcpy(&qh[((size_t)h * N + i) * hd], &q[((size_t)i * n_heads + h) * hd], (size_t)hd * sizeof(float));
                    std::memcpy(&kh[((size_t)h * N + i) * hd], &k[((size_t)i * n_heads + h) * hd], (size_t)hd * sizeof(float));
                    std::memcpy(&vh[((size_t)h * N + i) * hd], &v[((size_t)i * n_heads + h) * hd], (size_t)hd * sizeof(float));
                }
            }
            cudaMemcpy(d_qh, qh.data(), qh.size() * sizeof(float), cudaMemcpyHostToDevice);
            cudaMemcpy(d_kh, kh.data(), kh.size() * sizeof(float), cudaMemcpyHostToDevice);
            cudaMemcpy(d_vh, vh.data(), vh.size() * sizeof(float), cudaMemcpyHostToDevice);
            float alpha = 1.0f, beta = 0.0f;
            for (int h = 0; h < n_heads; ++h) {
                const size_t hoff = (size_t)h * N * hd;
                cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                             N, N, hd, &alpha,
                             d_kh + hoff, CUDA_R_32F, hd,
                             d_qh + hoff, CUDA_R_32F, hd, &beta,
                             d_scores, CUDA_R_32F, N,
                             CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
#ifdef __CUDACC__
                k_mmproj_softmax_rows<<<N, 256>>>(d_scores, N, inv_sqrt_d);
#else
                std::vector<float> h_sc((size_t)N * N);
                cudaMemcpy(h_sc.data(), d_scores, h_sc.size() * sizeof(float), cudaMemcpyDeviceToHost);
                for (int r = 0; r < N; ++r) {
                    float* rowp = h_sc.data() + (size_t)r * N;
                    float mx = -1e30f;
                    for (int j = 0; j < N; ++j) { rowp[j] *= inv_sqrt_d; if (rowp[j] > mx) mx = rowp[j]; }
                    float se = 0.0f;
                    for (int j = 0; j < N; ++j) { rowp[j] = std::exp(rowp[j] - mx); se += rowp[j]; }
                    const float isum = 1.0f / std::max(se, 1e-12f);
                    for (int j = 0; j < N; ++j) rowp[j] *= isum;
                }
                cudaMemcpy(d_scores, h_sc.data(), h_sc.size() * sizeof(float), cudaMemcpyHostToDevice);
#endif
                cublasGemmEx(cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                             hd, N, N, &alpha,
                             d_vh + hoff, CUDA_R_32F, hd,
                             d_scores, CUDA_R_32F, N, &beta,
                             d_oh + hoff, CUDA_R_32F, hd,
                             CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
            }
            cudaMemcpy(oh.data(), d_oh, oh.size() * sizeof(float), cudaMemcpyDeviceToHost);
            for (int h = 0; h < n_heads; ++h) {
                for (int i = 0; i < N; ++i) {
                    std::memcpy(&attn_out[((size_t)i * n_heads + h) * hd], &oh[((size_t)h * N + i) * hd], (size_t)hd * sizeof(float));
                }
            }

            if (!gpu_linear(bp + ".attn_out.weight", attn_out, N, H, H, proj)) { ok = false; break; }
            for (size_t i = 0; i < x.size(); ++i) x[i] += proj[i];

            std::memcpy(hnorm.data(), x.data(), (size_t)N * H * sizeof(float));
            nc_mmproj_rmsnorm_inplace(hnorm.data(), ln2_[(size_t)bi].data(), N, H, cfg_.norm_eps);

            ok = gpu_linear(bp + ".ffn_gate.weight", hnorm, N, H, F, gate) &&
                 gpu_linear(bp + ".ffn_up.weight", hnorm, N, H, F, up);
            if (!ok) break;
            for (size_t i = 0; i < ff_in.size(); ++i) {
                float g = gate[i];
                ff_in[i] = (g / (1.0f + std::exp(-g))) * up[i];
            }
            if (!gpu_linear(bp + ".ffn_down.weight", ff_in, N, F, H, ff_out)) { ok = false; break; }
            for (size_t i = 0; i < x.size(); ++i) x[i] += ff_out[i];
        }

        if (ok) {
            nc_mmproj_rmsnorm_inplace(x.data(), mm_input_norm_.data(), N, H, cfg_.norm_eps);
            const int sm = cfg_.spatial_merge_size;
            const int mh = nh / sm;
            const int mw = nw / sm;
            const int M = mh * mw;
            const int merge_in_dim = sm * sm * H;
            std::vector<float> merged((size_t)M * H, 0.0f);
            for (int my = 0; my < mh; ++my) {
                for (int mx = 0; mx < mw; ++mx) {
                    float* dst = merged.data() + (size_t)(my * mw + mx) * H;
                    std::vector<float> cat((size_t)merge_in_dim);
                    for (int c = 0; c < H; ++c) {
                        for (int dy = 0; dy < sm; ++dy) {
                            for (int dx = 0; dx < sm; ++dx) {
                                const float* src = x.data() + (size_t)((my * sm + dy) * nw + (mx * sm + dx)) * H;
                                cat[(size_t)(c * sm * sm + dy * sm + dx)] = src[c];
                            }
                        }
                    }
                    for (int o = 0; o < H; ++o) {
                        const float* wrow = mm_patch_merger_.data() + (size_t)o * merge_in_dim;
                        double acc = 0.0;
                        for (int k_i = 0; k_i < merge_in_dim; ++k_i) acc += (double)cat[(size_t)k_i] * wrow[k_i];
                        dst[o] = (float)acc;
                    }
                }
            }

            std::vector<float> p1, p2;
            ok = gpu_linear("mm.1.weight", merged, M, H, cfg_.projection_dim, p1);
            if (ok) {
                for (float& v_i : p1) {
                    v_i = 0.5f * v_i * (1.0f + std::erff(v_i * 0.7071067811865475f));
                }
                ok = gpu_linear("mm.2.weight", p1, M, cfg_.projection_dim, cfg_.projection_dim, p2);
            }
            if (ok) {
                const bool has_brk = !img_break_.empty() && (int)img_break_.size() == cfg_.projection_dim;
                out_tokens = has_brk ? (mh * mw + std::max(0, mh - 1)) : M;
                out_bf16.resize((size_t)out_tokens * cfg_.projection_dim);
                size_t wpos = 0;
                for (int my = 0; my < mh; ++my) {
                    for (int mx = 0; mx < mw; ++mx) {
                        const float* src = p2.data() + (size_t)(my * mw + mx) * cfg_.projection_dim;
                        for (int d = 0; d < cfg_.projection_dim; ++d) {
                            out_bf16[wpos++] = nc_dq::f32_to_bf16_rn(src[d]);
                        }
                    }
                    if (has_brk && my + 1 < mh) {
                        for (int d = 0; d < cfg_.projection_dim; ++d) {
                            out_bf16[wpos++] = nc_dq::f32_to_bf16_rn(img_break_[(size_t)d]);
                        }
                    }
                }
                double sum2 = 0.0; int nans = 0;
                for (float v_i : p2) {
                    if (!std::isfinite(v_i)) nans++;
                    else sum2 += (double)v_i * v_i;
                }
                std::fprintf(stderr, "[mmproj] %dx%d -> %dx%d patches -> %d vision tokens (rms=%.4f, nans=%d)\n",
                             dst_w, dst_h, nw, nh, out_tokens, std::sqrt(sum2 / std::max<size_t>(1, p2.size())), nans);
            }
        }

        cudaFree(d_w);
        cudaFree(d_a);
        cudaFree(d_b);
        cudaFree(d_qh);
        cudaFree(d_kh);
        cudaFree(d_vh);
        cudaFree(d_oh);
        cudaFree(d_scores);
        cublasDestroy(cublas);
        return ok;
    }

private:
    static std::vector<uint8_t> decode_base64(const char* s, size_t len) {
        static const std::array<int8_t, 256> T = [] {
            std::array<int8_t, 256> t{};
            t.fill(-1);
            const char* alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
            for (int i = 0; i < 64; ++i) t[(uint8_t)alphabet[i]] = (int8_t)i;
            return t;
        }();
        std::vector<uint8_t> out;
        out.reserve((len * 3) / 4);
        uint32_t val = 0;
        int valb = -8;
        for (size_t i = 0; i < len; ++i) {
            int8_t d = T[(uint8_t)s[i]];
            if (d == -1) continue;
            val = (val << 6) + (uint32_t)d;
            valb += 6;
            if (valb >= 0) {
                out.push_back((uint8_t)((val >> valb) & 0xFF));
                valb -= 8;
            }
        }
        return out;
    }

    bool loaded_ = false;
    int cuda_dev_ = 0;
    NcMmprojConfig cfg_;
    NcGgufDir gguf_;
    std::vector<float> patch_embd_, pre_ln_, mm_input_norm_, mm_patch_merger_, img_break_;
    std::vector<std::vector<float>> ln1_, ln2_;
};

} // namespace strata::nemochonk
