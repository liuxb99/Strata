// Shared host Pixtral configuration / preprocessing / RoPE from the native GGUF encoder.
// No CUDA, Metal, image decoder or weight allocations in this header.
#pragma once
#include "nc_gguf.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace strata::nemochonk {
struct NcMmprojConfig {
    std::string projector_type = "pixtral";
    int projection_dim = 3072;
    int image_size = 1540;
    int patch_size = 14;
    int hidden_size = 2048;
    int ffn_size = 6144;
    int block_count = 30;
    int head_count = 16;
    int spatial_merge_size = 2;
    float norm_eps = 1e-5f;
    float rope_freq_base = 10000.0f;
    bool use_silu = true;
    float image_mean[3] = {0.48145467f, 0.45782751f, 0.40821072f};
    float image_std[3]  = {0.26862955f, 0.26130259f, 0.27577710f};
};

inline bool parse_mmproj_config(const NcGgufDir& gguf, NcMmprojConfig& cfg, std::string& err) {
    auto get_i = [&](const char* k, int def) -> int {
        const auto* v = gguf.get_meta(k);
        return v ? (int)v->as_i64(def) : def;
    };
    auto get_f = [&](const char* k, float def) -> float {
        const auto* v = gguf.get_meta(k);
        return v ? (float)v->as_f64(def) : def;
    };
    const auto* arch = gguf.get_meta("general.architecture");
    if (!arch || arch->str != "clip") {
        err = "mmproj GGUF missing general.architecture='clip'";
        return false;
    }
    if (const auto* pt = gguf.get_meta("clip.projector_type")) {
        if (!pt->str.empty()) cfg.projector_type = pt->str;
    }
    cfg.projection_dim     = get_i("clip.vision.projection_dim", 3072);
    cfg.image_size         = get_i("clip.vision.preproc_image_size", get_i("clip.vision.image_size", 1540));
    cfg.patch_size         = get_i("clip.vision.patch_size", 14);
    cfg.hidden_size        = get_i("clip.vision.embedding_length", 2048);
    cfg.ffn_size           = get_i("clip.vision.feed_forward_length", 6144);
    cfg.block_count        = get_i("clip.vision.block_count", 30);
    cfg.head_count         = get_i("clip.vision.attention.head_count", 16);
    cfg.spatial_merge_size = get_i("clip.vision.spatial_merge_size", 2);
    cfg.norm_eps           = get_f("clip.vision.attention.layer_norm_epsilon", 1e-5f);
    cfg.rope_freq_base     = get_f("clip.rope.freq_base", 10000.0f);
    cfg.use_silu           = get_i("clip.use_silu", 1) != 0;

    if (const auto* m = gguf.get_meta("clip.vision.image_mean")) {
        if (m->arr_f64.size() == 3) {
            for (int c = 0; c < 3; ++c) cfg.image_mean[c] = (float)m->arr_f64[(size_t)c];
        }
    }
    if (const auto* s = gguf.get_meta("clip.vision.image_std")) {
        if (s->arr_f64.size() == 3) {
            for (int c = 0; c < 3; ++c) cfg.image_std[c] = (float)s->arr_f64[(size_t)c];
        }
    }
    if (cfg.hidden_size <= 0 || cfg.head_count <= 0 || cfg.hidden_size % cfg.head_count != 0) {
        err = "invalid mmproj hidden_size/head_count";
        return false;
    }
    if (!gguf.has("v.patch_embd.weight") || !gguf.has("mm.patch_merger.weight")) {
        err = "mmproj GGUF missing Pixtral vision/merger tensors";
        return false;
    }
    return true;
}

inline void nc_mmproj_resize_dims(int src_w,int src_h,const NcMmprojConfig& cfg,int& dst_w,int& dst_h) {
    const int unit = cfg.patch_size * cfg.spatial_merge_size;
    // Image preparation as the Pixtral preprocessor config describes it (bicubic): cap the longest edge at image_size,
    // round to nearest, align UP to patch*merge, cubic convolution kernel with a=-0.75 and half-pixel centres, no clipping.
    const double ratio = std::max(1.0, (double)std::max(src_w, src_h) / (double)cfg.image_size);
    auto align_up = [&](int n) {
        int v = std::max(1, (int)std::nearbyint((double)n / ratio));
        return (v + unit - 1) / unit * unit;
    };
    dst_w = align_up(src_w); dst_h = align_up(src_h);
}

inline void nc_mmproj_preprocess_rgb(const uint8_t* rgb, int src_w, int src_h, const NcMmprojConfig& cfg,
                                    int& dst_w, int& dst_h, std::vector<float>& img) {
    nc_mmproj_resize_dims(src_w,src_h,cfg,dst_w,dst_h);
    struct Tap { int p[4]; float w[4]; };
    auto taps = [](int n, int m) {
        std::vector<Tap> t((size_t)m);
        constexpr float A = -0.75f;
        for (int i = 0; i < m; ++i) {
            const double z = (i + 0.5) * ((double)n / m) - 0.5;
            const int b0 = (int)std::floor(z);
            const float x = (float)(z - b0), y = 1.0f - x;
            for (int j = 0; j < 4; ++j) t[(size_t)i].p[j] = std::clamp(b0 + j - 1, 0, n - 1);
            float* w = t[(size_t)i].w;
            w[0] = A * x * y * y;
            w[1] = ((A + 2) * x - (A + 3)) * x * x + 1;
            w[2] = ((A + 2) * y - (A + 3)) * y * y + 1;
            w[3] = 1 - w[0] - w[1] - w[2];
        }
        return t;
    };
    const auto TX = taps(src_w, dst_w), TY = taps(src_h, dst_h);

    img.resize((size_t)3 * dst_h * dst_w);
    for (int y = 0; y < dst_h; ++y) {
        const Tap& ty = TY[(size_t)y];
        for (int x = 0; x < dst_w; ++x) {
            const Tap& tx = TX[(size_t)x];
            for (int c = 0; c < 3; ++c) {
                float v = 0.0f;
                for (int j = 0; j < 4; ++j)
                    for (int i = 0; i < 4; ++i)
                        v += (float)rgb[((size_t)ty.p[j] * src_w + tx.p[i]) * 3 + c] * (tx.w[i] * ty.w[j]);
                img[(size_t)c * dst_h * dst_w + (size_t)y * dst_w + x] =
                    (v / 255.0f - cfg.image_mean[c]) / cfg.image_std[c];
            }
        }
    }

}

inline void nc_mmproj_rmsnorm_inplace(float* x, const float* w, int rows, int dim, float eps) {
    for (int r = 0; r < rows; ++r) {
        float* row = x + (size_t)r * dim;
        double ss = 0.0;
        for (int c = 0; c < dim; ++c) ss += (double)row[c] * row[c];
        float inv = 1.0f / std::sqrt((float)(ss / dim) + eps);
        for (int c = 0; c < dim; ++c) row[c] = row[c] * inv * w[c];
    }
}

inline void nc_mmproj_build_2d_rope(int nh, int nw, int hd, float base, float* out_cos, float* out_sin) {
    // Pixtral 2D RoPE as in the model card: row and column positions rotate alternate frequency slots (interleaved).
    // Normal (non-NeoX) adjacent pairs (2*i, 2*i+1) in each half:
    //   first half  [0, hd/2):    pos_h (py), inv_freq_even = base^(-4*i / hd)
    //   second half [hd/2, hd):   pos_w (px), inv_freq_odd  = base^(-(4*i + 2) / hd)
    const int half = hd / 2;
    const int qtr = half / 2;
    std::vector<float> inv_h((size_t)qtr), inv_w((size_t)qtr);
    for (int i = 0; i < qtr; ++i) {
        inv_h[(size_t)i] = 1.0f / std::pow(base, (4.0f * i) / (float)hd);
        inv_w[(size_t)i] = 1.0f / std::pow(base, (4.0f * i + 2.0f) / (float)hd);
    }
    for (int py = 0; py < nh; ++py) {
        for (int px = 0; px < nw; ++px) {
            float* c = out_cos + (size_t)(py * nw + px) * hd;
            float* s = out_sin + (size_t)(py * nw + px) * hd;
            for (int i = 0; i < qtr; ++i) {
                const float th = py * inv_h[(size_t)i];
                const float tw = px * inv_w[(size_t)i];
                const float ch = std::cos(th), sh = std::sin(th);
                const float cw = std::cos(tw), sw = std::sin(tw);
                c[2 * i]            = ch; c[2 * i + 1]        = ch;
                s[2 * i]            = sh; s[2 * i + 1]        = sh;
                c[half + 2 * i]     = cw; c[half + 2 * i + 1] = cw;
                s[half + 2 * i]     = sw; s[half + 2 * i + 1] = sw;
            }
        }
    }
}

inline void nc_mmproj_apply_2d_rope(float* t, int N, int n_heads, int hd, const float* rcos, const float* rsin) {
    const int half = hd / 2;
    for (int tok = 0; tok < N; ++tok) {
        const float* c = rcos + (size_t)tok * hd;
        const float* s = rsin + (size_t)tok * hd;
        for (int h = 0; h < n_heads; ++h) {
            float* v = t + ((size_t)tok * n_heads + h) * hd;
            for (int i = 0; i < half; ++i) {
                const float x0 = v[2 * i];
                const float x1 = v[2 * i + 1];
                v[2 * i]     = x0 * c[2 * i] - x1 * s[2 * i];
                v[2 * i + 1] = x0 * s[2 * i] + x1 * c[2 * i];
            }
        }
    }
}

} // namespace strata::nemochonk
