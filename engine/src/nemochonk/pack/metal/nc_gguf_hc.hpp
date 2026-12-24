// Host-only GGUF HC-mix adaptation for NemoChonk Metal.
// The upstream Metal graph consumes only the three diagonal retention logits.
#pragma once
#include "../../nc_gguf.hpp"
#include <charconv>
#include <string_view>

namespace strata::nemochonk {

inline bool nc_metal_hc_f16_shape(const std::string& name,
                                  const std::vector<uint64_t>& dims,
                                  int n_blocks) {
    if (dims.size() < 2 || dims.size() > 4 || dims[0] != 3 || dims[1] != 3)
        return false;
    for (size_t i = 2; i < dims.size(); ++i)
        if (dims[i] != 1) return false;
    // Exact block names, never permit arbitrary F16 matrices through Metal.
    const std::string_view key(name);
    if (!key.starts_with("blk.")) return false;
    const auto dot = key.find('.', 4);
    if (dot == std::string_view::npos || dot == 4) return false;
    const auto digits = key.substr(4, dot-4);
    if (digits.size() > 1 && digits[0] == '0') return false;
    int b = -1;
    const auto parsed = std::from_chars(digits.data(), digits.data()+digits.size(), b);
    if (parsed.ec != std::errc{} || parsed.ptr != digits.data()+digits.size() ||
        b < 0 || b >= n_blocks) return false;
    const auto suffix = key.substr(dot+1);
    return suffix == "hc_attn_mix.weight" || suffix == "hc_ffn_mix.weight";
}

inline bool nc_metal_hc_f16_diag(const uint8_t* p, uint64_t bytes, float (&out)[3]) {
    if (!p || bytes != 18) return false;
    // GGUF is little endian. Widen each existing diagonal directly to F32;
    // never allocate or expand a full tensor/model.
    for (size_t i = 0; i < 3; ++i) {
        const size_t offset = 2 * (i * 4);
        const uint16_t bits = uint16_t(p[offset]) | uint16_t(p[offset + 1]) << 8;
        out[i] = nc_dq::fp16_to_f32(bits);
    }
    return true;
}

}  // namespace strata::nemochonk
