// Native CPU regression: no Metal device, weights, or service required.
// clang++ -std=c++20 -O2 test_nc_gguf_hc.cpp -o test_nc_gguf_hc && ./test_nc_gguf_hc
#include "nc_gguf_hc.hpp"
#include <cassert>
#include <cstdio>
#include <set>

using namespace strata::nemochonk;
int main() {
    unsigned n = 0;
    const std::set<int> dense = {2,6,11,16,21,26,31,35};
    for (int b=0; b<40; ++b) {
        const auto prefix = "blk." + std::to_string(b) + ".";
        assert(nc_metal_hc_f16_shape(prefix+"hc_attn_mix.weight", {3,3,1,1}, 40));
        ++n;
        if (!dense.count(b)) {
            assert(nc_metal_hc_f16_shape(prefix+"hc_ffn_mix.weight", {3,3,1,1}, 40));
            ++n;
        }
    }
    assert(n==72);
    assert(nc_metal_hc_f16_shape("blk.0.hc_attn_mix.weight", {3,3},40));
    assert(!nc_metal_hc_f16_shape("blk.40.hc_attn_mix.weight", {3,3},40));
    assert(!nc_metal_hc_f16_shape("blk.00.hc_attn_mix.weight", {3,3},40));
    assert(!nc_metal_hc_f16_shape("blk.0.hc_attn_mix.weight.extra", {3,3},40));
    assert(!nc_metal_hc_f16_shape("blk.0.hc_attn_mix.weight", {9},40));
    assert(!nc_metal_hc_f16_shape("blk.0.hc_attn_mix.weight", {3,3,2},40));
    assert(!nc_metal_hc_f16_shape("blk.0.hc_attn_mix.weight", {3,3,1,1,1},40));
    assert(!nc_metal_hc_f16_shape("token_embd.weight", {3,3,1,1},40));
    uint8_t data[18] = {};
    float out[3] = {};
    assert(!nc_metal_hc_f16_diag(data,17,out));
    assert(!nc_metal_hc_f16_diag(data,19,out));
    assert(!nc_metal_hc_f16_diag(nullptr,18,out));
    unsigned exact=0,nan=0;
    for (unsigned bits=0; bits<=0xffff; ++bits) {
        // Put exhaustive values on the three actual diagonal slots; off-diagonal nonzero guards.
        std::memset(data,0x55,sizeof(data));
        for (size_t i=0; i<3; ++i) {
            const uint16_t h=uint16_t(bits+i*0x1234);
            data[8*i]=uint8_t(h);
            data[8*i+1]=uint8_t(h>>8);
        }
        assert(nc_metal_hc_f16_diag(data,18,out));
        for (size_t i=0; i<3; ++i) {
            const uint16_t h=uint16_t(bits+i*0x1234);
            _Float16 native;
            std::memcpy(&native,&h,sizeof(native));
            const float oracle=float(native);
            if (std::isnan(oracle)) {
                assert(std::isnan(out[i])); ++nan;
            } else {
                // Exact including signed zero, subnormal, infinities.
                assert(std::memcmp(&oracle,&out[i],sizeof(float))==0); ++exact;
            }
        }
    }
    std::printf("PASS 72 ODA-header named HC entries; 7 name/shape refusals; 3 span/null refusals; %u exact native binary16-to-f32 conversions, %u NaN class matches\n",exact,nan);
}
