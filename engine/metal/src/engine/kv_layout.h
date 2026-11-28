#pragma once
#include <cstddef>
namespace strata::metal {
struct KvLayout {
    size_t heads, dim;
    bool q4;
    constexpr size_t row_bytes() const { return q4 ? ((dim+31)/32)*18 : dim; }
    constexpr size_t scale_row_bytes() const { return q4 ? 0 : ((dim+63)/64)*2; }
    constexpr size_t payload(size_t cells) const { return cells*heads*row_bytes(); }
    constexpr size_t scales(size_t cells) const { return cells*heads*scale_row_bytes(); }
    constexpr size_t scale_buffer(size_t cells) const { return q4 ? 256 : scales(cells); }
    static constexpr size_t align256(size_t n) { return (n+255)/256*256; }
    constexpr size_t payload_stride(size_t cells) const { return align256(payload(cells)); }
    constexpr size_t scale_stride(size_t cells) const { return align256(scale_buffer(cells)); }
};
static_assert(KvLayout{2,256,true}.payload(1)*2==576);
static_assert((KvLayout{2,256,false}.payload(1)+KvLayout{2,256,false}.scales(1))*2==1056);
}
