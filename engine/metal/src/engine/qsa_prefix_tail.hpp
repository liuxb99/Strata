#pragma once
#include <array>
#include <cstddef>
#include <algorithm>
namespace strata::metal {
// Raw indexer tail transaction. The caller owns one snapshot per layer/slot.
// Pooled entries beyond the accepted position must remain masked until rewritten.
template<std::size_t ID> struct QsaPrefixTail {
    std::array<float,4*ID> before{};
    void capture(const float* tail) { std::copy_n(tail,4*ID,before.data()); }
    bool restore(float* tail, const float* keys, std::size_t pos,
                 std::size_t offered, std::size_t keep) const {
        if (keep > offered || !tail || (keep && !keys)) return false;
        std::copy(before.begin(),before.end(),tail);
        for(std::size_t i=0;i<keep;++i)
            std::copy_n(keys+i*ID,ID,tail+((pos+i)%4)*ID);
        return true;
    }
};
}
