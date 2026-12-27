#pragma once
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>

namespace strata::glimmer::metal {
// A contained, page-aligned backing span, with byte-accurate matrix offset.
// Deliberately reject partial EOF pages rather than registering beyond the
// actual file. No allocation, pointer arithmetic, or mutable mapping here.
struct MappedTensorSpan {
    size_t begin = 0, length = 0, offset = 0;
};
inline bool mapped_tensor_span(uint64_t file_bytes, uint64_t tensor_begin,
                               uint64_t payload, size_t page, size_t limit,
                               MappedTensorSpan& out) noexcept {
    out = {};
    if (!page || (page & (page - 1)) || page < 32 || !payload ||
        tensor_begin % 32 || tensor_begin > file_bytes ||
        payload > file_bytes - tensor_begin ||
        file_bytes > std::numeric_limits<size_t>::max()) return false;
    const uint64_t begin = tensor_begin - tensor_begin % page;
    const uint64_t end = tensor_begin + payload;
    const uint64_t pad = (page - end % page) % page;
    if (pad > file_bytes - end) return false;
    const uint64_t length = end + pad - begin;
    if (!length || length > limit) return false;
    out = {static_cast<size_t>(begin), static_cast<size_t>(length),
           static_cast<size_t>(tensor_begin - begin)};
    return true;
}
inline bool mapped_ranges_overlap(uintptr_t a, size_t an, uintptr_t b, size_t bn) noexcept {
    if (!an || !bn) return false;
    return a <= b ? b - a < an : a - b < bn;
}
// Allocation-free counter validation before any native resource registration.
inline bool checked_size_add(size_t a, size_t b, size_t& out) noexcept {
    if (b > std::numeric_limits<size_t>::max() - a) return false;
    out = a + b; return true;
}
// Both records must exist before the caller takes a bridge-retain. The
// temporary strong ObjC owner remains local while this transaction executes.
template<class Set, class Map, class Key, class Value>
bool insert_mapped_registration(Set& live, Map& ranges, Key key, Value&& value) {
    auto ins = live.insert(key);
    if (!ins.second) return false;
    try {
        if (!ranges.emplace(key, std::forward<Value>(value)).second) {
            live.erase(ins.first); return false;
        }
    } catch (...) { live.erase(ins.first); throw; }
    return true;
}
} // namespace strata::glimmer::metal
