// Native execution-slot primitives. No GPU, process, or request scheduler.
#pragma once
#include <cstdint>
#include <limits>
#include <mutex>
#include <optional>
#include <vector>

namespace ncslot {
constexpr uint64_t GIB = uint64_t{1} << 30;
inline bool add(uint64_t a, uint64_t b, uint64_t& out) {
    if (a > std::numeric_limits<uint64_t>::max() - b) return false;
    out = a + b; return true;
}
inline bool page_bytes(uint64_t n, uint64_t page, uint64_t& out) {
    if (!page || (page & (page - 1))) return false;
    if (!add(n, page - 1, out)) return false;
    out &= ~(page - 1); return true;
}
struct Admission {
    uint64_t current_device_bytes, additional_slot_bytes, existing_lazy_bytes;
    uint64_t operator_cap_bytes, recommended_bytes, reserve_bytes;
    unsigned total_slots;
};
inline std::optional<uint64_t> admitted_total(const Admission& a) {
    if (a.total_slots < 1 || a.total_slots > 4 || !a.current_device_bytes ||
        !a.operator_cap_bytes || !a.recommended_bytes || !a.additional_slot_bytes)
        return std::nullopt;
    uint64_t n = a.current_device_bytes;
    if (!add(n, a.existing_lazy_bytes, n) || !add(n, a.reserve_bytes, n)) return std::nullopt;
    for (unsigned i = 1; i < a.total_slots; ++i)
        if (!add(n, a.additional_slot_bytes, n)) return std::nullopt;
    if (n > a.operator_cap_bytes || n > a.recommended_bytes) return std::nullopt;
    return n;
}
struct DrafterState {
    bool valid = false;
    uint32_t Lm = 0, Tc = 0, next = 0;
};
struct RequestState {
    std::vector<int> cached;
    DrafterState drafter;
    void invalidate() { cached.clear(); drafter = {}; }
};
// An independent slot can only be leased once. Unknown GPU completion remains sticky;
// an old generation cannot release or re-open a new request.
class Lifecycle {
    mutable std::mutex mutex_;
    uint64_t generation_ = 0;
    bool leased_ = false, uncertain_ = false;
public:
    std::optional<uint64_t> acquire() {
        std::lock_guard<std::mutex> lock(mutex_);
        if (leased_ || uncertain_ || generation_ == std::numeric_limits<uint64_t>::max()) return std::nullopt;
        leased_ = true; return ++generation_;
    }
    bool finish(uint64_t generation, bool gpu_fenced) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!leased_ || generation != generation_) return false;
        if (!gpu_fenced) { uncertain_ = true; return false; }
        if (uncertain_) return false; // explicit supervised recovery later; never reuse unknown work.
        leased_ = false; return true;
    }
    bool active(uint64_t generation) const {
        std::lock_guard<std::mutex> lock(mutex_); return leased_ && !uncertain_ && generation==generation_;
    }
    bool available() const {
        std::lock_guard<std::mutex> lock(mutex_); return !leased_ && !uncertain_;
    }
};
} // namespace ncslot
