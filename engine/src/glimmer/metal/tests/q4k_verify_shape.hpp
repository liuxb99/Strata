#pragma once
#include <cstddef>
#include <cstdint>
#include <limits>
namespace glimmer_q4k_verify {
inline bool span_ok(std::size_t count, std::size_t stride, std::size_t width,
                    std::size_t unit, std::size_t bytes) {
    return count > 0 && stride >= width && width > 0 &&
        width <= bytes / unit && count - 1 <= (bytes / unit - width) / stride;
}
inline bool eligible(int qt, int tokens, int k, int n, int rb, int xs, int ys,
                     std::size_t weight_bytes, std::size_t input_bytes,
                     std::size_t output_bytes) {
    return qt == 12 && tokens >= 5 && tokens <= 16 && k > 0 && n > 0 &&
        k % 256 == 0 && rb == (k / 256) * 144 && xs >= k && xs % 4 == 0 && ys >= n &&
        span_ok(n, rb, rb, 1, weight_bytes) &&
        span_ok(tokens, xs, k, sizeof(float), input_bytes) &&
        span_ok(tokens, ys, n, sizeof(float), output_bytes);
}
}
