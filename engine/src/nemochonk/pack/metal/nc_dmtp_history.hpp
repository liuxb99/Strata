#ifndef NC_DMTP_HISTORY_HPP
#define NC_DMTP_HISTORY_HPP

#include <cstdint>
#include <cstring>

namespace nchist {
// Exact existing Metal nc_gdp_step/nc_restore_state ABI, unchanged.
// History stores post-row recurrent and convolution states, not pre-row states.
constexpr uint32_t layers = 32;
constexpr uint64_t recurrent_layer_bytes = 196608ull * 4;
constexpr uint64_t convolution_layer_bytes = 16896ull * 3 * 4;
constexpr uint64_t recurrent_row_bytes = layers * recurrent_layer_bytes;
constexpr uint64_t convolution_row_bytes = layers * convolution_layer_bytes;
constexpr uint32_t default_rows = 8, compact_rows = 2;
constexpr uint32_t no_restore = 0xFFFFFFFFu;

inline bool parse_rows(const char* setting, uint32_t& rows) {
    if (!setting || std::strcmp(setting, "8") == 0) { rows = default_rows; return true; }
    if (std::strcmp(setting, "2") == 0) { rows = compact_rows; return true; }
    return false;
}
constexpr uint64_t recurrent_bytes(uint32_t rows) { return rows * recurrent_row_bytes; }
constexpr uint64_t convolution_bytes(uint32_t rows) { return rows * convolution_row_bytes; }
constexpr uint64_t total_bytes(uint32_t rows) { return recurrent_bytes(rows) + convolution_bytes(rows); }
constexpr bool compact(uint32_t rows) { return rows == compact_rows; }
constexpr bool verify_legal(uint32_t k, uint32_t pos, uint32_t maxctx) {
    return k == 1 && pos <= maxctx && 2 <= maxctx - pos;
}
constexpr bool round_legal(uint32_t tc, uint32_t lm, uint32_t pos, uint32_t k, uint32_t maxctx) {
    return tc >= 1 && tc <= 2 && lm <= pos && tc == pos - lm && verify_legal(k,pos,maxctx);
}
// With k=1 a rejected draft or early stop after one emitted token restores row0;
// emitting two tokens commits the final verified row and requires no restore.
// Index1 would be in range, but is unreachable from supported host transitions.
constexpr bool restore_legal(uint32_t m) { return m == no_restore || m == 0; }
constexpr bool history_write_legal(uint32_t rows, int layer) {
    return rows == compact_rows && layer >= 0 && layer < int(layers);
}
constexpr bool state_geometry(uint32_t gdp_layers, uint64_t r, uint64_t c) {
    return gdp_layers == layers && r == recurrent_row_bytes && c == convolution_row_bytes;
}
constexpr bool history_geometry(uint32_t rows, uint64_t r,uint64_t c) {
    return r == recurrent_bytes(rows) && c == convolution_bytes(rows);
}
}
#endif
