#ifndef FBR_WINDOW_H
#define FBR_WINDOW_H
#include <stdint.h>
/* Budget is charged for the full page-rounded requested range, not merely
 * observed residency loss. The kernel can independently reclaim other pages. */
static inline uint64_t fbr_window_bytes(uint64_t remaining_file, uint64_t remaining_budget, uint64_t page) {
    if (!page || remaining_budget < page) return 0;
    uint64_t span = remaining_budget - remaining_budget % page;
    uint64_t chunk = ((uint64_t)1 << 30);
    chunk -= chunk % page;
    if (span > chunk) span = chunk;
    return span < remaining_file ? span : remaining_file;
}
static inline uint64_t fbr_window_charge(uint64_t span, uint64_t page) {
    return span / page * page + (span % page ? page : 0);
}
#endif
