#ifndef STRATA_CORE_NONFINITE_ROWS_HPP
#define STRATA_CORE_NONFINITE_ROWS_HPP

#include <cstdint>

// #879 on batched windows: which rows of one verify round held a non-finite logit.
//
// THE CONTRACT (R2 WATCH-1; the test is metal/tests/nf_row_contract_test.cpp):
//   * bit r of mask() marks SCHEDULER row r of the round being folded.  A scheduler row
//     is the row's index in the round's flattened token/out layout (request a's rows are
//     first[a] .. first[a] + nrow[a] - 1), which is what the serve loop checks with
//     Verifier::nonfinite_in(r) after a batch round.
//   * A solo window and an eager batch window are ONE round with scheduler rows equal to
//     window rows, so their scans fold with row_base = 0.
//   * A serial slot prefix (Verifier::run_serial_slot_prefix) folds its own window's scan
//     with row_base = the scheduler row of the prefix's fold-local row 0 (its first[] in
//     the serve loop).  Without that shift every prefix re-used fold-local numbering and
//     two prefixes' row t collided in the same mask bit.
//   * A fold never unsets bits another fold set, and the LOWEST flagged scheduler row
//     wins row()/pos() (the CUDA device mask reads it in that order).  pos() comes from
//     the fold that flagged the winner: pos_b[t] or pos0 + t is the position of that
//     fold's local row t.
//   * A verifier resets at the start of a round (reset(), or note_nonfinite's reset) and
//     folds every window of the round into it.
namespace strata::core {

struct NonfiniteRows {
    uint32_t mask = 0;
    int row = -1;
    int64_t pos = -1;

    void reset() { mask = 0; row = -1; pos = -1; }
    bool flagged() const { return mask != 0; }
    bool in(int r) const { return r >= 0 && r < 32 && ((mask >> r) & 1u) != 0; }

    // Fold a scan of `count` fold-local rows (bit t = fold-local row t) whose fold-local
    // row 0 is scheduler row row_base.  Fold rows stay inside the 32-bit mask: every
    // round holds at most kVerifyMaxT (8..16) rows, and callers pass row_base within the
    // round, so scan << row_base cannot overflow.
    void fold(uint32_t scan, int row_base, int count, const int64_t* pos_b, int64_t pos0) {
        if (scan == 0 || count <= 0 || row_base < 0) return;
        if (count < 32) scan &= (1u << count) - 1;   // a scan carries exactly its fold's rows; ignore the rest
        if (scan == 0) return;
        mask |= scan << row_base;
        int first = -1;
        for (int t = 0; t < count && first < 0; ++t)
            if (((scan >> t) & 1u) != 0) first = row_base + t;
        if (first >= 0 && (row < 0 || first < row)) {
            row = first;
            pos = pos_b != nullptr ? pos_b[first - row_base] : pos0 + (first - row_base);
        }
    }
};

}   // namespace strata::core

#endif
