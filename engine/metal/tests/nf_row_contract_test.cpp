// DF2-R2 WATCH-1 test: the non-finite row-numbering contract (strata/core/nonfinite_rows.hpp).
//
// What must hold: bit t of the round mask means SCHEDULER row t — the row's index in the
// round's flattened token layout.  A solo window and an eager batch window are one round
// with window rows == scheduler rows (row_base 0).  The serial slot prefix path folds each
// slot's own scan shifted by that slot's flattened row (its first[a]); this test pins the
// shift, the "lowest row wins" reading the CUDA device mask uses, and the position lookup.
//
// Host-only: pure arithmetic on the flag structure, no GPU, so ctest runs it always.
#include "strata/core/nonfinite_rows.hpp"

#include <cstdio>
#include <cstdint>

using strata::core::NonfiniteRows;

static int g_fail = 0;
#define CHECK(cond) do { if (!(cond)) { printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); ++g_fail; } } while (0)

int main() {
    // --- the shapes the Verifier folds in (last_pos_b_ is local to the fold, so pos_b[t]
    //     is the position of the fold's own row t; pos0 is the position of fold row 0) ---
    const int64_t posA[4] = {100, 101, 102, 103};
    const int64_t posB[4] = {200, 201, 202, 203};

    // solo window (row_base 0, no pos_b): flagged row 3 is position pos0 + 3, as note_nonfinite reads it
    {
        NonfiniteRows nf;
        CHECK(!nf.flagged());
        nf.fold(0x8u, 0, 8, nullptr, 100);
        CHECK(nf.row == 3);
        CHECK(nf.pos == 103);
        CHECK(nf.in(3) && !nf.in(2) && !nf.in(4));
    }

    // eager batch (row_base 0, per-row positions): row 1 of its own slot row positions
    {
        NonfiniteRows nf;
        nf.fold(0x2u, 0, 4, posA, 999);
        CHECK(nf.row == 1);
        CHECK(nf.pos == 101);   // pos_b wins over the pos0 fallback
    }

    // serial round, two prefixes side by side: slot A owns scheduler rows 0..3, slot B rows 4..7.
    // Before the row_base fix both scans were fold-local, so A's row 2 and B's row 2 (its own
    // row 2 = scheduler row 6) landed on the same mask bit and the serve loop read the wrong row.
    {
        NonfiniteRows nf;
        nf.fold(0x4u, 0, 4, posA, 100);              // A: fold-local row 2 -> scheduler row 2
        CHECK(nf.mask == 0x4u && nf.row == 2 && nf.pos == 102);
        nf.fold(0x2u, 4, 4, posB, 200);              // B: fold-local row 1 -> scheduler row 5
        CHECK(nf.mask == 0x24u);                     // distinct bits, no collision
        CHECK(nf.in(2) && nf.in(5));                 // serve loop sees both rows
        CHECK(!nf.in(6));                            // B's fold-local row 2 (= scheduler 6) was clean
        CHECK(nf.row == 2);                          // the lowest scheduler row wins...
        CHECK(nf.pos == 102);                        // ...with the position the fold that flagged it knows
    }

    // the same round folded in reverse order: B first, then a lower A row — the winner and its
    // position re-take, because A's fold can see the earlier bits and 2 < 5.
    {
        NonfiniteRows nf;
        nf.fold(0x2u, 4, 4, posB, 200);
        CHECK(nf.row == 5 && nf.pos == 201);
        nf.fold(0x1u, 0, 4, posA, 100);              // A row 0 undercuts B's row 5
        CHECK(nf.mask == 0x21u && nf.row == 0 && nf.pos == 100);
    }

    // a fold never unsets another fold's bits, and bits the fold's rows do not cover are ignored
    {
        NonfiniteRows nf;
        nf.fold(0x8u, 4, 4, posB, 200);              // fold-local row 3 -> scheduler row 7
        CHECK(nf.mask == 0x80u && nf.row == 7 && nf.pos == 203);
        nf.fold(0x0u, 0, 4, posA, 100);              // a clean fold changes nothing
        CHECK(nf.mask == 0x80u && nf.row == 7);
        nf.fold(0xF0u, 0, 4, posA, 100);             // bits past fold-local rows 0..3 do not count
        CHECK(nf.mask == 0x80u);
        nf.fold(0x1u, 0, 4, posA, 100);              // an earlier scheduler row undercuts: row 0 wins
        CHECK(nf.mask == 0x81u && nf.row == 0 && nf.pos == 100);
    }

    // every row of one prefix flagged: row_base + count stays inside the 32-bit round mask
    {
        NonfiniteRows nf;
        nf.fold(0xFu, 4, 4, posB, 200);
        CHECK(nf.mask == 0xF0u && nf.row == 4 && nf.pos == 200);
        CHECK(!nf.in(3));
    }

    // a verifier starts a fresh round by resetting (note_nonfinite does the reset on Metal)
    {
        NonfiniteRows nf;
        nf.fold(0xFu, 0, 4, posA, 100);
        nf.reset();
        CHECK(!nf.flagged() && nf.row == -1 && nf.pos == -1);
        nf.fold(0x2u, 0, 4, posA, 100);
        CHECK(nf.row == 1);
    }

    if (g_fail == 0) printf("nf_row_contract_test: PASS\n");
    return g_fail != 0;
}
