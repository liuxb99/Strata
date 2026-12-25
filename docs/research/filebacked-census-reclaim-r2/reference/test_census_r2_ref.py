#!/usr/bin/env python3
"""Acceptance cases for census_r2_ref.py.  Run: python3 -I test_census_r2_ref.py (from this folder's parent is fine:
python3 -I docs/research/filebacked-census-reclaim-r2/reference/test_census_r2_ref.py).  Numbers marked MEASURED are
the Mac Studio readings quoted in the R2 request (2026-12-24/25); the rest are synthetic."""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import census_r2_ref as R  # noqa: E402

G = R.GIB


def gib(x):
    return int(round(x * G))


def vm(free, fb, wired, anon, comp=0.6, spec=0.5, other=None, swapouts=135268382, pressure=1, total=128.0):
    if other is None:
        other = total - free - fb - wired - anon - comp
    return {"total": gib(total), "strictFree": gib(free), "speculative": gib(spec), "fileBacked": gib(fb),
            "anonymous": gib(anon), "wired": gib(wired), "compressor": gib(comp), "other": gib(other),
            "swapouts": swapouts, "pressure": pressure}


class CensusTest(unittest.TestCase):
    def test_hardlink_and_firmlink_count_once_clone_twice(self):
        recs = [{"dev": 1, "ino": 10, "path": "/a/m.gguf", "size": gib(1), "resident_bytes": gib(1)},
                {"dev": 1, "ino": 10, "path": "/System/Volumes/Data/a/m.gguf", "size": gib(1), "resident_bytes": gib(1)},
                {"dev": 1, "ino": 11, "path": "/a/clone.gguf", "size": gib(1), "resident_bytes": gib(1)}]
        files = R.dedupe(recs)
        self.assertEqual(len(files), 2)
        self.assertEqual(sum(f["resident_bytes"] for f in files), gib(2))

    def test_region_only_takes_max_and_never_candidate(self):
        recs = [{"dev": 2, "ino": 5, "access": "REGION_ONLY", "resident_bytes": gib(0.3)},
                {"dev": 2, "ino": 5, "access": "REGION_ONLY", "resident_bytes": gib(0.7)}]
        L = R.ledger(vm(17, 20, 5, 40), recs, {}, "QUIESCENT")
        self.assertEqual(L["regionOnlyBytes"], gib(0.7))
        self.assertEqual(L["candidateBytes"], 0)

    def test_vision_projector_closed_but_owned_is_protected(self):
        # c083dd9 incident: the projector is loaded and its file closed, so it had no users.
        owners = R.owners_by_file([{"owner": {"pid": 77, "startSec": 1, "startUsec": 2}, "resources": [
            {"kind": "model_file", "dev": 3, "ino": 9, "state": "ACTIVE_CLOSED"}]}], {77: (1, 2)})
        f = {"dev": 3, "ino": 9, "path": "/m/mmproj.gguf", "size": gib(0.84), "resident_bytes": gib(0.84), "users": []}
        self.assertEqual(R.classify(f, owners), "ACTIVE_MODEL")

    def test_dead_owner_manifest_is_void(self):
        owners = R.owners_by_file([{"owner": {"pid": 77, "startSec": 1, "startUsec": 2}, "resources": [
            {"kind": "model_file", "dev": 3, "ino": 9, "state": "ACTIVE"}]}], {77: (1, 3)})  # pid reused
        self.assertEqual(owners, {})

    def test_old_model_without_owner_is_idle_model(self):
        f = {"dev": 4, "ino": 1, "path": "/m/old-IQ3.gguf", "size": gib(37.82), "resident_bytes": gib(16.9), "users": []}
        self.assertEqual(R.classify(f, {}), "IDLE_MODEL")

    def test_dirty_and_mapped_are_never_candidates(self):
        self.assertEqual(R.classify({"dev": 1, "ino": 1, "modified_bytes": 1, "users": []}, {}), "DIRTY")
        self.assertEqual(R.classify({"dev": 1, "ino": 2, "users": [{"name": "x", "mapped": 1}]}, {}), "OTHER_ACTIVE")

    def test_unattributed_exact_when_quiescent_interval_when_active(self):
        files = [{"dev": 1, "ino": i, "resident_bytes": gib(52.374 / 4), "users": [{"name": "s", "mapped": 1}]}
                 for i in range(4)]                                   # E0: 52.374 GiB examined, all mapped (MEASURED)
        q = R.ledger(vm(17.37, 52.374 + 13.446, 4.75, 40), files, {}, "QUIESCENT")
        self.assertEqual(q["unattributed"]["lowBytes"], q["unattributed"]["highBytes"])
        self.assertAlmostEqual(q["unattributed"]["lowBytes"] / G, 13.446, places=2)
        self.assertAlmostEqual(q["coverageRatio"], 0.7957, places=3)
        a = R.ledger(vm(17.06, 15.58, 69.49, 21.33), files, {}, "ACTIVE")  # model pages pinned (MEASURED swing)
        self.assertEqual(a["unattributed"]["lowBytes"], 0)
        self.assertGreater(a["unattributed"]["highBytes"], 0)
        self.assertIsNone(a["coverageRatio"])

    def test_quiescent_negative_is_flagged_not_hidden(self):
        files = [{"dev": 1, "ino": 1, "resident_bytes": gib(30), "users": []}]
        L = R.ledger(vm(17, 20, 15, 40), files, {}, "QUIESCENT")
        self.assertEqual(L["flag"], "WIRED_FILE_PAGES_PRESENT")


class VerdictTest(unittest.TestCase):
    def test_maintenance_restore_swing_is_classification_shift(self):
        # MEASURED: File-backed 61.15 -> 15.58, Wired 4.76 -> 69.49, Free 17.55 -> 17.06; nothing was reclaimed.
        t0 = vm(17.55, 61.15, 4.76, 40.0)
        t3 = vm(17.06, 15.58, 69.49, 21.33, other=128 - 17.55 - 61.15 - 4.76 - 40.0 - 0.6)
        v = R.verdict(t0, t3)
        self.assertEqual(v["verdict"], "CLASSIFICATION_SHIFT")
        self.assertLess(abs(v["realReleaseBytes"]), gib(0.6))
        self.assertGreater(v["classificationShiftBytes"], gib(60))

    def test_s2_like_release_needs_ab_before_it_counts(self):
        # S2 (MEASURED): source pages 5,446,615,040 -> 0, READY free median A 12.9215 vs C 18.3712 GiB.
        t0 = vm(12.9215, 61.0, 4.7, 40.0)
        t3 = vm(18.3712, 61.0 - 5.0726, 4.7, 40.0 - 0.3771)
        w = [{"residentBefore": 5446615040, "residentAfter": 0}]
        self.assertEqual(R.verdict(t0, t3, windows=w)["verdict"], "REAL_RELEASE_SINGLE")
        v = R.verdict(t0, t3, windows=w, ab_effects=[gib(5.4497), gib(5.2892)])
        self.assertEqual(v["verdict"], "REAL_RELEASE")
        self.assertEqual(v["abEffectMinBytes"], gib(5.2892))
        self.assertEqual(R.verdict(t0, t3, windows=w, ab_effects=[gib(5.4), -gib(0.2)])["verdict"], "NOT_VERIFIED")

    def test_dec24_over_budget(self):
        # MEASURED: 8 GiB requested, two files dropped 37.81 GiB.
        w = [{"residentBefore": gib(25.0), "residentAfter": 0}, {"residentBefore": gib(12.81), "residentAfter": 0}]
        v = R.verdict(vm(0.99, 60, 5, 40), vm(38.79, 22.19, 5, 40), windows=w, requested_bytes=gib(8))
        self.assertEqual(v["verdict"], "OVER_BUDGET")

    def test_nothing_to_do_is_zero_and_ok(self):
        v = R.verdict(vm(15.520, 39.882, 42.0, 29.18), vm(15.513, 39.882, 41.989, 29.201))   # MEASURED 12-23 16:34
        self.assertEqual(v["verdict"], "NO_SAFE_TARGET")

    def test_refilled(self):
        w = [{"residentBefore": gib(4), "residentAfter": 0}]
        v = R.verdict(vm(10, 30, 5, 40), vm(14, 26, 5, 40), windows=w, refill_bytes=gib(3))
        self.assertEqual(v["verdict"], "REFILLED")

    def test_paid_by_compression(self):
        w = [{"residentBefore": gib(4), "residentAfter": 0}]
        v = R.verdict(vm(10, 30, 5, 40), vm(14, 26, 5, 40, swapouts=135268382 + 10), windows=w)
        self.assertEqual(v["verdict"], "PAID_BY_COMPRESSION")

    def test_owner_release_counts_only_measured_occupied_drop(self):
        # A P1 bank declared released (3 GiB) but occupied fell 0.1 GiB: the Metal allocation number is not RAM.
        v = R.verdict(vm(10, 30, 25, 40), vm(10.1, 30, 22, 42.9), owner_releases=[{"bytes": gib(3), "result": "DONE"}])
        self.assertEqual(v["verdict"], "CLASSIFICATION_SHIFT")

    def test_pressure_not_normal_is_not_verified(self):
        w = [{"residentBefore": gib(4), "residentAfter": 0}]
        v = R.verdict(vm(10, 30, 5, 40), vm(14, 26, 5, 40), windows=w, pressures=(1, 2, 1))
        self.assertEqual(v["verdict"], "NOT_VERIFIED")


if __name__ == "__main__":
    unittest.main(verbosity=1)
