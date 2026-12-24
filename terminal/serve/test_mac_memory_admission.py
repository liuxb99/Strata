"""R5 admission model with the numbers measured on the 128 GB Mac Studio (2026-12-23)."""
import unittest

from serve.server_parts.mac_memory_admission import GIB, H3_NEED_BYTES, admission

PAGE = 16384


def vm(free, spec=0.23, purg=0.45, fb=32.0, anon=50.4, wired=4.2, comp=0.62, floor_pages=2932746, pressure=1):
    p = lambda g: int(g * GIB) // PAGE
    return {"type": "vm", "ok": 1, "page": PAGE, "total_gib": 128.0, "pressure": pressure, "swapouts": 1,
            "strict_free_pages": p(free), "speculative_pages": p(spec), "purgeable_pages": p(purg),
            "file_backed_pages": p(fb), "anonymous_pages": p(anon), "wired_pages": p(wired),
            "compressor_pages": p(comp), "inactive_pages": p(40), "filecache_min_pages": floor_pages}


def cls(**g):
    return {k: {"files": 1, "resident_gib": v} for k, v in g.items()}


class AdmissionTest(unittest.TestCase):
    def test_h3_text_encoder_left_in_read_ahead_is_not_a_shortage(self):
        # 16:55: free 17.21, speculative 22.41, file-backed 54.78; the 22.18 GiB encoder is clean and unused (C)
        a = admission(vm(17.21, spec=22.41, fb=54.78), cls(P=19.9, C=22.18))
        self.assertEqual(a["memoryVerdict"], "READY_NOW")      # free + read-ahead + purgeable = 40.07 GiB
        self.assertEqual(a["verdict"], "READY_AFTER_RECLAIM")  # but H3's own guard reads strict free (2026-12-24)
        self.assertGreater(a["reclaimBudgetBytes"], 19 * GIB)   # but strict free (the old gates) needs Reclaim
        self.assertLessEqual(a["reclaimBudgetBytes"], int(22.18 * GIB))

    def test_floor_counts_only_cache_above_it(self):
        # free 19.83, file-backed 59.69 (Strata model 19.9 in use), nothing found by the census
        a = admission(vm(19.83, spec=0.3, fb=59.69), cls(P=19.9), {"strictFreeGate": False})
        self.assertEqual(a["kernelDropsBytes"], int(59.69 * GIB) // PAGE * PAGE - int(2932746 * PAGE))
        # 20.58 now + 14.94 above the floor = 35.52 < 36.22: only with the compression allowance
        self.assertEqual(a["verdict"], "READY_WITH_COMPRESSION")
        self.assertLess(a["nowBytes"] + a["kernelDropsBytes"], H3_NEED_BYTES)
        # the same with 25 GiB of it found unused: Reclaim brings it below the floor and it still counts
        b = admission(vm(19.83, spec=0.3, fb=59.69), cls(P=19.9, C=25.0))
        self.assertEqual(b["verdict"], "READY_AFTER_RECLAIM")
        self.assertEqual(b["memoryVerdict"], "READY_AFTER_RECLAIM")

    def test_strata_busy_wired_and_compression_allowance(self):
        # free 15.52, file-backed 39.88, wired 42 (Strata keep-alive)
        a = admission(vm(15.52, spec=0.3, fb=39.88, wired=42), cls(P=19.9, C=15.0), strata_wired_bytes=38 * GIB)
        self.assertEqual(a["memoryVerdict"], "READY_WITH_COMPRESSION")
        self.assertEqual(a["verdict"], "NOT_ENOUGH_FOR_STRICT_GATE")
        self.assertIn("keep-alive", a["note"])
        b = admission(vm(15.52, spec=0.3, fb=39.88, wired=42), cls(P=19.9, C=2.0))
        self.assertEqual(b["memoryVerdict"], "NOT_ENOUGH")
        self.assertGreater(b["shortBytes"], 0)

    def test_no_census_counts_no_file_cache_and_pressure_blocks(self):
        a = admission(vm(20, fb=60), None)
        self.assertEqual(a["kernelDropsBytes"], 0)
        self.assertEqual(a["reclaimBudgetBytes"], 0)
        self.assertEqual(admission(vm(50, pressure=2), None)["verdict"], "BLOCKED_PRESSURE")
        self.assertEqual(admission(vm(50, comp=20), cls(C=0))["compressAllowanceBytes"], 0)
        self.assertEqual(admission(None)["verdict"], "NOT_MEASURED")
        self.assertEqual(admission({"ok": 1, "page": PAGE})["verdict"], "NOT_MEASURED")

    def test_after_h3_on_device_numbers(self):
        # 2026-12-24 acceptance A2, post: strict free 16.1, read-ahead 24.5; Reclaim then freed 24.8 GiB
        a = admission(vm(16.1, spec=24.5, fb=40.2), cls(P=19.9, C=24.8))
        self.assertEqual(a["verdict"], "READY_AFTER_RECLAIM")
        self.assertEqual(admission(vm(38.4, spec=0.1, fb=15.7), cls(P=12.0))["verdict"], "READY_NOW")
        self.assertEqual(admission(vm(16.1, spec=24.5, fb=40.2), None)["verdict"], "NOT_ENOUGH_FOR_STRICT_GATE")

    def test_need_is_configurable(self):
        self.assertEqual(admission(vm(30), None, {"needBytes": 20 * GIB})["verdict"], "READY_NOW")


if __name__ == "__main__":
    unittest.main()
