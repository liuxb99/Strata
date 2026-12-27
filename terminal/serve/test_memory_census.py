"""R2 census by owner class (serve/server_parts/memory_census.py, fbr_plan R class, POST /mac-memory/census).
Fake tools; runs on any OS; no memory is touched."""
import json
import tempfile
import unittest

from serve.server_parts import memory_census as MC
from serve.server_parts.mac_filebacked_reclaim import GIB, MacFileBackedReclaim
from serve.test_mac_filebacked_reclaim import Fake

PAGE = 16384


def census_out():
    vm = {"type": "vm", "tag": "census_start", "ok": 1, "page": PAGE, "strict_free_pages": int(17 * GIB) // PAGE,
          "file_backed_pages": int(61 * GIB) // PAGE, "wired_pages": int(4.75 * GIB) // PAGE, "pressure": 1}
    def f(path, gib, users=(), mapped=0, **kw):
        return {"type": "file", "path": path, "dev": 1, "ino": abs(hash(path)) % 10**9, "size": int(gib * GIB) + 1,
                "mtime_ns": 7, "atime": 0, "uid": 501, "resident_bytes": int(gib * GIB), "modified_bytes": 0,
                "referenced_other_bytes": 0, "users": list(users), "mapped": mapped, "write_open": 0, "access": "OPENED", **kw}
    strata = [{"pid": 1, "name": "strata-nemochonk", "mapped": 1, "write_open": 0}]
    rows = [vm,
            f("/Users/u/models/nano-00001-of-00002.gguf", 37.47, strata, 1),
            f("/Users/u/models/nano-00002-of-00002.gguf", 7.17, strata, 1),
            f("/Users/u/old/qwen-IQ3.gguf", 3.0),                      # no owner; gguf protected while Strata runs
            f("/Users/u/Movies/clip.mov", 2.0),
            f("/System/Library/Frameworks/Metal.framework/Metal", 0.05, [{"pid": 2, "name": "x", "mapped": 1}], 1, system=1),
            {"type": "file", "access": "REGION_ONLY", "private": 1, "path": "", "dev": 1, "ino": 42, "size": 0, "mtime_ns": 0,
             "atime": 0, "uid": 0, "resident_bytes": int(0.5 * GIB), "modified_bytes": 0, "users": [{"pid": 3, "name": "Mail", "mapped": 1}],
             "mapped": 1, "write_open": 0},
            {"type": "anon", "malloc_bytes": 3 * GIB, "gpu_iokit_bytes": 20 * GIB, "other_bytes": GIB},
            {"type": "summary", "files": 5, "pids": 765, "pids_denied": 242, "open_errors": 187, "unattributed_gib": 10.3,
             "unattributed_low_gib": 10.3, "unattributed_high_gib": 15.0, "region_only_gib": 0.5, "region_only_files": 1,
             "system_files": 1, "cow_private_gib": 0.0, "sample_state": "UNKNOWN"}]
    return "\n".join(json.dumps(r) for r in rows) + "\n"


class CensusTest(unittest.TestCase):
    def make(self):
        self.fake = Fake(census_out())
        self.r = MacFileBackedReclaim(home=tempfile.mkdtemp(), run=self.fake, platform="darwin")
        return self.r

    def test_census_endpoint_classes_and_privacy(self):
        R = self.make()
        self.assertIsNone(R.last_census())
        code, c = R.census({})
        self.assertEqual(code, 200, c)
        by = {k["class"]: k for k in c["classes"]}
        self.assertAlmostEqual(by["ACTIVE_MODEL"]["residentBytes"] / GIB, 37.47 + 7.17 + 3.0, places=2)
        self.assertEqual(by["GENERAL_CACHE"]["files"], 1)
        self.assertTrue(by["GENERAL_CACHE"]["reclaimable"])
        self.assertEqual(by["SYSTEM"]["files"], 1)
        self.assertFalse(by["SYSTEM"]["reclaimable"])
        self.assertEqual(by["REGION_ONLY"]["residentBytes"], int(0.5 * GIB))
        names = [m["name"] for m in by["ACTIVE_MODEL"]["models"]]
        self.assertIn("nano-00001-of-00002.gguf", names)
        self.assertEqual(by["ACTIVE_MODEL"]["models"][0]["owner"], "Strata")
        self.assertEqual(c["candidates"]["bytes"], 2 * GIB)
        self.assertEqual(c["coverage"]["programsDenied"], 242)
        self.assertEqual(c["unattributed"]["lowBytes"], int(10.3 * GIB))
        self.assertEqual(c["anonymous"]["gpuIokitBytes"], 20 * GIB)
        text = json.dumps(c)
        self.assertNotIn("/Users/", text)                     # file names only, never folders
        self.assertNotIn('"pid"', text)
        self.assertIsNotNone(R.last_census()["ageS"])

    def test_region_only_and_system_never_candidates(self):
        R = self.make()
        code, plan = R.plan()
        self.assertEqual(code, 200, plan)
        tsv = open(R._plan["tsv"]).read()
        self.assertNotIn("Metal.framework", tsv)
        self.assertIn("clip.mov", tsv)
        self.assertEqual(tsv.count("\n"), 2)                  # header + the one unused clean file

    def test_build_without_summary_or_vm(self):
        c = MC.build([], None, None)
        self.assertIsNone(c["fileBackedBytes"])
        self.assertEqual(c["unattributed"], {"lowBytes": None, "highBytes": None})
        self.assertEqual(MC.r2_class({"class": "C", "path": "/a/m.safetensors", "size": GIB}), "IDLE_MODEL")
        self.assertEqual(MC.r2_class({"class": "C", "path": "/a/m.safetensors", "size": 1}), "GENERAL_CACHE")
        self.assertIsNone(MC.name_of({"private": 1, "path": "/Users/u/Library/Mail/x"}))

    def test_not_darwin(self):
        self.assertEqual(MacFileBackedReclaim(home=tempfile.mkdtemp(), run=Fake(census_out()), platform="linux").census()[0], 404)


if __name__ == "__main__":
    unittest.main()
