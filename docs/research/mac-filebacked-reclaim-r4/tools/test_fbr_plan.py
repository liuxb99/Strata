#!/usr/bin/env python3
"""Unit tests for fbr_plan.py on synthetic census data (Linux-runnable; no macOS needed)."""
import json, os, sys, tempfile, unittest
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fbr_plan as P

G = 1 << 30
PAGE = 16384
CFG = {"protected_process_names": ["strata", "hermes"],
       "protected_path_prefixes": ["/Models/strata/"],
       "h3_warm_path_prefixes": ["/Models/h3/"], "never_evict_path_prefixes": ["/Keep/"]}


def vm(strict_gib, pressure=1):
    return {"type": "vm", "tag": "census_start", "page": PAGE,
            "strict_free_pages": int(strict_gib * G) // PAGE, "pressure": pressure}


def f(path, res_gib, users=(), mapped=0, write=0, mod=0, atime=0):
    return {"type": "file", "path": path, "dev": 1, "ino": abs(hash(path)) % 10**9, "size": int(res_gib * G),
            "mtime_ns": 1, "atime": atime, "resident_bytes": int(res_gib * G), "modified_bytes": mod,
            "users": list(users), "mapped": mapped, "write_open": write}


class T(unittest.TestCase):
    def test_classes(self):
        files = [
            f("/Models/strata/qwen.gguf", 18.55, users=[{"pid": 1, "name": "strata", "mapped": 1}], mapped=1),
            f("/Models/strata/unmapped-but-protected.bin", 1),
            f("/tmp/old.bin", 2, users=[{"pid": 2, "name": "strata", "mapped": 0}]),
            f("/Models/h3/dit.safetensors", 20.97),
            f("/opt/h3-legacy/ckpt.bin", 4, users=[{"pid": 3, "name": "mmh3", "mapped": 1}], mapped=1),
            f("/Users/x/log.txt", 1, users=[{"pid": 4, "name": "x", "write_open": 1}], write=1),
            f("/Users/x/reading.mp4", 1, users=[{"pid": 5, "name": "QuickTime"}]),
            f("/Users/x/dirty.bin", 1, mod=PAGE),
            f("/Keep/a.bin", 1),
            f("/System/Library/x.dylib", 1),
            f("/Users/x/DrawThings/models/sdxl.ckpt", 6.5, atime=10),
            f("/Users/x/Downloads/old.mov", 3, atime=5),
        ]
        s, c = P.plan(vm(0.85), files, CFG, P.H3_REQUIRED_BYTES, 2 * G)
        got = {x["path"]: x["class"] for x in files}
        self.assertEqual(got["/Models/strata/qwen.gguf"], "P")
        self.assertEqual(got["/Models/strata/unmapped-but-protected.bin"], "P")
        self.assertEqual(got["/tmp/old.bin"], "P")               # open by a protected process
        self.assertEqual(got["/Models/h3/dit.safetensors"], "W")
        self.assertEqual(got["/opt/h3-legacy/ckpt.bin"], "M")
        self.assertEqual(got["/Users/x/log.txt"], "B")
        self.assertEqual(got["/Users/x/reading.mp4"], "O")
        self.assertEqual(got["/Users/x/dirty.bin"], "D")
        self.assertEqual(got["/Keep/a.bin"], "P")
        self.assertEqual(got["/System/Library/x.dylib"], "X")
        self.assertEqual([x["path"] for x in c], ["/Users/x/Downloads/old.mov", "/Users/x/DrawThings/models/sdxl.ckpt"])
        self.assertEqual(s["verdict"], "INSUFFICIENT_CLEAN_UNUSED_POOL")   # 9.5 GiB < 35.37 + 2
        self.assertAlmostEqual(s["gap_gib"], 36.22 - 0.85, places=2)

    def test_sufficient_and_budget(self):
        files = [f(f"/Users/x/cache/{i}.bin", 5, atime=i) for i in range(9)]   # 45 GiB clean unused
        s, c = P.plan(vm(0.85), files, CFG, P.H3_REQUIRED_BYTES, 2 * G)
        self.assertEqual(s["verdict"], "CANDIDATE_POOL_SUFFICIENT_PENDING_MEASURED_TRIAL")
        self.assertAlmostEqual(s["budget_gib"], 36.22 - 0.85 + 2, places=2)
        self.assertEqual(c[0]["path"], "/Users/x/cache/0.bin")

    def test_pressure_blocks(self):
        files = [f(f"/Users/x/cache/{i}.bin", 5) for i in range(9)]
        s, _ = P.plan(vm(0.85, pressure=2), files, CFG, P.H3_REQUIRED_BYTES, 2 * G)
        self.assertEqual(s["verdict"], "BLOCKED_PRESSURE_NOT_NORMAL")

    def test_already_above(self):
        s, c = P.plan(vm(40), [], CFG, P.H3_REQUIRED_BYTES, 2 * G)
        self.assertEqual(s["verdict"], "ALREADY_ABOVE_THRESHOLD")
        self.assertEqual(s["budget_gib"], 0)

    def test_no_vm_fails_closed(self):
        s, _ = P.plan(None, [], CFG, P.H3_REQUIRED_BYTES, 2 * G)
        self.assertEqual(s["verdict"], "NOT_VERIFIED_NO_VM_SAMPLE")

    def test_cli_roundtrip(self):
        d = tempfile.mkdtemp()
        cen = os.path.join(d, "c.jsonl")
        with open(cen, "w") as o:
            o.write(json.dumps(vm(0.85)) + "\n")
            o.write(json.dumps(f("/Users/x/a\tb.bin", 1)) + "\n")      # tab in path: never written to TSV
            o.write(json.dumps(f("/Users/x/ok.bin", 1)) + "\n")
        pr = os.path.join(d, "p.json"); json.dump(CFG, open(pr, "w"))
        out = os.path.join(d, "plan.tsv")
        P.main([cen, "--protect", pr, "--plan-out", out, "--summary-out", os.path.join(d, "s.json")])
        rows = [l for l in open(out) if not l.startswith("#")]
        self.assertEqual(len(rows), 1)
        self.assertTrue(rows[0].rstrip("\n").endswith("/Users/x/ok.bin"))
        self.assertEqual(len(rows[0].split("\t")), 6)


if __name__ == "__main__":
    unittest.main(verbosity=1)
