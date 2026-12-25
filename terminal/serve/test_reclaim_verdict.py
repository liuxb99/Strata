"""R2 reclaim verdict (serve/server_parts/reclaim_verdict.py), the R2 run receipt and finalize (runs on any OS, fake
tools, no memory is touched).  The MEASURED numbers are the Mac Studio readings of 2026-12-23..25."""
import json
import pathlib
import subprocess
import sys
import tempfile
import unittest

from serve.server_parts import reclaim_verdict as V
from serve.server_parts.mac_filebacked_reclaim import GIB, RUN_CONFIRM, MacFileBackedReclaim
from serve.test_mac_filebacked_reclaim import Fake, census, quick_idle

PAGE = 16384


def vm(free, fb, wired, anon, comp=0.6, spec=0.5, swapouts=135268382, pressure=1, total=128.0, tag="t"):
    p = lambda g: int(round(g * GIB)) // PAGE  # noqa: E731
    return {"type": "vm", "tag": tag, "ok": 1, "page": PAGE, "total_gib": total, "strict_free_pages": p(free),
            "speculative_pages": p(spec), "file_backed_pages": p(fb), "anonymous_pages": p(anon),
            "wired_pages": p(wired), "compressor_pages": p(comp), "swapouts": swapouts, "pressure": pressure}


def win(gib, path="/x"):
    return {"type": "file", "action": "INVALIDATED", "path": path, "freed_bytes": int(gib * GIB)}


class VerdictTest(unittest.TestCase):
    def test_ledger_needs_every_counter(self):
        b = V.ledger(vm(17, 60, 5, 40))
        self.assertEqual(b["total"], 128 * GIB)
        self.assertGreaterEqual(b["other"], 0)
        x = vm(17, 60, 5, 40)
        del x["wired_pages"]
        self.assertIsNone(V.ledger(x))
        self.assertIsNone(V.ledger({**vm(17, 60, 5, 40), "pressure": 3}))
        self.assertEqual(V.verdict(x, vm(17, 60, 5, 40), "T2")["verdict"], "NOT_VERIFIED")

    def test_maintenance_restore_swing_is_classification_shift(self):
        # MEASURED: File-backed 61.15 -> 15.58, Wired 4.76 -> 69.49, strict free 17.55 -> 17.06; nothing released
        v = V.verdict(vm(17.55, 61.15, 4.76, 40.0), vm(17.06, 15.58, 69.49, 21.33), "T2")
        self.assertEqual(v["verdict"], "CLASSIFICATION_SHIFT")
        self.assertLess(abs(v["realReleaseBytes"]), GIB)
        self.assertGreater(v["classificationShiftBytes"], 60 * GIB)

    def test_release_is_single_until_paired(self):
        # S2-like (MEASURED): 5.07 GiB of source pages invalidated, READY strict free 12.92 -> 18.37 GiB
        v = V.verdict(vm(12.92, 61.0, 4.7, 40.0), vm(18.37, 55.93, 4.7, 39.62), "T3_300", windows=[win(5.07)])
        self.assertEqual(v["verdict"], "REAL_RELEASE_SINGLE")
        self.assertTrue(v["final"])

    def test_dec24_over_budget(self):
        # MEASURED: 8 GiB asked, two files dropped 37.81 GiB, strict free 0.99 -> 38.79
        v = V.verdict(vm(0.99, 60, 5, 40), vm(38.79, 22.19, 5, 40), "T2", windows=[win(25), win(12.81)],
                      requested_bytes=8 * GIB)
        self.assertEqual(v["verdict"], "OVER_BUDGET")

    def test_dec23_nothing_safe(self):
        # MEASURED 16:34: no target, strict free 15.520 -> 15.513
        v = V.verdict(vm(15.520, 39.882, 42.003, 29.180), vm(15.513, 39.882, 41.989, 29.201), "T2")
        self.assertEqual(v["verdict"], "NO_SAFE_TARGET")

    def test_refilled_compression_pressure_and_owner_release(self):
        a, b = vm(10, 30, 5, 40), vm(14, 26, 5, 40)
        self.assertEqual(V.verdict(a, b, "T3_300", windows=[win(4)], refill_bytes=3 * GIB)["verdict"], "REFILLED")
        self.assertEqual(V.verdict(a, vm(14, 26, 5, 40, swapouts=135268392), "T3_300", windows=[win(4)])["verdict"],
                         "PAID_BY_COMPRESSION")
        self.assertEqual(V.verdict(a, b, "T2", windows=[win(4)], pressures=[2])["verdict"], "NOT_VERIFIED")
        # a program said 3 GiB were released, occupied memory fell 0.1 GiB: the rest only moved
        v = V.verdict(vm(10, 30, 25, 40), vm(10.1, 30, 22, 42.9), "T3_300",
                      owner_releases=[{"bytes": 3 * GIB, "result": "DONE"}])
        self.assertEqual(v["verdict"], "CLASSIFICATION_SHIFT")

    def test_control_and_ab(self):
        c = V.verdict(vm(10, 30, 5, 40), vm(10.5, 29.5, 5, 40), "T3_300", control=True)
        t = V.verdict(vm(10, 30, 5, 40), vm(14, 26, 5, 40), "T3_300", windows=[win(4)])
        self.assertEqual(c["verdict"], "CONTROL")
        ok = V.ab([(c, t), (c, t)])
        self.assertEqual(ok["verdict"], "REAL_RELEASE")
        self.assertAlmostEqual(ok["effectMinBytes"] / GIB, 3.5, places=2)
        self.assertEqual(V.ab([(c, t)])["verdict"], "NOT_VERIFIED")
        self.assertEqual(V.ab([(t, c), (c, t)])["verdict"], "NOT_VERIFIED")
        early = dict(t, final=False)
        self.assertEqual(V.ab([(c, early), (c, t)])["verdict"], "NOT_VERIFIED")


class FullFake(Fake):
    """Fake tools whose VM lines carry every counter; evicting moves file-backed pages to free."""

    def __init__(self, *a, refill_gib=0.0, **k):
        super().__init__(*a, **k)
        self.fb, self.refill = 60.0, refill_gib

    def __call__(self, args, **kw):
        if "fbr_census" in args[0] and "--files-from" in args and "refill.txt" in args[args.index("--files-from") + 1]:
            class R:
                returncode, stderr = 0, ""
            paths = pathlib.Path(args[args.index("--files-from") + 1]).read_text().split()
            R.stdout = "".join(json.dumps({"type": "file", "path": p, "resident_bytes": int(self.refill * GIB / len(paths))}) + "\n"
                               for p in paths)
            self.calls.append(args)
            return R()
        r = super().__call__(args, **kw)
        if "fbr_procs" in args[0]:
            free = self.free_pages * PAGE / GIB
            line = vm(free, self.fb - (free - 0.85), 5, 40, tag="procs", swapouts=100, pressure=self.pressure)
            rows = r.stdout.splitlines()
            r.stdout = "\n".join([json.dumps(line)] + rows[1:]) + "\n"
        return r


class RunReceiptTest(unittest.TestCase):
    def make(self, fake):
        self.now = [1_000_000.0]
        self.r = MacFileBackedReclaim(home=tempfile.mkdtemp(), run=fake, platform="darwin", wall=lambda: self.now[0])
        (self.r.home / "protect.json").write_text(json.dumps({"admission":{"strictFreeGate":True}}))
        return self.r

    def rows(self, name):
        return [json.loads(x) for x in (pathlib.Path(self.r.home) / "receipts" / name).read_text().splitlines()]

    def test_run_receipt_has_ledger_and_provisional_verdict(self):
        fake = FullFake(census())
        code, res = self.make(fake).run_all({"confirm": RUN_CONFIRM}, idle_factory=quick_idle)
        self.assertEqual(code, 200, res)
        self.assertEqual(res["verdictR2"]["phase"], "T2")
        self.assertFalse(res["verdictR2"]["final"])
        self.assertEqual(res["verdictR2"]["verdict"], "REAL_RELEASE_SINGLE")
        rows = self.rows(res["receipt"])
        self.assertEqual([x["phase"] for x in rows if x["type"] == "ledger"], ["T0", "T2"])
        # the per-file evidence has its own receipt and survives the run receipt
        files_receipt = res["fileCache"]["receipt"]
        self.assertNotEqual(files_receipt, res["receipt"])
        self.assertTrue(any(x.get("type") == "file" for x in self.rows(files_receipt)))
        self.assertIn("endedAtEpoch", next(x for x in rows if x["type"] == "run_end"))

    def test_control_releases_nothing(self):
        fake = FullFake(census())
        code, res = self.make(fake).run_all({"confirm": RUN_CONFIRM, "goal": "control"}, idle_factory=quick_idle)
        self.assertEqual(code, 200, res)
        self.assertEqual(res["verdictR2"]["verdict"], "CONTROL")
        self.assertEqual(res["fileCache"]["stop"], "CONTROL_NO_RELEASE")
        self.assertTrue(any("fbr_census" in a[0] for a in fake.calls))        # the same census as a treatment
        self.assertFalse(any("fbr_evict" in a[0] for a in fake.calls))

    def test_budget_cap_and_programs_left_alone(self):
        class OneIdle:
            released = []
            def __init__(self, **kw):
                pass
            def survey(self):
                return [{"label": "ollama", "pid": 9}], [], None, None
            def release(self, e):
                OneIdle.released.append(e)
                return {**e, "releasedBytes": GIB, "action": "SIGTERM"}
        fake = FullFake(census())
        R = self.make(fake)
        self.assertEqual(R.run_all({"confirm": RUN_CONFIRM, "budgetBytes": 0})[0], 400)
        self.assertEqual(R.run_all({"confirm": RUN_CONFIRM, "budgetBytes": "4"})[0], 400)
        self.assertEqual(R.run_all({"confirm": RUN_CONFIRM, "releasePrograms": "no"})[0], 400)
        code, res = R.run_all({"confirm": RUN_CONFIRM, "goal": "all", "budgetBytes": 4 * GIB, "releasePrograms": False},
                              idle_factory=OneIdle)
        self.assertEqual(code, 200, res)
        self.assertEqual(OneIdle.released, [])
        self.assertEqual(res["programs"], [])
        self.assertEqual(res["skipped"][0]["reason"], "NOT_ASKED")
        ev = [a for a in fake.calls if "fbr_evict" in a[0]][0]
        self.assertEqual(ev[ev.index("--budget-gib") + 1], f"{4 * GIB / GIB:.17g}")
        self.assertEqual(res["fileCache"]["budgetCapBytes"], 4 * GIB)

    def test_finalize_waits_measures_refill_and_appends_once(self):
        fake = FullFake(census())
        R = self.make(fake)
        _, res = R.run_all({"confirm": RUN_CONFIRM}, idle_factory=quick_idle)
        name = res["receipt"]
        self.assertEqual(R.finalize({"receipt": "../x.jsonl"})[0], 400)
        self.assertEqual(R.finalize({"receipt": name, "phase": "T9"})[0], 400)
        code, early = R.finalize({"receipt": name, "phase": "T3_60"})
        self.assertEqual(code, 409)
        self.assertGreater(early["retryAfterS"], 0)
        self.now[0] += 61
        code, v = R.finalize({"receipt": name, "phase": "T3_60"})
        self.assertEqual(code, 200, v)
        self.assertTrue(v["final"])
        self.assertEqual(v["refilledBytes"], 0)
        self.assertEqual(v["verdict"], "REAL_RELEASE_SINGLE")
        self.assertEqual(R.finalize({"receipt": name, "phase": "T3_60"})[0], 409)
        rows = self.rows(name)
        self.assertEqual([x["phase"] for x in rows if x["type"] == "verdict"], ["T2", "T3_60"])

    def test_finalize_sees_files_read_back(self):
        fake = FullFake(census(), refill_gib=30.0)
        R = self.make(fake)
        _, res = R.run_all({"confirm": RUN_CONFIRM}, idle_factory=quick_idle)
        self.now[0] += 301
        code, v = R.finalize({"receipt": res["receipt"], "phase": "T3_300"})
        self.assertEqual(code, 200, v)
        self.assertEqual(v["verdict"], "REFILLED")

    def test_ab_tool_on_receipts(self):
        fake = FullFake(census(strict_gib=0.85))
        R = self.make(fake)
        names = []
        for goal in ("control", "h3", "control", "h3"):
            _, res = R.run_all({"confirm": RUN_CONFIRM, "goal": goal}, idle_factory=quick_idle)
            self.now[0] += 301
            self.assertEqual(R.finalize({"receipt": res["receipt"], "phase": "T3_300"})[0], 200)
            names.append(str(pathlib.Path(R.home) / "receipts" / res["receipt"]))
            self.now[0] += 1
            fake.free_pages = int(0.85 * GIB) // PAGE                      # each arm starts from the same state
        tool = pathlib.Path(__file__).resolve().parent / "fbr" / "fbr_ab.py"
        r = subprocess.run([sys.executable, "-I", str(tool), "--pair", names[0], names[1], "--pair", names[2], names[3]],
                           capture_output=True, text=True)
        out = json.loads(r.stdout)
        self.assertEqual(out["verdict"], "REAL_RELEASE", r.stdout + r.stderr)
        self.assertEqual(r.returncode, 0)


if __name__ == "__main__":
    unittest.main()
