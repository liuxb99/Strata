"""R4 file-cache reclaim: plan/reclaim gating with fake tools (runs on any OS; no memory is touched)."""
import json
import pathlib
import tempfile
import unittest

from serve.server_parts.mac_filebacked_reclaim import (GIB, PLAN_TTL, RUN_CONFIRM, MacFileBackedReclaim, caller_allowed,
                                                       reclaim_observation)
from serve.server_parts.idle_ai_reclaim import IdleAiReclaim

PAGE = 16384


def census(strict_gib=0.85, pressure=1):
    vm = {"type": "vm", "tag": "census_start", "ok": 1, "page": PAGE,
          "strict_free_pages": int(strict_gib * GIB) // PAGE, "pressure": pressure}
    def f(path, gib, users=(), mapped=0, atime=0):
        return {"type": "file", "path": path, "dev": 1, "ino": abs(hash(path)) % 10**9, "size": int(gib * GIB),
                "mtime_ns": 7, "atime": atime, "uid": 501, "resident_bytes": int(gib * GIB), "modified_bytes": 0,
                "referenced_other_bytes": 0, "users": list(users), "mapped": mapped, "write_open": 0}
    rows = [vm,
            f("/Users/u/models/qwen.gguf", 18.55, users=[{"pid": 1, "name": "strata-native", "mapped": 1, "write_open": 0}], mapped=1),
            f("/Users/u/Downloads/a.mov", 30, atime=1),
            f("/Users/u/Downloads/b.dmg", 10, atime=2),
            {"type": "summary", "unattributed_gib": 3.0}]
    return "\n".join(json.dumps(r) for r in rows) + "\n"


class Fake:
    def __init__(self, census_out, evict_stop="BUDGET_REACHED", freed_gib=37.0, procs=None, pressure=1):
        self.calls, self.census_out, self.stop, self.freed = [], census_out, evict_stop, freed_gib
        self.procs, self.pressure, self.free_pages = list(procs or []), pressure, int(0.85 * GIB) // PAGE

    def __call__(self, args, **kw):
        self.calls.append(args)
        class R:
            returncode, stdout, stderr = 0, "", ""
        r = R()
        if args[0].endswith("clang"):
            pathlib.Path(args[args.index("-o") + 1]).write_text("bin")
        elif "fbr_procs" in args[0]:
            vm = {"type": "vm", "tag": "procs", "ok": 1, "page": PAGE, "strict_free_pages": self.free_pages,
                  "pressure": self.pressure, "swapouts": 100}
            r.stdout = "\n".join(json.dumps(x) for x in [vm, *self.procs, {"type": "procs_end"}]) + "\n"
        elif "fbr_census" in args[0]:
            r.stdout = self.census_out
        elif "fbr_evict" in args[0]:
            receipt = pathlib.Path(args[args.index("--receipt") + 1])
            plan = pathlib.Path(args[args.index("--plan") + 1]).read_text()
            assert "qwen.gguf" not in plan, "a file mapped by Strata must never be in the plan"
            lines = [{"type": "vm", "tag": "evict_before", "ok": 1, "page": PAGE, "strict_free_pages": int(.85 * GIB) // PAGE, "pressure": 1, "swapouts": 100},
                     {"type": "file", "action": "INVALIDATED", "path": "/Users/u/Downloads/a.mov", "freed_bytes": 30 * GIB},
                     {"type": "file", "action": "INVALIDATED", "path": "/Users/u/Downloads/b.dmg", "freed_bytes": 7 * GIB},
                     {"type": "vm", "tag": "evict_after", "ok": 1, "page": PAGE, "strict_free_pages": int(.85 * GIB) // PAGE + int(self.freed * GIB) // PAGE, "pressure": 1, "swapouts": 100},
                     {"type": "evict_end", "stop": self.stop, "strict_free_delta_gib": self.freed, "swapouts_delta": 0}]
            receipt.write_text("\n".join(json.dumps(x) for x in lines) + "\n")
            r.returncode = 3 if self.stop.startswith("ABORT") else 0
            self.free_pages += int(self.freed * GIB) // PAGE
        return r


class ReceiptObservationTest(unittest.TestCase):
    def sample(self):
        return [
            {"type": "vm", "tag": "evict_before", "ok": 1, "page": PAGE,
             "strict_free_pages": 1000000, "swapouts": 42, "pressure": 1},
            {"type": "vm", "tag": "evict_after", "ok": 1, "page": PAGE,
             "strict_free_pages": 1000001, "swapouts": 42, "pressure": 1},
            {"type": "evict_end", "strict_free_delta_gib": 0.0, "swapouts_delta": 0},
        ]

    def test_exact_raw_delta_is_not_rounded_or_credited(self):
        v = reclaim_observation(self.sample())
        self.assertEqual(v["strictFreeDeltaBytes"], PAGE)
        self.assertEqual(v["strictFreeAfterBytes"], 1000001 * PAGE)
        self.assertEqual(v["measurementStatus"], "MEASURED_UNATTRIBUTED")
        self.assertEqual(v["verifiedReclaimedBytes"], 0)

    def test_invalid_missing_or_unordered_counters_are_unknown(self):
        rows = self.sample()
        variants = [rows[1:], [rows[1], rows[0], rows[2]], [rows[0], rows[0], rows[1], rows[2]],
                    [{"type": "file"}, *rows],
                    [rows[0], dict(rows[1], ok=0), rows[2]],
                    [rows[0], dict(rows[1], page=4096), rows[2]],
                    [rows[0], dict(rows[1], swapouts=41), rows[2]],
                    [rows[0], dict(rows[1], swapouts=43), rows[2]],
                    [rows[0], dict(rows[1], strict_free_pages=True), rows[2]]]
        for case in variants:
            with self.subTest(case=case):
                v = reclaim_observation(case)
                self.assertEqual(v["measurementStatus"], "NOT_VERIFIED")
                self.assertIsNone(v["strictFreeDeltaBytes"])
                self.assertEqual(v["verifiedReclaimedBytes"], 0)

    def test_negative_global_delta_remains_visible(self):
        before, after, end = self.sample()
        v = reclaim_observation([before, dict(after, strict_free_pages=999999), end])
        self.assertEqual(v["strictFreeDeltaBytes"], -PAGE)
        self.assertEqual(v["verifiedReclaimedBytes"], 0)


class ReclaimTest(unittest.TestCase):
    def make(self, fake, now=None):
        self.tmp = tempfile.mkdtemp()
        self.now = now or [100.0]
        (pathlib.Path(self.tmp) / "protect.json").write_text(json.dumps({"admission":{"strictFreeGate":True}}))
        return MacFileBackedReclaim(home=self.tmp, run=fake, clock=lambda: self.now[0], platform="darwin")

    def test_plan_excludes_strata_and_sizes_budget(self):
        fake = Fake(census())
        R = self.make(fake)
        code, p = R.plan()
        self.assertEqual(code, 200, p)
        self.assertEqual(p["candidateBytes"], 40 * GIB)
        self.assertEqual(p["verdict"], "CANDIDATE_POOL_SUFFICIENT_PENDING_MEASURED_TRIAL")
        self.assertGreaterEqual(p["protectedBytes"], int(18.5 * GIB))
        self.assertEqual([c["name"] for c in p["topCandidates"]], ["a.mov", "b.dmg"])
        self.assertFalse(any("evict" in a[0] for a in fake.calls), "a plan never evicts")

    def test_reclaim_needs_confirm_fresh_plan_and_bounded_budget(self):
        fake = Fake(census())
        R = self.make(fake)
        _, p = R.plan()
        ok = {"planId": p["planId"], "budgetBytes": 37 * GIB, "confirm": "RECLAIM_CLEAN_UNUSED_FILE_CACHE"}
        self.assertEqual(R.reclaim({**ok, "confirm": "yes"})[0], 400)
        self.assertEqual(R.reclaim({**ok, "planId": "other"})[0], 409)
        self.assertEqual(R.reclaim({**ok, "budgetBytes": 41 * GIB})[0], 400)
        self.assertEqual(R.reclaim({**ok, "budgetBytes": 1.5})[0], 400)
        self.assertEqual(R.reclaim({**ok, "lease": "bad lease!"})[0], 400)
        self.now[0] += PLAN_TTL + 1
        self.assertEqual(R.reclaim(ok)[0], 409)
        self.now[0] -= PLAN_TTL + 1
        code, res = R.reclaim(ok)
        self.assertEqual(code, 200, res)
        self.assertEqual(res["filesInvalidated"], 2)
        self.assertEqual(res["strictFreeDeltaBytes"], 37 * GIB)
        self.assertEqual(res["measurementStatus"], "MEASURED_UNATTRIBUTED")
        self.assertEqual(res["verifiedReclaimedBytes"], 0)
        self.assertFalse(res["aborted"])
        ev = [a for a in fake.calls if "fbr_evict" in a[0]][0]
        self.assertIn("--execute", ev)
        self.assertIn("--lease", ev)
        self.assertEqual(R.reclaim(ok)[0], 409, "a plan is used once")

    def test_pressure_blocks_reclaim(self):
        R = self.make(Fake(census(pressure=2)))
        _, p = R.plan()
        self.assertEqual(p["verdict"], "BLOCKED_PRESSURE_NOT_NORMAL")
        code, _ = R.reclaim({"planId": p["planId"], "budgetBytes": GIB, "confirm": "RECLAIM_CLEAN_UNUSED_FILE_CACHE"})
        self.assertEqual(code, 409)

    def test_abort_is_reported(self):
        R = self.make(Fake(census(), evict_stop="ABORT_NEW_SWAPOUT", freed_gib=3))
        _, p = R.plan()
        code, res = R.reclaim({"planId": p["planId"], "budgetBytes": GIB, "confirm": "RECLAIM_CLEAN_UNUSED_FILE_CACHE"})
        self.assertEqual(code, 200)
        self.assertTrue(res["aborted"])
        self.assertEqual(res["stop"], "ABORT_NEW_SWAPOUT")

    def test_not_darwin_and_busy(self):
        R = MacFileBackedReclaim(home=tempfile.mkdtemp(), run=Fake(census()), platform="linux")
        self.assertEqual(R.plan()[0], 404)
        self.assertEqual(R.reclaim({})[0], 404)
        D = self.make(Fake(census()))
        D._lock.acquire()
        try:
            self.assertEqual(D.plan()[0], 409)
        finally:
            D._lock.release()

    def test_user_config_cannot_remove_protected_names(self):
        R = self.make(Fake(census()))
        pathlib.Path(self.tmp, "protect.json").write_text(json.dumps(
            {"protected_process_names": ["Hermes Gateway"], "h3_warm_path_prefixes": ["~/AI/h3"], "scan_dirs": ["/nonexistent"]}))
        cfg = R.protect_config()
        self.assertIn("strata", cfg["protected_process_names"])
        self.assertIn("hermes gateway", cfg["protected_process_names"])
        self.assertEqual(cfg["scan_dirs"], [])
        self.assertTrue(cfg["h3_warm_path_prefixes"][0].endswith("/AI/h3"))

    def test_tilde_means_the_account_home_even_when_HOME_differs(self):
        import os, pwd
        from unittest import mock
        import serve.server_parts.mac_filebacked_reclaim as M
        with mock.patch.dict(os.environ, {"HOME": "/tmp/candidate-home"}):
            self.assertEqual(M.expand("~/Movies"), pwd.getpwuid(os.getuid()).pw_dir + "/Movies")
            self.assertEqual(M.expand("/abs/x"), "/abs/x")
            self.assertTrue(str(M.default_home()).startswith(pwd.getpwuid(os.getuid()).pw_dir))


def quick_idle(**kw):
    return IdleAiReclaim(sleep=lambda s: None, **kw)


class OSPlanTest(unittest.TestCase):
    def test_default_available_no_reclaim_when_os_estimate_fits(self):
        lines = [json.loads(x) for x in census(13.28).splitlines()]
        lines[0].update(total_gib=128, inactive_pages=24*GIB//PAGE,
                        speculative_pages=GIB//5//PAGE, swap_usage_ok=1, swap_used_bytes=4*GIB)
        r = MacFileBackedReclaim(home=tempfile.mkdtemp(), run=Fake("\n".join(map(json.dumps,lines))+"\n"), platform="darwin")
        code, plan = r.plan()
        self.assertEqual(code, 200)
        self.assertEqual(plan["requiredAvailableBytes"], 28*GIB)
        self.assertEqual(plan["gapBytes"], 0)
        self.assertEqual(plan["admission"]["verdict"], "READY_NOW")
        self.assertEqual(plan["admission"]["reclaimBudgetBytes"], 0)
        self.assertGreater(plan["candidateBytes"], 0)
        self.assertIsNone(plan["requiredStrictFreeBytes"])


class RunAllTest(unittest.TestCase):
    def make(self, fake):
        self.r = MacFileBackedReclaim(home=tempfile.mkdtemp(), run=fake, platform="darwin")
        (self.r.home / "protect.json").write_text(json.dumps({"admission":{"strictFreeGate":True}}))
        return self.r

    def test_run_drops_file_cache_and_reports_measured_numbers(self):
        fake = Fake(census())
        code, res = self.make(fake).run_all({"confirm": RUN_CONFIRM}, idle_factory=quick_idle)
        self.assertEqual(code, 200, res)
        self.assertEqual(res["fileCacheDroppedBytes"], 37 * GIB)
        self.assertEqual(res["releasedBytes"], 37 * GIB)
        self.assertEqual(res["strictFreeDeltaBytes"], (int(37.0 * GIB) // PAGE) * PAGE)
        self.assertFalse(res["nothingToRelease"])
        self.assertEqual(res["programs"], [])
        self.assertTrue(res["receipt"].endswith(".jsonl"))
        R = self.r
        rows = [json.loads(x) for x in (pathlib.Path(R.home) / "receipts" / res["receipt"]).read_text().splitlines()]
        self.assertEqual([x["tag"] for x in rows if x["type"] == "vm"], ["run_before", "run_after"])
        ev = [a for a in fake.calls if "fbr_evict" in a[0]][0]
        # R5 default goal "h3": the gap on strict free to the 36.22 GiB need, plus 2 GiB - not the whole 40 GiB pool
        need = 2373718 * 16384
        want = need - (int(0.85 * GIB) // PAGE) * PAGE + 2 * GIB
        self.assertEqual(ev[ev.index("--budget-gib") + 1], f"{want / GIB:.17g}")
        self.assertEqual(res["goal"], "h3")
        self.assertEqual(res["admissionBefore"]["verdict"], "READY_AFTER_RECLAIM")
        self.assertIn(res["admissionAfter"]["verdict"], ("READY_NOW", "READY_KERNEL_DROPS_CACHE"))

    def test_goal_all_drops_the_whole_clean_pool(self):
        fake = Fake(census())
        code, res = self.make(fake).run_all({"confirm": RUN_CONFIRM, "goal": "all"}, idle_factory=quick_idle)
        self.assertEqual(code, 200, res)
        ev = [a for a in fake.calls if "fbr_evict" in a[0]][0]
        self.assertEqual(ev[ev.index("--budget-gib") + 1], f"{40 * GIB / GIB:.17g}")
        self.assertEqual(self.make(Fake(census())).run_all({"confirm": RUN_CONFIRM, "goal": "x"})[0], 400)

    def test_goal_h3_already_met_drops_nothing(self):
        fake = Fake(census(strict_gib=50))
        code, res = self.make(fake).run_all({"confirm": RUN_CONFIRM}, idle_factory=quick_idle)
        self.assertEqual(code, 200, res)
        self.assertEqual(res["fileCache"]["stop"], "NOT_NEEDED_FOR_GOAL")
        self.assertFalse(any("fbr_evict" in a[0] for a in fake.calls))

    def test_census_looks_beyond_movies_and_learns(self):
        """R5: the H3 text encoder sat in ~/ComfyUI-Shared, outside ~/Movies: the census now also gets learned files,
        Spotlight's large files, model folders and a time-limited home walk with ~/Library left out."""
        fake = Fake(census())
        R = self.make(fake)
        R.plan()
        args = [a for a in fake.calls if "fbr_census" in a[0]][-1]
        self.assertIn("--walk-budget-s", args)
        import os
        home = os.path.realpath(os.path.expanduser("~"))
        scans = [args[i + 1] for i, a in enumerate(args) if a == "--scan"]
        self.assertNotIn(home, [os.path.realpath(x) for x in scans])   # no home walk by default (vnode recycling)
        skips = [args[i + 1] for i, a in enumerate(args) if a == "--skip-prefix"]
        self.assertTrue(any(x.endswith("/Library/") for x in skips), skips)
        self.assertTrue(any(a[0] == "/usr/bin/mdfind" for a in fake.calls))
        learned = json.loads((pathlib.Path(R.home) / "learned.json").read_text())["files"]
        self.assertIn("/Users/u/models/qwen.gguf", learned)          # seen in use by Strata
        self.assertIn("/Users/u/Downloads/a.mov", learned)           # cached and unused
        R.plan()
        args = [a for a in fake.calls if "fbr_census" in a[0]][-1]
        named = pathlib.Path(args[args.index("--files-from") + 1]).read_text().splitlines()
        self.assertIn("/Users/u/models/qwen.gguf", named)

    def test_files_beside_strata_model_are_protected(self):
        rows = census().splitlines()
        extra = json.loads(rows[1])
        extra.update(path="/Users/u/models/mmproj-BF16.gguf", ino=4242, users=[], mapped=0, resident_bytes=GIB, size=GIB)
        other = dict(extra, path="/Users/u/other/second-quant.gguf", ino=4343)
        rows.insert(2, json.dumps(other))
        out = "\n".join(rows[:2] + [json.dumps(extra)] + rows[2:]) + "\n"
        fake = Fake(out)
        code, plan = self.make(fake).plan()
        self.assertEqual(code, 200, plan)
        self.assertEqual(plan["candidateBytes"], 40 * GIB)    # the 1 GiB vision projector beside the model is kept
        tsv = (pathlib.Path(self.r.home) / "last" / "plan.tsv").read_text()
        self.assertNotIn("mmproj", tsv)
        self.assertNotIn("second-quant", tsv)

    def test_admission_endpoint_is_read_only(self):
        fake = Fake(census())
        R = self.make(fake)
        code, a = R.admission_now({})
        self.assertEqual(code, 200, a)
        self.assertFalse(a["censusTaken"])
        code, a = R.admission_now({"census": True})
        self.assertEqual(code, 200, a)
        self.assertTrue(a["censusTaken"])
        self.assertEqual(a["reclaimCandidateBytes"], int(40 * GIB))
        self.assertFalse(any("fbr_evict" in c[0] for c in fake.calls))
        self.assertEqual(MacFileBackedReclaim(home=tempfile.mkdtemp(), run=fake, platform="linux").admission_now({})[0], 404)

    def test_nothing_safe_reports_zero(self):
        empty = json.dumps({"type": "vm", "tag": "census_start", "ok": 1, "page": PAGE,
                            "strict_free_pages": 1000, "pressure": 1}) + "\n"
        fake = Fake(empty)
        code, res = self.make(fake).run_all({"confirm": RUN_CONFIRM}, idle_factory=quick_idle)
        self.assertEqual(code, 200, res)
        self.assertTrue(res["nothingToRelease"])
        self.assertEqual(res["releasedBytes"], 0)
        self.assertEqual(res["strictFreeDeltaBytes"], 0)
        self.assertFalse(any("fbr_evict" in a[0] for a in fake.calls))

    def test_pressure_not_normal_skips_file_cache(self):
        fake = Fake(census(), pressure=2)
        code, res = self.make(fake).run_all({"confirm": RUN_CONFIRM}, idle_factory=quick_idle)
        self.assertEqual(code, 200, res)
        self.assertEqual(res["fileCache"]["stop"], "SKIPPED_PRESSURE_NOT_NORMAL")
        self.assertFalse(any("fbr_evict" in a[0] or "fbr_census" in a[0] for a in fake.calls))

    def test_needs_confirm_and_macos(self):
        self.assertEqual(self.make(Fake(census())).run_all({"confirm": "yes"})[0], 400)
        linux = MacFileBackedReclaim(home=tempfile.mkdtemp(), run=Fake(census()), platform="linux")
        self.assertEqual(linux.run_all({"confirm": RUN_CONFIRM})[0], 404)

    def test_caller_identity(self):
        self.assertTrue(caller_allowed("203.0.113.9", True))
        for ok in ("127.0.0.1", "::1", "100.101.102.103", "fd7a:115c:a1e0::5", "::ffff:127.0.0.1"):
            self.assertTrue(caller_allowed(ok, False), ok)
        for bad in ("192.168.1.20", "10.0.0.5", "203.0.113.9", "", "not-an-ip", "100.128.0.1"):
            self.assertFalse(caller_allowed(bad, False), bad)


if __name__ == "__main__":
    unittest.main()


class Route(unittest.TestCase):
    """The two POST routes in the running server (mock engine): JSON from Strata's own page only."""

    def setUp(self):
        import contextlib, io, http.client  # noqa: E401
        from serve.frontend import ChatTemplate
        from serve.server import ByteTokenizer, MockEngine, Service, serve
        root = pathlib.Path(__file__).resolve().parents[1]
        tok = ByteTokenizer()
        svc = Service(MockEngine(tok, "ok", max_context=4096), tok, ChatTemplate(root / "serve/chat_template.jinja"))
        self.svc = svc
        self.httpd = serve(svc, port=0)
        self.port = self.httpd.server_address[1]
        self.http, self.io, self.ctx = http.client, io, contextlib

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def post(self, path, body, headers):
        c = self.http.HTTPConnection("127.0.0.1", self.port, timeout=30)
        try:
            with self.ctx.redirect_stdout(self.io.StringIO()):
                c.request("POST", path, body=body, headers=headers)
                r = c.getresponse()
                return r.status, json.loads(r.read() or b"{}")
        finally:
            c.close()

    def test_json_own_page_and_platform(self):
        from unittest import mock
        import serve.server_parts.mac_filebacked_reclaim as M
        self.assertEqual(self.post("/mac-memory/reclaim/plan", b"{}", {"Content-Type": "text/plain"})[0], 415)
        self.assertEqual(self.post("/mac-memory/reclaim/plan", b"{}", {"Content-Type": "application/json",
                                                                       "Origin": "http://evil.example.com"})[0], 403)
        self.assertEqual(self.post("/mac-memory/reclaim", b"{", {"Content-Type": "application/json"})[0], 400)
        fake = MacFileBackedReclaim(home=tempfile.mkdtemp(), run=Fake(census()), platform="darwin")
        with mock.patch.object(M, "mac_filebacked_reclaim", fake):
            code, plan = self.post("/mac-memory/reclaim/plan", b"{}", {"Content-Type": "application/json"})
            self.assertEqual(code, 200, plan)
            code, res = self.post("/mac-memory/reclaim", json.dumps(
                {"planId": plan["planId"], "budgetBytes": GIB, "confirm": "RECLAIM_CLEAN_UNUSED_FILE_CACHE"}).encode(),
                {"Content-Type": "application/json"})
            self.assertEqual(code, 200, res)
            code, res = self.post("/mac-memory/reclaim/run", json.dumps({"confirm": "no"}).encode(),
                                  {"Content-Type": "application/json"})
            self.assertEqual(code, 400, res)
            code, res = self.post("/mac-memory/reclaim/finalize", json.dumps({"receipt": "../etc.jsonl"}).encode(),
                                  {"Content-Type": "application/json"})
            self.assertEqual(code, 400, res)                    # R2: only a run receipt's own name
            code, res = self.post("/mac-memory/admission", b"{}", {"Content-Type": "application/json"})
            self.assertEqual(code, 200, res)
            self.assertIn("verdict", res)
        linux = MacFileBackedReclaim(home=tempfile.mkdtemp(), run=Fake(census()), platform="linux")
        with mock.patch.object(M, "mac_filebacked_reclaim", linux):
            self.assertEqual(self.post("/mac-memory/reclaim/plan", b"{}", {"Content-Type": "application/json"})[0], 404)

    def test_nano_monitor_memory_opt_in_is_authorized_and_aggregate_only(self):
        from unittest import mock
        import serve.server_parts.mac_memory_ledger as M
        sample = {"status": "MEASURED", "totalBytes": 128 * GIB, "strictFreeBytes": 32 * GIB}
        self.svc.api_key = "isolated-monitor-key"
        def get(path, key=None):
            c = self.http.HTTPConnection("127.0.0.1", self.port, timeout=30)
            try:
                c.request("GET", path, headers={"Authorization": "Bearer " + key} if key else {})
                r = c.getresponse()
                return r.status, json.loads(r.read())
            finally:
                c.close()
        with mock.patch.object(M, "mac_memory_ledger", return_value=sample) as ledger, \
                mock.patch.object(self.svc, "metrics", side_effect=lambda **kw: {"live": {}, "engine": {}, "requests": []}):
            code, _ = get("/metrics?memory_ledger=1")
            self.assertEqual(code, 401)
            code, plain = get("/metrics", "isolated-monitor-key")
            self.assertEqual(code, 200)
            self.assertNotIn("memoryLedger", plain)
            code, extra = get("/metrics?memory_ledger=1&memory_ledger=1", "isolated-monitor-key")
            self.assertEqual(code, 200)
            self.assertNotIn("memoryLedger", extra)
            ledger.assert_not_called()
            code, data = get("/metrics?requests=all&memory_ledger=1", "isolated-monitor-key")
            self.assertEqual(code, 200)
            self.assertEqual(data["memoryLedger"], sample)
            self.assertEqual(set(data["memoryLedger"]), {"status", "totalBytes", "strictFreeBytes"})
            ledger.assert_called_once_with()
            # A current-start native allocation receipt must stay distinct from physical bins.
            from serve.server_parts.nano_weight_receipt import parse_weight_receipt
            receipt = parse_weight_receipt("[metal] weight-map main=shared-ro bytes=40598237632\nnative_multi_ready_gate actual=63432654848 reserve_including_vision=10737418240 limit=91268055040 allowed=1\n")
            self.svc.engine.nano_weight_receipt = receipt
            code, data = get("/metrics?memory_ledger=1", "isolated-monitor-key")
            self.assertEqual(code, 200)
            self.assertEqual(data["memoryLedger"]["nativeWeightReceipt"], receipt)
            self.assertIsNone(data["memoryLedger"]["nativeWeightReceipt"]["weightDuplicatePhysicalBytes"])
            self.assertNotIn("nativeWeightReceipt", sample)

    def test_nano_reclaim_does_not_dispatch_without_api_key_or_allowed_caller(self):
        from unittest import mock
        import serve.server_parts.mac_filebacked_reclaim as M
        self.svc.api_key = "isolated-monitor-key"
        headers = {"Content-Type": "application/json"}
        with mock.patch.object(M, "mac_filebacked_reclaim", mock.Mock()) as reclaim:
            self.assertEqual(self.post("/mac-memory/reclaim/run", b"{}", headers)[0], 401)
            with mock.patch.object(M, "caller_allowed", return_value=False):
                self.assertEqual(self.post("/mac-memory/reclaim/run", b"{}", {**headers,
                    "Authorization": "Bearer isolated-monitor-key"})[0], 401)
            reclaim.run_all.assert_not_called()

class RequestBudgetReceiptTest(unittest.TestCase):
    def test_page_span_status(self):
        from serve.server_parts.mac_filebacked_reclaim import request_budget_status
        b = 4 * GIB
        self.assertEqual(request_budget_status(b, b, [{"requested_bytes": b}]), "PASS")
        self.assertEqual(request_budget_status(b, b+PAGE, [{"requested_bytes": b+PAGE}]), "FAIL")
        self.assertEqual(request_budget_status(b, b, [{"requested_bytes": b-PAGE}]), "FAIL")
        self.assertEqual(request_budget_status(b, None, [{"freed_bytes": b}]), "NOT_VERIFIED")
        self.assertEqual(request_budget_status(b, b, [{"freed_bytes": b}]), "NOT_VERIFIED")
        self.assertEqual(request_budget_status(b, 0, [{"requested_bytes": 0}]), "PASS")
        self.assertEqual(request_budget_status(b, True, []), "NOT_VERIFIED")
