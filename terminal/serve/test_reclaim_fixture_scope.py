"""Offline fixture-only acceptance scope, no file invalidation or live model."""
import json
import pathlib
import tempfile
import unittest
from unittest import mock
from serve.server_parts import mac_filebacked_reclaim as M
from serve.test_mac_filebacked_reclaim import census, quick_idle
from serve.test_reclaim_verdict import FullFake

SCOPE = {"path": "/Users/u/Movies/strata-r2-fixture-abcdefgh/r2-fixture-4g.bin", "dev": 1, "ino": 999,
         "size": 4*M.GIB, "mtime_ns": 7}

def fixture(**changes):
    return {**SCOPE, "type": "file", "atime": 1000, "resident_bytes": 4*M.GIB,
            "modified_bytes": 0, "users": [], "mapped": 0, "write_open": 0, **changes}

class ScopeTest(unittest.TestCase):
    def setup_case(self, rows):
        class Capture(FullFake):
            def __call__(self, args, **kw):
                if "fbr_evict" in args[0]:
                    self.calls.append(args)
                    self.plan_text = pathlib.Path(args[args.index("--plan")+1]).read_text()
                    # Mock failure deliberately: no native action, even in this offline test.
                    return type("R", (), {"returncode": 3, "stdout": "", "stderr": "offline test"})()
                return super().__call__(args, **kw)
        data = census() + "\n".join(json.dumps(row) for row in rows) + "\n"
        self.fake = Capture(data)
        self.r = M.MacFileBackedReclaim(home=tempfile.mkdtemp(), run=self.fake, platform="darwin")
        self.r._acceptance_only = True
    def run_scoped(self, rows):
        self.setup_case(rows)
        with mock.patch.object(M,"acceptance_fixture",return_value=SCOPE):
            return self.r.run_all({"confirm": M.RUN_CONFIRM,"goal":"all","budgetBytes":4*M.GIB,"releasePrograms": False},idle_factory=quick_idle)
    def test_older_other_file_never_passed_to_native_evict(self):
        self.run_scoped([fixture()])
        plan = self.fake.plan_text.splitlines()
        self.assertEqual(len(plan),2)
        self.assertEqual(plan[1].split("\t")[-1],SCOPE["path"])
        self.assertNotIn("a.mov",self.fake.plan_text)
    def test_missing_dirty_mapped_or_replaced_fixture_never_evicts_other(self):
        for rows in ([], [fixture(modified_bytes=16384)], [fixture(mapped=1)], [fixture(ino=998)], [fixture(),fixture()]):
            with self.subTest(rows=rows):
                self.run_scoped(rows)
                self.assertFalse(any("fbr_evict" in a[0] for a in self.fake.calls))
    def test_reject_wrong_budget_and_program_control(self):
        self.setup_case([fixture()])
        for body in ({"goal":"h3"},{"goal":"all","budgetBytes":4*M.GIB}, {"goal":"all","budgetBytes":M.GIB,"releasePrograms":False}):
            code,_=self.r.run_all({"confirm":M.RUN_CONFIRM,**body},idle_factory=quick_idle)
            self.assertEqual(code,409)
        self.assertEqual(self.fake.calls,[])
    def test_plan_tamper_rejected_before_native_tool(self):
        self.setup_case([fixture()])
        p=self.r.home/"test.tsv";p.write_text("# plan\n1\t999\t4294967296\t7\t4294967296\t/Users/u/not-fixture\n")
        with mock.patch.object(M,"acceptance_fixture",return_value=SCOPE):
            self.assertEqual(self.r._evict_locked({"tsv":str(p)},4*M.GIB,"test")[0],409)
        self.assertEqual(self.fake.calls,[])
    def test_invalid_manifest_fails_closed(self):
        self.setup_case([fixture()])
        result=self.r.run_all({"confirm":M.RUN_CONFIRM,"goal":"all","budgetBytes":4*M.GIB,"releasePrograms":False},idle_factory=quick_idle)
        self.assertNotEqual(result[0],200)
        self.assertFalse(any("fbr_evict" in a[0] for a in self.fake.calls))
