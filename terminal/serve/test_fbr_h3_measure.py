"""R5: the before/during/after measurement tool runs end to end against a fake Strata and a fake fbr_procs."""
import http.server
import json
import os
import pathlib
import stat
import sys
import tempfile
import threading
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / "fbr"))
import fbr_h3_measure as M  # noqa: E402

PAGE = 16384


class Fake(http.server.BaseHTTPRequestHandler):
    seen = []

    def log_message(self, *a):
        pass

    def _j(self, obj, code=200):
        raw = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        Fake.seen.append(("GET", self.path))
        self._j([{"id": 0, "is_processing": False}] if self.path == "/slots" else {"status": "ok"})

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(n) or b"{}")
        Fake.seen.append(("POST", self.path, body))
        if self.path == "/mac-memory/admission":
            self._j({"verdict": "READY_AFTER_RECLAIM", "needBytes": 1})
        elif self.path == "/mac-memory/reclaim/run":
            self._j({"releasedBytes": 5, "fileCache": {"stop": "BUDGET_REACHED"}, "admissionAfter": {"verdict": "READY_NOW"}})
        else:
            self._j({"choices": []})


class MeasureTest(unittest.TestCase):
    def test_end_to_end(self):
        d = pathlib.Path(tempfile.mkdtemp())
        procs = d / "bin" / "fbr_procs-0123"
        procs.parent.mkdir()
        vm = {"type": "vm", "ok": 1, "page": PAGE, "strict_free_pages": 1000, "speculative_pages": 5,
              "file_backed_pages": 7, "wired_pages": 3, "swapouts": 9, "pressure": 1}
        pr = {"type": "proc", "pid": 1, "ppid": 0, "comm": "strata-native", "path": "/x/strata-native",
              "footprint_bytes": 2 << 30, "wired_bytes": 1 << 30}
        procs.write_text("#!/bin/sh\ncat <<'X'\n" + json.dumps(vm) + "\n" + json.dumps(pr) + "\nX\n")
        procs.chmod(procs.stat().st_mode | stat.S_IEXEC)
        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Fake)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            out = d / "out"
            rc = M.main(["--out", str(out), "--fbr-bin", str(procs.parent), "--strata", f"http://127.0.0.1:{srv.server_port}",
                         "--job", "echo done; exit 0", "--reclaim-before", "--reclaim-after", "--reclaim-goal", "all",
                         "--chat-probe", "--pre-s", "0.3", "--post-s", "0.3", "--interval", "0.1"])
        finally:
            srv.shutdown()
        self.assertEqual(rc, 0)
        s = json.loads((out / "summary.json").read_text())
        self.assertEqual(s["job"]["rc"], 0)
        self.assertEqual(s["job"]["memory_words"], [])
        self.assertIn("pre", s["phases"])
        self.assertAlmostEqual(s["phases"]["pre"]["strata_fp"]["max"], 2.0)
        kinds = [e["kind"] for e in s["events"]]
        self.assertEqual(kinds.count("reclaim"), 2)
        self.assertIn("chat_probe", kinds)
        runs = [x for x in Fake.seen if x[0] == "POST" and x[1] == "/mac-memory/reclaim/run"]
        self.assertTrue(all(x[2]["goal"] == "all" for x in runs))


if __name__ == "__main__":
    unittest.main()
