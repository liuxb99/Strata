import os
import pathlib
import subprocess
import sys
import tempfile
import time
import json
import signal
import unittest

from serve.server_parts import idle_ai_reclaim as M
from serve.server_parts.idle_ai_reclaim import IdleAiReclaim

UID = 501
MIB = 1 << 20


def proc(pid, comm, ppid=1, listen=(), cpu=0, fp=100 * MIB, incoming=0, path=None, args=None, wfiles=(), start=1000):
    return {"type": "proc", "pid": pid, "ppid": ppid, "uid": UID, "start_sec": start, "start_usec": 0, "status": 2,
            "comm": comm, "name": comm, "path": path or f"/usr/local/bin/{comm}", "args": list(args or [comm]),
            "cpu_ns": cpu, "resident_bytes": fp, "threads": 4, "footprint_bytes": fp, "have_footprint": 1,
            "have_cpu": 1, "listen": list(listen), "established": incoming, "incoming": incoming,
            "write_files_total": len(wfiles), "write_files": list(wfiles)}


class FailingLaunchctl:
    def __init__(self):
        self.calls = []

    def __call__(self, argv, **kw):
        self.calls.append(tuple(argv))

        class R:
            returncode, stdout, stderr = 1, "", "Could not connect"
        return R()


class World:
    """Two snapshots for the survey, then whatever the processes look like after a release."""

    def __init__(self, first, second, http=None):
        self.snaps = [first, second]
        self.alive = {p["pid"]: p for p in second}
        self.killed, self.http_calls = [], []
        self.http_answers = http or {}
        self.t = 0.0
        self.term_exits = True

    def snapshot(self):
        vm = {"type": "vm", "ok": 1, "page": 16384, "strict_free_pages": 1000, "pressure": 1, "swapouts": 0}
        if self.snaps:
            return vm, self.snaps.pop(0)
        return vm, list(self.alive.values())

    def kill(self, pid, sig):
        assert sig == signal.SIGTERM, "only SIGTERM is ever sent"
        self.killed.append(pid)
        if self.term_exits:
            for p in [q for q in self.alive.values() if q["pid"] == pid or q["ppid"] == pid]:
                del self.alive[p["pid"]]

    def http(self, method, port, path, body=None):
        self.http_calls.append((method, port, path, body))
        ans = self.http_answers.get((method, port, path))
        if isinstance(ans, Exception):
            raise ans
        return ans

    def sleep(self, s):
        self.t += s

    def clock(self):
        return self.t

    def run(self, argv, **kw):
        class R:
            returncode, stdout, stderr = 0, "PID\tStatus\tLabel\n", ""
        return R()

    def make(self):
        return IdleAiReclaim(self.snapshot, http=self.http, kill=self.kill, sleep=self.sleep, clock=self.clock,
                             run=self.run, uid=UID)


def both(ps):
    return [dict(p) for p in ps], [dict(p) for p in ps]


class SurveyTest(unittest.TestCase):
    def test_idle_legacy_h3_server_is_released_with_sigterm_and_footprint_counted(self):
        a, b = both([proc(10, "h3-server", listen=[7836], fp=20 << 30)])
        w = World(a, b)
        r = w.make()
        cands, skipped, _, _ = r.survey()
        self.assertEqual([c["profile"] for c in cands], ["h3-legacy-7836"], skipped)
        e = r.release(cands[0])
        self.assertEqual(w.killed, [10])
        self.assertEqual(e["action"], "SIGTERM")
        self.assertTrue(e["exited"])
        self.assertEqual(e["releasedBytes"], 20 << 30)

    def test_protected_programs_and_their_children_are_never_candidates(self):
        a, b = both([proc(5, "director-run"), proc(10, "h3-server", ppid=5, listen=[7836]),
                     proc(20, "strata-native", listen=[8080]), proc(21, "llama-server", ppid=20, listen=[9000]),
                     proc(30, "Parsec"), proc(31, "tailscaled"), proc(32, "hermes-gateway"), proc(33, "ChatGPT")])
        w = World(a, b, http={("GET", 9000, "/slots"): [{"is_processing": False}]})
        cands, skipped, _, _ = w.make().survey()
        self.assertEqual(cands, [])
        self.assertEqual({s["pid"]: s["reason"] for s in skipped},
                         {10: "protected program or started by one", 21: "protected program or started by one"})
        self.assertEqual(w.killed, [])

    def test_busy_or_connected_or_writing_programs_are_skipped(self):
        first = [proc(10, "h3-server", listen=[7836], cpu=0), proc(11, "gRPCServerCLI", listen=[7859], incoming=1),
                 proc(12, "llama-server", listen=[9001], wfiles=["/Users/u/out/result.png"])]
        second = [dict(first[0], cpu_ns=int(0.5e9)), dict(first[1]), dict(first[2])]
        w = World(first, second, http={("GET", 9001, "/slots"): [{"is_processing": False}]})
        cands, skipped, _, _ = w.make().survey()
        self.assertEqual(cands, [])
        reasons = {s["pid"]: s["reason"] for s in skipped}
        self.assertTrue(reasons[10].startswith("busy"))
        self.assertEqual(reasons[11], "a client is connected")
        self.assertEqual(reasons[12], "has a file open for writing")

    def test_log_files_open_for_writing_do_not_block(self):
        a, b = both([proc(12, "llama-server", listen=[9001], wfiles=["/Users/u/logs/server.txt", "/tmp/x.log"])])
        w = World(a, b, http={("GET", 9001, "/slots"): [{"is_processing": False}, {"is_processing": False}]})
        cands, skipped, _, _ = w.make().survey()
        self.assertEqual([c["pid"] for c in cands], [12], skipped)

    def test_status_api_busy_or_silent_means_skip(self):
        a, b = both([proc(12, "llama-server", listen=[9001]), proc(13, "llama-server", listen=[9002])])
        w = World(a, b, http={("GET", 9001, "/slots"): [{"is_processing": True}],
                              ("GET", 9002, "/slots"): OSError("refused")})
        cands, skipped, _, _ = w.make().survey()
        self.assertEqual(cands, [])
        reasons = {s["pid"]: s["reason"] for s in skipped}
        self.assertTrue(reasons[12].startswith("busy"))
        self.assertTrue(reasons[13].startswith("cannot confirm idle"))

    def test_gui_app_process_is_not_terminated(self):
        a, b = both([proc(11, "Draw Things", listen=[7859], path="/Applications/Draw Things.app/Contents/MacOS/Draw Things")])
        cands, skipped, _, _ = World(a, b).make().survey()
        self.assertEqual(cands, [])
        self.assertIn("app with windows", skipped[0]["reason"])

    def test_process_replaced_between_snapshots_is_skipped(self):
        first = [proc(10, "h3-server", listen=[7836], start=1000)]
        second = [proc(10, "h3-server", listen=[7836], start=2000)]
        cands, skipped, _, _ = World(first, second).make().survey()
        self.assertEqual(cands, [])
        self.assertEqual(skipped[0]["reason"], "process changed during the check")

    def test_program_that_ignores_sigterm_is_left_running_no_sigkill(self):
        a, b = both([proc(10, "h3-server", listen=[7836], fp=4 << 30)])
        w = World(a, b)
        w.term_exits = False
        r = w.make()
        cands, _, _, _ = r.survey()
        e = r.release(cands[0])
        self.assertEqual(e["action"], "SIGTERM_STILL_RUNNING")
        self.assertFalse(e["exited"])
        self.assertEqual(e["releasedBytes"], 0)
        self.assertEqual(w.killed, [10])

    def test_ollama_models_are_unloaded_through_its_api(self):
        a, b = both([proc(40, "ollama", listen=[11434], args=["ollama", "serve"], fp=200 * MIB),
                     proc(41, "ollama", ppid=40, listen=[50000], incoming=1, args=["ollama", "runner"], fp=12 << 30)])
        w = World(a, b, http={("GET", 11434, "/api/ps"): {"models": [{"name": "qwen3:32b"}, {"name": "bad name;rm"}]}})
        r = w.make()
        cands, skipped, _, _ = r.survey()
        self.assertEqual([c["profile"] for c in cands], ["ollama"], skipped)

        def unload(method, port, path, body=None):
            w.http_calls.append((method, port, path, body))
            if path == "/api/generate":
                w.alive.pop(41, None)
            return {}
        w.http = unload
        r.http = unload
        e = r.release(cands[0])
        self.assertEqual(e["action"], "UNLOADED")
        self.assertIn(("POST", 11434, "/api/generate", {"model": "qwen3:32b", "keep_alive": 0}), w.http_calls)
        self.assertFalse(any(c[3] and c[3].get("model") == "bad name;rm" for c in w.http_calls))
        self.assertEqual(e["releasedBytes"], 12 << 30)
        self.assertEqual(w.killed, [])

    def test_comfyui_busy_queue_is_skipped(self):
        a, b = both([proc(50, "python3.11", listen=[8188], args=["python3.11", "main.py"])])
        w = World(a, b, http={("GET", 8188, "/queue"): {"queue_running": [["x"]], "queue_pending": []}})
        cands, skipped, _, _ = w.make().survey()
        self.assertEqual(cands, [])
        self.assertTrue(skipped[0]["reason"].startswith("busy"))

    def test_unknown_programs_are_never_considered(self):
        a, b = both([proc(60, "node", listen=[3000]), proc(61, "python3", args=["python3", "train.py"])])
        cands, skipped, _, _ = World(a, b).make().survey()
        self.assertEqual((cands, skipped), ([], []))

    def test_launchd_job_is_left_alone(self):
        """launchd would restart a KeepAlive job after SIGTERM, and `launchctl bootout` lets launchd force-quit a job
        that outlives its exit timeout, so a launchd job is never released here."""
        a, b = both([proc(10, "h3-server", listen=[7836])])
        w = World(a, b)
        calls = []

        def run(argv, **kw):
            class R:
                returncode, stderr, stdout = 0, "", ""
            if argv[1] == "list":
                R.stdout = "PID\tStatus\tLabel\n10\t0\tcom.example.h3legacy\n"
            calls.append(tuple(argv))
            return R()
        r = IdleAiReclaim(w.snapshot, http=w.http, kill=w.kill, sleep=w.sleep, clock=w.clock, run=run, uid=UID)
        cands, _, _, _ = r.survey()
        e = r.release(cands[0])
        self.assertEqual(e["action"], "SKIPPED_LAUNCHD_JOB")
        self.assertEqual(e["launchdLabel"], "com.example.h3legacy")
        self.assertEqual(e["releasedBytes"], 0)
        self.assertEqual(w.killed, [])
        self.assertFalse(any(c[1] == "bootout" for c in calls))

    def test_launchctl_error_means_leave_it_alone(self):
        a, b = both([proc(10, "h3-server", listen=[7836])])
        w = World(a, b)
        lc = FailingLaunchctl()
        r = IdleAiReclaim(w.snapshot, http=w.http, kill=w.kill, sleep=w.sleep, clock=w.clock, run=lc, uid=UID)
        cands, _, _, _ = r.survey()
        e = r.release(cands[0])
        self.assertEqual(e["action"], "SKIPPED_LAUNCHD_JOB")
        self.assertEqual(w.killed, [])


@unittest.skipUnless(sys.platform == "darwin", "macOS only")
class CpuUnits(unittest.TestCase):
    def test_busy_process_is_measured_in_nanoseconds(self):
        """A one-core busy loop must read as about 100 % CPU (mach ticks read as ns gave 2.4 % on Apple silicon)."""
        src = pathlib.Path(__file__).resolve().parent / "fbr" / "fbr_procs.c"
        with tempfile.TemporaryDirectory() as d:
            exe = os.path.join(d, "fbr_procs")
            subprocess.run(["/usr/bin/clang", "-O2", "-o", exe, str(src)], check=True, capture_output=True)
            busy = subprocess.Popen([sys.executable, "-c", "while True: pass"])
            try:
                def cpu():
                    out = subprocess.run([exe], capture_output=True, text=True, check=True).stdout
                    return next(x["cpu_ns"] for x in map(json.loads, out.splitlines()) if x.get("pid") == busy.pid)
                time.sleep(0.5)
                t0, a = time.monotonic(), cpu()
                time.sleep(1.5)
                b, wall = cpu(), time.monotonic() - t0
            finally:
                busy.terminate()
                busy.wait()
        self.assertGreater((b - a) / 1e9 / wall, 0.3)
        self.assertLess((b - a) / 1e9 / wall, 1.5)


if __name__ == "__main__":
    unittest.main()
