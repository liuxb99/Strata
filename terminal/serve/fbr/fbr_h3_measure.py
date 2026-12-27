#!/usr/bin/env python3
"""fbr_h3_measure.py — R5 acceptance of the Monitor's Reclaim beside a resident Strata (macOS, run on the Mac).

Measures memory before, during and after one GPU job (an H3 run), with the Monitor's own endpoints:
  pre        --pre-s of samples; POST /mac-memory/admission (with a census); optionally the Metal allocation probe
  reclaim    optionally the formal Reclaim (POST /mac-memory/reclaim/run, goal h3), then admission + probe again
  during     the job (--job, a shell command run as given), sampled every --interval s until it exits
  post       --post-s of samples; optionally Reclaim again, admission and the probe; then --post-s more
Every sample: the VM counters (fbr_procs), Strata's and the job's process footprint and wired bytes, and the time of
GET /health.  With --chat-probe, one 8-token chat request per phase (only when Strata says no slot is busy) times what
a user of Strata would see.  Writes samples.jsonl, events.jsonl and summary.json into --out.

Nothing here is run by the server; it is a tool for a person (or their agent) at the Mac.  It never sends a signal and
never stops Strata.  The job and the probe really use memory: run it when that is wanted.
Usage:
  python3 -I fbr_h3_measure.py --out DIR --fbr-bin DIR [--strata http://127.0.0.1:8080] [--job 'sh run.sh']
         [--reclaim-before] [--reclaim-after] [--reclaim-goal h3|all] [--alloc-probe-gib 24] [--chat-probe]
         [--model NAME]
         [--pre-s 30] [--post-s 60] [--interval 1]
"""
import argparse
import glob
import json
import os
import statistics
import subprocess
import sys
import time
import urllib.request

GIB = 1 << 30
OOM_WORDS = ("out of memory", "failed to allocate", "allocation failed", "insufficient memory", "not enough memory",
             "strict free", "memory guard", "kIOGPUCommandBufferCallbackErrorOutOfMemory")


def newest(fbr_bin, name):
    c = sorted(glob.glob(os.path.join(fbr_bin, name + "-*")), key=os.path.getmtime)
    c = [x for x in c if not x.endswith(".tmp")]
    return c[-1] if c else None


class Probe:
    def __init__(self, a):
        self.a = a
        self.procs_bin = newest(a.fbr_bin, "fbr_procs")
        self.alloc_bin = a.alloc_bin or newest(a.fbr_bin, "fbr_alloc_probe")
        if not self.procs_bin:
            sys.exit("no fbr_procs binary under --fbr-bin (open the Monitor's Reclaim once, or build it)")
        os.makedirs(a.out, exist_ok=True)
        self.samples = open(os.path.join(a.out, "samples.jsonl"), "a", encoding="utf-8")
        self.events = open(os.path.join(a.out, "events.jsonl"), "a", encoding="utf-8")
        self.job_pid = None
        self.t0 = time.time()

    # ---- http --------------------------------------------------------------------------------------------------
    def http(self, method, path, body=None, timeout=180):
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(self.a.strata + path, data=data, method=method,
                                     headers={"Content-Type": "application/json"})
        t = time.monotonic()
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                raw = r.read(1 << 22)
                code = r.status
        except urllib.error.HTTPError as e:
            raw, code = e.read(1 << 20), e.code
        except (OSError, ValueError) as e:
            return None, {"error": str(e)}, time.monotonic() - t
        try:
            obj = json.loads(raw.decode() or "null")
        except ValueError:
            obj = None
        return code, obj, time.monotonic() - t

    def event(self, phase, kind, **kw):
        row = {"t": round(time.time() - self.t0, 2), "phase": phase, "kind": kind, **kw}
        self.events.write(json.dumps(row, ensure_ascii=False) + "\n")
        self.events.flush()
        print(json.dumps(row, ensure_ascii=False)[:600], flush=True)
        return row

    # ---- one sample --------------------------------------------------------------------------------------------
    def sample(self, phase):
        r = subprocess.run([self.procs_bin], capture_output=True, text=True, timeout=30)
        vm, procs = None, []
        for line in r.stdout.splitlines():
            try:
                x = json.loads(line)
            except ValueError:
                continue
            if x.get("type") == "vm":
                vm = x
            elif x.get("type") == "proc":
                procs.append(x)
        by = {p["pid"]: p for p in procs}

        def tree(root):
            out, todo = [], [root]
            while todo:
                q = todo.pop()
                if q in by:
                    out.append(by[q])
                    todo += [p["pid"] for p in procs if p.get("ppid") == q]
            return out
        strata = [p for p in procs if "strata" in ((p.get("comm") or "") + os.path.basename(p.get("path") or "")).lower()]
        job = tree(self.job_pid) if self.job_pid else []
        _, _, hs = self.http("GET", "/health", timeout=10)
        pg = (vm or {}).get("page", 16384)
        g = lambda k: None if not vm or vm.get(k) is None else vm[k] * pg / GIB
        row = {"t": round(time.time() - self.t0, 2), "phase": phase,
               "free": g("strict_free_pages"), "spec": g("speculative_pages"), "purg": g("purgeable_pages"),
               "file": g("file_backed_pages"), "anon": g("anonymous_pages"), "wired": g("wired_pages"),
               "comp": g("compressor_pages"), "inactive": g("inactive_pages"),
               "swapouts": (vm or {}).get("swapouts"), "pressure": (vm or {}).get("pressure"),
               "strata_fp": sum(p.get("footprint_bytes", 0) for p in strata) / GIB,
               "strata_wired": sum(p.get("wired_bytes", 0) for p in strata) / GIB,
               "job_fp": sum(p.get("footprint_bytes", 0) for p in job) / GIB if job else None,
               "health_s": round(hs, 4)}
        self.samples.write(json.dumps(row) + "\n")
        self.samples.flush()
        return row

    def run_for(self, phase, seconds):
        end = time.monotonic() + seconds
        rows = []
        while time.monotonic() < end:
            t = time.monotonic()
            rows.append(self.sample(phase))
            time.sleep(max(0.0, self.a.interval - (time.monotonic() - t)))
        return rows

    # ---- actions -----------------------------------------------------------------------------------------------
    def admission(self, phase):
        code, obj, s = self.http("POST", "/mac-memory/admission", {"census": True})
        keep = {k: obj.get(k) for k in ("verdict", "needBytes", "strictFreeBytes", "nowBytes", "kernelDropsBytes",
                                         "reclaimCandidateBytes", "afterReclaimBytes", "reclaimBudgetBytes",
                                         "shortBytes", "strataWiredBytes")} if isinstance(obj, dict) else obj
        return self.event(phase, "admission", code=code, seconds=round(s, 2), admission=keep)

    def reclaim(self, phase):
        code, obj, s = self.http("POST", "/mac-memory/reclaim/run",
                                 {"confirm": "RECLAIM_IDLE_AI_AND_CLEAN_FILE_CACHE", "goal": self.a.reclaim_goal},
                                 timeout=400)
        keep = {k: obj.get(k) for k in ("releasedBytes", "fileCacheDroppedBytes", "programsReleasedBytes",
                                         "strictFreeBeforeBytes", "strictFreeAfterBytes", "elapsedS", "swapoutsDelta",
                                         "receipt")} if isinstance(obj, dict) else obj
        if isinstance(obj, dict):
            keep["fileCacheStop"] = (obj.get("fileCache") or {}).get("stop")
            keep["verdictAfter"] = (obj.get("admissionAfter") or {}).get("verdict")
        return self.event(phase, "reclaim", code=code, seconds=round(s, 2), result=keep)

    def alloc_probe(self, phase):
        if not self.a.alloc_probe_gib or not self.alloc_bin:
            return None
        r = subprocess.run([self.alloc_bin, "--target-gib", str(self.a.alloc_probe_gib), "--step-gib", "1",
                            "--keep-free-gib", str(self.a.keep_free_gib), "--tag", phase],
                           capture_output=True, text=True, timeout=600)
        end = next((json.loads(x) for x in r.stdout.splitlines() if '"alloc_end"' in x), None)
        steps = [json.loads(x)["ms"] for x in r.stdout.splitlines() if '"alloc_step"' in x]
        return self.event(phase, "alloc_probe", rc=r.returncode, end=end,
                          step_ms_median=statistics.median(steps) if steps else None)

    def chat(self, phase):
        if not self.a.chat_probe:
            return None
        code, slots, _ = self.http("GET", "/slots", timeout=10)
        busy = sum(1 for s in slots if isinstance(s, dict) and (s.get("is_processing") or s.get("busy"))) \
            if isinstance(slots, list) else None
        if busy:
            return self.event(phase, "chat_probe", skipped="a slot is busy", busy=busy)
        body = {"messages": [{"role": "user", "content": "Reply with the word ok."}], "max_tokens": 8, "stream": False}
        if self.a.model:
            body["model"] = self.a.model
        code, obj, s = self.http("POST", "/v1/chat/completions", body, timeout=120)
        return self.event(phase, "chat_probe", code=code, seconds=round(s, 3), busy=busy)

    def job(self):
        if not self.a.job:
            return self.event("during", "job", skipped="no --job")
        log = open(os.path.join(self.a.out, "job.log"), "w", encoding="utf-8")
        t = time.monotonic()
        p = subprocess.Popen(self.a.job, shell=True, stdout=log, stderr=subprocess.STDOUT)
        self.job_pid = p.pid
        rows = []
        mid_chat_done = False
        while p.poll() is None:
            ts = time.monotonic()
            rows.append(self.sample("during"))
            if not mid_chat_done and time.monotonic() - t > 5:
                self.chat("during")
                mid_chat_done = True
            time.sleep(max(0.0, self.a.interval - (time.monotonic() - ts)))
        log.close()
        text = open(os.path.join(self.a.out, "job.log"), encoding="utf-8", errors="replace").read()
        hits = [w for w in OOM_WORDS if w.lower() in text.lower()]
        peak = max((r["job_fp"] or 0 for r in rows), default=0)
        self.job_pid = None
        return self.event("during", "job", rc=p.returncode, seconds=round(time.monotonic() - t, 1),
                          job_peak_footprint_gib=round(peak, 2), memory_words=hits)


def stats(rows, key):
    v = [r[key] for r in rows if isinstance(r.get(key), (int, float))]
    if not v:
        return None
    v.sort()
    return {"min": round(v[0], 3), "median": round(statistics.median(v), 3), "max": round(v[-1], 3),
            "p95": round(v[min(len(v) - 1, int(0.95 * len(v)))], 4)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--fbr-bin", default=os.path.expanduser("~/Library/Application Support/Strata/fbr/bin"))
    ap.add_argument("--alloc-bin", default=None)
    ap.add_argument("--strata", default="http://127.0.0.1:8080")
    ap.add_argument("--job", default=None)
    ap.add_argument("--model", default=None)
    ap.add_argument("--reclaim-before", action="store_true")
    ap.add_argument("--reclaim-after", action="store_true")
    ap.add_argument("--reclaim-goal", choices=("h3", "all"), default="h3")
    ap.add_argument("--alloc-probe-gib", type=float, default=0)
    ap.add_argument("--keep-free-gib", type=float, default=8)
    ap.add_argument("--chat-probe", action="store_true")
    ap.add_argument("--pre-s", type=float, default=30)
    ap.add_argument("--post-s", type=float, default=60)
    ap.add_argument("--interval", type=float, default=1.0)
    a = ap.parse_args(argv)
    P = Probe(a)
    rows = {}
    rows["pre"] = P.run_for("pre", a.pre_s)
    P.chat("pre")
    P.admission("pre")
    P.alloc_probe("pre")
    if a.reclaim_before:
        P.reclaim("pre_reclaim")
        rows["pre_reclaim"] = P.run_for("pre_reclaim", min(10.0, max(a.pre_s, 0.5)))
        P.admission("pre_reclaim")
        P.alloc_probe("pre_reclaim")
    job = P.job()
    rows["post"] = P.run_for("post", a.post_s)
    P.chat("post")
    P.admission("post")
    if a.reclaim_after:
        P.reclaim("post_reclaim")
        rows["post_reclaim"] = P.run_for("post_reclaim", min(a.post_s, 30))
        P.admission("post_reclaim")
        P.alloc_probe("post_reclaim")
        P.chat("post_reclaim")
    during = [json.loads(x) for x in open(os.path.join(a.out, "samples.jsonl")) if '"during"' in x]
    rows["during"] = during
    summary = {"job": job, "phases": {}}
    for ph, rs in rows.items():
        if not rs:
            continue
        summary["phases"][ph] = {k: stats(rs, k) for k in ("free", "spec", "file", "wired", "comp", "strata_fp",
                                                           "strata_wired", "job_fp", "health_s")}
        sw = [r["swapouts"] for r in rs if isinstance(r.get("swapouts"), int)]
        summary["phases"][ph]["swapouts_delta"] = (sw[-1] - sw[0]) if len(sw) > 1 else 0
        summary["phases"][ph]["pressure_max"] = max((r["pressure"] or 0 for r in rs), default=None)
        summary["phases"][ph]["samples"] = len(rs)
    summary["events"] = [json.loads(x) for x in open(os.path.join(a.out, "events.jsonl"))]
    json.dump(summary, open(os.path.join(a.out, "summary.json"), "w"), indent=1, ensure_ascii=False)
    print("summary:", os.path.join(a.out, "summary.json"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
