"""Release memory held by known AI programs that are idle (Darwin only). Part of the Monitor's Reclaim button.

Only the programs in PROFILES are ever considered; any other process is left alone. A program is released only when
every check below holds on two snapshots taken IDLE_WINDOW_S apart (serve/fbr/fbr_procs.c, read-only):
  I1  not protected: its name, path or first arguments do not name a protected program (Strata, ChatGPT, Hermes
      Gateway, Parsec, Tailscale, RDC/DirectWork, Director, Muse), it does not listen on Strata's port, and no
      ancestor is protected (so work that Director or Strata started is never touched);
  I2  no client connected: no established connection on any port it listens on, in either snapshot, and, where the
      program has a status API, that API says nothing is running or queued;
  I3  quiet: the process and all its children used at most IDLE_CPU_FRACTION of one core between the snapshots;
  I4  nothing being written: no regular file open for writing other than a log (programs that are terminated);
  I5  same process: pid, start time and path unchanged from the first snapshot to the moment of release.
Anything that cannot be confirmed is skipped and reported with the reason.

Release methods, fixed per profile (nothing else can be run):
  "unload"   the program's own loopback API frees its models (Ollama keep_alive 0, ComfyUI /free); the process stays.
  "sigterm"  SIGTERM, then wait up to TERM_WAIT_S. Never SIGKILL: a program that does not exit is reported and left.
             A launchd job with KeepAlive would be restarted by launchd, so for those `launchctl bootout` of that one
             job is used instead and the plist path is kept in the receipt so it can be loaded again.
The amount reported per program is its physical footprint (process and children) before minus after, the same
measure the Director fixture 3706a13 used for owned anonymous memory; the Monitor also reports the whole-machine
strict-free change, which is not attributed to any one program.
"""
import json
import os
import re
import signal
import subprocess
import time
import urllib.request

IDLE_WINDOW_S = 5.0
IDLE_CPU_FRACTION = 0.02            # 2 % of one core over the window
TERM_WAIT_S = 20.0
HTTP_TIMEOUT_S = 3.0
STRATA_PORT = 8080
PROTECTED_NAMES = ["strata", "chatgpt", "hermes", "parsec", "tailscale", "rdc", "directwork", "director", "muse"]
LOG_WRITE = re.compile(r"(\.log|\.log\.\d+|\.out|\.err)$|/logs?/", re.I)
MODEL_NAME = re.compile(r"[A-Za-z0-9._:/@-]{1,200}")
LAUNCHD_LABEL = re.compile(r"[A-Za-z0-9._-]{1,200}")

# match: listen (any of these ports), exe (basename of path or comm, case-insensitive), args_re (regex on first args),
# gui_ok: whether a program inside an .app bundle may be released with this method.
PROFILES = [
    {"id": "h3-legacy-7836", "label": "Legacy H3 server (port 7836)", "listen": [7836], "release": "sigterm"},
    {"id": "drawthings-grpc-7859", "label": "Draw Things gRPC server (port 7859)", "listen": [7859], "release": "sigterm"},
    {"id": "ollama", "label": "Ollama models", "exe": ["ollama"], "listen": [11434], "release": "unload",
     "status": "ollama"},
    {"id": "comfyui", "label": "ComfyUI models", "listen": [8188], "args_re": r"(?i)comfy|main\.py", "release": "unload",
     "status": "comfyui", "gui_ok": True},
    {"id": "llama-server", "label": "llama.cpp server", "exe": ["llama-server"], "release": "sigterm", "status": "llama"},
    {"id": "mlx-lm-server", "label": "MLX LM server", "args_re": r"mlx_lm(\.server|\s+server)?", "exe": ["python", "python3"],
     "args_need": "server", "release": "sigterm"},
]


def _base(p):
    return os.path.basename(p or "").lower()


def _http(method, port, path, body=None, opener=None):
    url = f"http://127.0.0.1:{port}{path}"
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(url, data=data, method=method, headers={"Content-Type": "application/json"})
    with (opener or urllib.request.urlopen)(req, timeout=HTTP_TIMEOUT_S) as r:
        raw = r.read(1 << 20)
    return json.loads(raw.decode() or "null")


class IdleAiReclaim:
    def __init__(self, snapshot, http=_http, kill=os.kill, sleep=time.sleep, clock=time.monotonic,
                 run=subprocess.run, uid=None):
        """snapshot() returns (vm dict or None, list of proc dicts) from fbr_procs."""
        self.snapshot, self.http, self.kill, self.sleep, self.clock, self.run = snapshot, http, kill, sleep, clock, run
        self.uid = os.getuid() if uid is None else uid

    # ---- identification ----------------------------------------------------------------------------------------
    @staticmethod
    def _words(p):
        return [(p.get("comm") or "").lower(), (p.get("name") or "").lower(), _base(p.get("path"))] + \
               [_base(a) for a in (p.get("args") or [])[:3]]

    def _protected_pids(self, procs):
        by = {p["pid"]: p for p in procs}
        direct = set()
        for p in procs:
            words = " ".join(self._words(p)) + " " + (p.get("path") or "").lower()
            if any(n in words for n in PROTECTED_NAMES) or STRATA_PORT in (p.get("listen") or []):
                direct.add(p["pid"])
        out = set()
        for p in procs:
            seen, cur = set(), p
            while cur and cur["pid"] not in seen:
                seen.add(cur["pid"])
                if cur["pid"] in direct:
                    out.add(p["pid"])
                    break
                cur = by.get(cur.get("ppid"))
        return out

    @staticmethod
    def _matches(profile, p):
        listen = set(p.get("listen") or [])
        if profile.get("listen") and not listen & set(profile["listen"]):
            return False
        if profile.get("exe"):
            names = {_base(p.get("path")), (p.get("comm") or "").lower()}
            if not any(n == e or n.startswith(e) for n in names for e in profile["exe"]):
                return False
        args = " ".join(p.get("args") or [])
        if profile.get("args_re") and not re.search(profile["args_re"], args):
            return False
        if profile.get("args_need") and profile["args_need"] not in args:
            return False
        return True

    @staticmethod
    def _tree(procs, root_pid):
        kids = {}
        for p in procs:
            kids.setdefault(p.get("ppid"), []).append(p)
        out, todo = [], [root_pid]
        by = {p["pid"]: p for p in procs}
        while todo:
            pid = todo.pop()
            if pid in by:
                out.append(by[pid])
            todo.extend(k["pid"] for k in kids.get(pid, []) if k["pid"] != pid)
        return out

    @staticmethod
    def _ident(p):
        return (p["pid"], p.get("start_sec"), p.get("start_usec"), p.get("path"))

    # ---- status APIs --------------------------------------------------------------------------------------------
    def _status_idle(self, kind, port):
        """(idle: bool|None, detail, unload_targets)."""
        try:
            if kind == "ollama":
                ps = self.http("GET", port, "/api/ps")
                models = [m.get("name") or m.get("model") for m in (ps or {}).get("models", []) if isinstance(m, dict)]
                models = [m for m in models if isinstance(m, str) and MODEL_NAME.fullmatch(m)]
                return True, f"{len(models)} model(s) loaded", models
            if kind == "comfyui":
                q = self.http("GET", port, "/queue") or {}
                running, pending = q.get("queue_running"), q.get("queue_pending")
                if not isinstance(running, list) or not isinstance(pending, list):
                    return None, "queue answer not understood", []
                return (not running and not pending), f"{len(running)} running, {len(pending)} queued", []
            if kind == "llama":
                slots = self.http("GET", port, "/slots")
                if not isinstance(slots, list):
                    return None, "slots answer not understood", []
                busy = [s for s in slots if isinstance(s, dict) and s.get("is_processing")]
                return not busy, f"{len(busy)} of {len(slots)} slots busy", []
        except Exception as e:  # noqa: BLE001 - any failure means "cannot confirm"
            return None, f"status API did not answer ({type(e).__name__})", []
        return None, "no status API", []

    # ---- planning -----------------------------------------------------------------------------------------------
    def survey(self):
        """Two snapshots IDLE_WINDOW_S apart; returns (candidates, skipped, vm_after, procs_after)."""
        _, first = self.snapshot()
        t0 = self.clock()
        self.sleep(IDLE_WINDOW_S)
        vm, second = self.snapshot()
        window = max(self.clock() - t0, 0.001)
        first_by = {p["pid"]: p for p in first}
        protected = self._protected_pids(second) | self._protected_pids(first)
        cands, skipped, taken = [], [], set()
        for prof in PROFILES:
            for p in second:
                if p["pid"] in taken or not self._matches(prof, p):
                    continue
                taken.add(p["pid"])
                entry = {"profile": prof["id"], "label": prof["label"], "pid": p["pid"], "release": prof["release"]}
                reason = self._check(prof, p, first_by, second, protected, window, entry)
                if reason:
                    entry["reason"] = reason
                    skipped.append(entry)
                else:
                    cands.append(entry)
        return cands, skipped, vm, second

    def _check(self, prof, p, first_by, procs, protected, window, entry):
        if p.get("uid") != self.uid:
            return "not this user's process"
        if p["pid"] in protected:
            return "protected program or started by one"
        old = first_by.get(p["pid"])
        if not old or self._ident(old) != self._ident(p):
            return "process changed during the check"
        tree_now = self._tree(procs, p["pid"])
        tree_then = {q["pid"]: q for q in self._tree(list(first_by.values()), p["pid"])}
        if not all(q.get("have_cpu") for q in tree_now):
            return "CPU time unreadable"
        cpu = sum(max(0, q.get("cpu_ns", 0) - tree_then.get(q["pid"], q).get("cpu_ns", 0)) for q in tree_now)
        entry["cpuFraction"] = round(cpu / 1e9 / window, 4)
        if cpu / 1e9 > IDLE_CPU_FRACTION * window:
            return f"busy: {entry['cpuFraction'] * 100:.1f}% CPU"
        if p.get("incoming", 0) or old.get("incoming", 0):
            return "a client is connected"
        if prof["release"] == "sigterm" and any(q.get("incoming", 0) for q in tree_now):
            return "a client is connected to a child process"
        gui = ".app/contents/" in (p.get("path") or "").lower()
        if prof["release"] == "sigterm":
            if gui and not prof.get("gui_ok"):
                return "part of an app with windows: quit it from the app"
            writing = [f for q in tree_now for f in (q.get("write_files") or []) if not LOG_WRITE.search(f)]
            if any(q.get("write_files_total", 0) > len(q.get("write_files") or []) for q in tree_now) or writing:
                return "has a file open for writing"
        entry["footprintBefore"] = sum(q.get("footprint_bytes", 0) for q in tree_now)
        if not all(q.get("have_footprint") for q in tree_now):
            return "memory footprint unreadable"
        if prof.get("status"):
            port = next((x for x in (p.get("listen") or []) if not prof.get("listen") or x in prof["listen"]), None)
            if port is None:
                return "no status port"
            idle, detail, targets = self._status_idle(prof["status"], port)
            entry["status"] = detail
            if idle is not True:
                return "cannot confirm idle: " + detail if idle is None else "busy: " + detail
            if prof["release"] == "unload":
                entry["_port"], entry["_targets"] = port, targets
                if prof["status"] == "ollama" and not targets:
                    return "no model loaded"
        entry["_ident"] = self._ident(p)
        entry["_tree"] = [self._ident(q) for q in tree_now]
        return None

    # ---- release ------------------------------------------------------------------------------------------------
    def _launchd_label(self, pid):
        try:
            r = self.run(["/bin/launchctl", "list"], capture_output=True, text=True, timeout=10)
        except (OSError, subprocess.SubprocessError):
            return None, None
        for line in (r.stdout or "").splitlines()[1:]:
            parts = line.split("\t")
            if len(parts) == 3 and parts[0].strip() == str(pid) and LAUNCHD_LABEL.fullmatch(parts[2].strip()):
                label = parts[2].strip()
                plist = None
                try:
                    info = self.run(["/bin/launchctl", "print", f"gui/{self.uid}/{label}"], capture_output=True,
                                    text=True, timeout=10).stdout or ""
                    m = re.search(r"^\s*path = (.+)$", info, re.M)
                    plist = m.group(1).strip() if m else None
                except (OSError, subprocess.SubprocessError):
                    pass
                return label, plist
        return None, None

    def release(self, entry):
        t0 = self.clock()
        if entry["release"] == "unload":
            port, done = entry["_port"], []
            try:
                if entry["profile"] == "ollama":
                    for m in entry["_targets"]:
                        self.http("POST", port, "/api/generate", {"model": m, "keep_alive": 0})
                        done.append(m)
                elif entry["profile"] == "comfyui":
                    self.http("POST", port, "/free", {"unload_models": True, "free_memory": True})
                    done.append("all models")
                entry["action"] = "UNLOADED"
                entry["unloaded"] = done
            except Exception as e:  # noqa: BLE001
                entry["action"] = f"UNLOAD_FAILED ({type(e).__name__})"
            self.sleep(2.0)
        else:
            _, procs = self.snapshot()
            now = next((p for p in procs if p["pid"] == entry["pid"]), None)
            if now is None:
                entry["action"] = "ALREADY_GONE"
            elif self._ident(now) != entry["_ident"]:
                entry["action"] = "SKIPPED_PROCESS_CHANGED"
            else:
                label, plist = self._launchd_label(entry["pid"]) if now.get("ppid") == 1 else (None, None)
                if label and any(n in label.lower() for n in PROTECTED_NAMES):
                    entry["action"] = "SKIPPED_PROTECTED_JOB"
                elif label:
                    entry["launchdLabel"], entry["launchdPlist"] = label, plist
                    r = self.run(["/bin/launchctl", "bootout", f"gui/{self.uid}/{label}"], capture_output=True,
                                 text=True, timeout=30)
                    entry["action"] = "LAUNCHD_BOOTOUT" if r.returncode == 0 else f"BOOTOUT_FAILED ({r.returncode})"
                else:
                    try:
                        self.kill(entry["pid"], signal.SIGTERM)
                        entry["action"] = "SIGTERM"
                    except ProcessLookupError:
                        entry["action"] = "ALREADY_GONE"
                    except PermissionError:
                        entry["action"] = "SIGTERM_DENIED"
                if entry["action"] in ("SIGTERM", "LAUNCHD_BOOTOUT"):
                    deadline = self.clock() + TERM_WAIT_S
                    while self.clock() < deadline:
                        self.sleep(0.25)
                        _, procs = self.snapshot()
                        if not any(self._ident(p) == entry["_ident"] for p in procs):
                            break
                    entry["exited"] = not any(self._ident(p) == entry["_ident"] for p in procs)
                    if not entry["exited"]:
                        entry["action"] += "_STILL_RUNNING"    # left as it is: no SIGKILL
        _, procs = self.snapshot()
        tree = set(entry["_tree"])
        after = sum(q.get("footprint_bytes", 0) for q in procs if self._ident(q) in tree)   # what is left of the tree
        entry["footprintAfter"] = after
        entry["releasedBytes"] = max(0, entry["footprintBefore"] - after)
        entry["elapsedS"] = round(self.clock() - t0, 2)
        return entry

    @staticmethod
    def public(entry):
        return {k: v for k, v in entry.items() if not k.startswith("_")}
