"""Opt-in reclaim of clean, unused file cache for the terminal Monitor (Darwin only). R4.

What it can do, and nothing else:
  plan()    read-only. Builds fbr_census once (clang, cached by source hash), lists the page cache of every file mapped
            by a readable process plus files under the configured scan folders, classifies them (serve/fbr/fbr_plan.py)
            and keeps the eviction plan for PLAN_TTL seconds.
  reclaim() drops the page cache of class-C files only (clean, mapped by no process, open by no process, not under a
            protected or H3 prefix), one file at a time with msync(MS_INVALIDATE), up to the requested budget, through
            serve/fbr/fbr_evict.c. Wired pages, dirty pages, file contents, processes and settings are never touched.
            Strata's own model files are mapped by Strata, so they are never candidates.
Every reclaim writes a receipt (JSONL) under the fbr home. No root, no purge, no signals, no sysctl writes.
See docs/research/mac-filebacked-reclaim-r4 for the XNU sources and the on-device evidence.
"""
import datetime
import hashlib
import importlib.util
import json
import os
import pathlib
import pwd
import re
import subprocess
import sys
import threading
import time

SRC = pathlib.Path(__file__).resolve().parent.parent / "fbr"
GIB = 1 << 30
PLAN_TTL = 120
DEFAULT_PROTECT = {
    # Process-name substrings (case-insensitive). A file mapped or open by any of these is never a candidate.
    "protected_process_names": ["strata", "chatgpt", "hermes", "parsec", "tailscale", "director", "rdc", "muse",
                                "mmh3", "h3"],
    "protected_path_prefixes": [],
    "h3_warm_path_prefixes": [],
    "never_evict_path_prefixes": [],
    # Privacy-protected folders (Desktop, Documents, Downloads, Music, Pictures, Mail...) are never opened by the
    # census even if listed: a background open() there can block on a privacy decision (2026-12-23 deploy record).
    "scan_dirs": ["~/Movies"],
}
LEASE = re.compile(r"[A-Za-z0-9._:-]{1,80}")


def real_home():
    """The account's home from the password database. The service can run with HOME pointing elsewhere (Strata's
    candidate/home), and "~" in the reclaim settings always means the person's own home folder."""
    try:
        return pwd.getpwuid(os.getuid()).pw_dir
    except (KeyError, OSError):
        return os.path.expanduser("~")


def expand(path):
    path = str(path)
    return real_home() + path[1:] if path == "~" or path.startswith("~/") else path


def default_home():
    env = os.environ.get("STRATA_FBR_HOME")
    return pathlib.Path(expand(env)) if env else pathlib.Path(real_home()) / "Library" / "Application Support" / "Strata" / "fbr"


def _now_iso():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="milliseconds")


class Busy(Exception):
    pass


class MacFileBackedReclaim:
    def __init__(self, home=None, run=subprocess.run, clock=time.monotonic, platform=None):
        self.home = pathlib.Path(home) if home else default_home()
        self.run, self.clock = run, clock
        self.platform = platform or sys.platform
        self._lock = threading.Lock()
        self._plan = None
        self._planner = None

    # ---- helpers -------------------------------------------------------------------------------------------------
    def _planner_module(self):
        if self._planner is None:
            spec = importlib.util.spec_from_file_location("strata_fbr_plan", SRC / "fbr_plan.py")
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            self._planner = mod
        return self._planner

    def protect_config(self):
        cfg = {k: list(v) for k, v in DEFAULT_PROTECT.items()}
        path = self.home / "protect.json"
        if path.is_file():
            user = json.loads(path.read_text(encoding="utf-8"))
            for k in ("protected_path_prefixes", "h3_warm_path_prefixes", "never_evict_path_prefixes", "scan_dirs"):
                if isinstance(user.get(k), list):
                    cfg[k] = [str(x) for x in user[k]]
            # protected process names can be added to, never removed
            for n in user.get("protected_process_names", []) or []:
                if str(n).lower() not in cfg["protected_process_names"]:
                    cfg["protected_process_names"].append(str(n).lower())
        for k in ("protected_path_prefixes", "h3_warm_path_prefixes", "never_evict_path_prefixes"):
            cfg[k] = [expand(p) for p in cfg[k]]
        cfg["scan_dirs"] = [d for d in (expand(p) for p in cfg["scan_dirs"]) if os.path.isdir(d)]
        return cfg

    def _binary(self, name):
        src = SRC / f"{name}.c"
        digest = hashlib.sha256(src.read_bytes() + (SRC / "fbr_common.h").read_bytes()).hexdigest()[:16]
        out = self.home / "bin" / f"{name}-{digest}"
        if not out.exists():
            out.parent.mkdir(parents=True, exist_ok=True)
            tmp = out.with_suffix(".tmp")
            r = self.run(["/usr/bin/clang", "-O2", "-Wall", "-o", str(tmp), str(src)],
                         capture_output=True, text=True, timeout=120)
            if r.returncode != 0:
                raise RuntimeError("build failed: " + (r.stderr or "")[-400:])
            os.replace(tmp, out)
        return str(out)

    # ---- plan ----------------------------------------------------------------------------------------------------
    def plan(self):
        if self.platform != "darwin":
            return 404, {"error": {"message": "file-cache reclaim is only available on macOS"}}
        if not self._lock.acquire(blocking=False):
            return 409, {"error": {"message": "a reclaim plan or reclaim is already running"}}
        try:
            cfg = self.protect_config()
            census_bin = self._binary("fbr_census")
            args = [census_bin, "--min-mib", "1", "--budget-s", "60"]
            for d in cfg["scan_dirs"]:
                args += ["--scan", d]
            run_dir = self.home / "last"
            run_dir.mkdir(parents=True, exist_ok=True)
            r = self.run(args, capture_output=True, text=True, timeout=90)
            if r.returncode != 0:
                return 500, {"error": {"message": "census failed: " + (r.stderr or "")[-300:]}}
            census = run_dir / "census.jsonl"
            census.write_text(r.stdout, encoding="utf-8")
            P = self._planner_module()
            vm, files, summary_line, _ = P.load(str(census))
            summary, cands = P.plan(vm, files, cfg, P.H3_REQUIRED_BYTES, 2 * GIB)
            plan_tsv = run_dir / "plan.tsv"
            with open(plan_tsv, "w", encoding="utf-8") as out:
                out.write("# dev\tino\tsize\tmtime_ns\tresident_bytes\tpath\n")
                for f in cands:
                    if "\t" in f["path"] or "\n" in f["path"]:
                        continue
                    out.write(f'{f["dev"]}\t{f["ino"]}\t{f["size"]}\t{f["mtime_ns"]}\t{f["resident_bytes"]}\t{f["path"]}\n')
            candidate = sum(f["resident_bytes"] for f in cands)
            plan_id = hashlib.sha256(r.stdout.encode()).hexdigest()[:16]
            self._plan = {"id": plan_id, "at": self.clock(), "tsv": str(plan_tsv), "candidate": candidate,
                          "pressure": (vm or {}).get("pressure")}
            classes = summary.get("classes", {})
            return 200, {
                "planId": plan_id, "observedAt": _now_iso(), "expiresInSeconds": PLAN_TTL,
                "verdict": summary["verdict"], "strictFreeBytes": None if vm is None else vm["strict_free_pages"] * vm["page"],
                "requiredStrictFreeBytes": P.H3_REQUIRED_BYTES,
                "gapBytes": None if summary["gap_gib"] is None else max(0, P.H3_REQUIRED_BYTES - vm["strict_free_pages"] * vm["page"]),
                "candidateBytes": candidate, "candidateFiles": len(cands),
                "protectedBytes": sum(int(classes.get(k, {}).get("resident_gib", 0) * GIB) for k in ("P", "W")),
                "inUseBytes": sum(int(classes.get(k, {}).get("resident_gib", 0) * GIB) for k in ("M", "B", "O")),
                "dirtyBytes": int(classes.get("D", {}).get("resident_gib", 0) * GIB),
                "unattributedBytes": None if not summary_line else int(summary_line.get("unattributed_gib", 0) * GIB),
                "openTimeouts": None if not summary_line else summary_line.get("open_timeouts"),
                "dirTimeouts": None if not summary_line else summary_line.get("dir_timeouts"),
                "pressureLevel": (vm or {}).get("pressure"),
                "topCandidates": [{"name": os.path.basename(f["path"]), "residentBytes": f["resident_bytes"]}
                                  for f in sorted(cands, key=lambda f: -f["resident_bytes"])[:8]],
            }
        except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as e:
            return 500, {"error": {"message": f"plan failed: {e}"}}
        finally:
            self._lock.release()

    # ---- reclaim -------------------------------------------------------------------------------------------------
    def reclaim(self, body):
        if self.platform != "darwin":
            return 404, {"error": {"message": "file-cache reclaim is only available on macOS"}}
        if not isinstance(body, dict) or body.get("confirm") != "RECLAIM_CLEAN_UNUSED_FILE_CACHE":
            return 400, {"error": {"message": "confirm must be RECLAIM_CLEAN_UNUSED_FILE_CACHE"}}
        lease = str(body.get("lease") or ("ui-" + datetime.datetime.now().strftime("%Y%m%d-%H%M%S")))
        if not LEASE.fullmatch(lease):
            return 400, {"error": {"message": "invalid lease"}}
        budget = body.get("budgetBytes")
        if not self._lock.acquire(blocking=False):
            return 409, {"error": {"message": "a reclaim plan or reclaim is already running"}}
        try:
            plan = self._plan
            if not plan or plan["id"] != body.get("planId"):
                return 409, {"error": {"message": "plan unknown or replaced: preview again"}}
            if self.clock() - plan["at"] > PLAN_TTL:
                return 409, {"error": {"message": "plan expired: preview again"}}
            if plan["pressure"] != 1:
                return 409, {"error": {"message": "memory pressure was not normal when planned"}}
            if type(budget) is not int or budget <= 0 or budget > plan["candidate"]:
                return 400, {"error": {"message": "budgetBytes must be a positive integer no larger than the candidate pool"}}
            self._plan = None                      # one reclaim per plan
            evict_bin = self._binary("fbr_evict")
            rdir = self.home / "receipts"
            rdir.mkdir(parents=True, exist_ok=True)
            receipt = rdir / f"{datetime.datetime.now().strftime('%Y%m%d-%H%M%S')}-{lease}.jsonl"
            r = self.run([evict_bin, "--plan", plan["tsv"], "--budget-gib", f"{budget / GIB:.6f}", "--max-seconds", "120",
                          "--receipt", str(receipt), "--execute", "--lease", lease],
                         capture_output=True, text=True, timeout=180)
            lines = [json.loads(x) for x in receipt.read_text(encoding="utf-8").splitlines() if x.strip()] if receipt.exists() else []
            end = next((x for x in reversed(lines) if x.get("type") == "evict_end"), None)
            if end is None:
                return 500, {"error": {"message": "reclaim left no receipt: " + (r.stderr or "")[-300:]}}
            files = [x for x in lines if x.get("type") == "file"]
            after = next((x for x in reversed(lines) if x.get("type") == "vm" and x.get("tag") == "evict_after"), {})
            return 200, {
                "lease": lease, "receipt": receipt.name, "stop": end["stop"], "observedAt": _now_iso(),
                "filesInvalidated": sum(1 for x in files if x.get("action") == "INVALIDATED"),
                "filesSkipped": sum(1 for x in files if x.get("action", "").startswith("SKIP")),
                "freedByFileBytes": sum(x.get("freed_bytes", 0) for x in files),
                "strictFreeDeltaBytes": int(end["strict_free_delta_gib"] * GIB),
                "strictFreeAfterBytes": after.get("strict_free_pages", 0) * after.get("page", 0) or None,
                "swapoutsDelta": end["swapouts_delta"], "pressureAfter": after.get("pressure"),
                "aborted": end["stop"].startswith(("ABORT", "PRECHECK")),
            }
        except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as e:
            return 500, {"error": {"message": f"reclaim failed: {e}"}}
        finally:
            self._lock.release()


mac_filebacked_reclaim = MacFileBackedReclaim()
