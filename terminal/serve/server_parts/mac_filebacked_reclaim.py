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
import ipaddress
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
RUN_CONFIRM = "RECLAIM_IDLE_AI_AND_CLEAN_FILE_CACHE"
TAILNET_V4 = ipaddress.ip_network("100.64.0.0/10")
TAILNET_V6 = ipaddress.ip_network("fd7a:115c:a1e0::/48")


def caller_allowed(addr, has_key):
    """Memory reclaim acts on this Mac. With an API key configured the request already carried it; without one, only
    this Mac itself or a Tailscale address (a device whose identity Tailscale has verified) may ask."""
    if has_key:
        return True
    try:
        ip = ipaddress.ip_address(str(addr).split("%")[0])
    except ValueError:
        return False
    if getattr(ip, "ipv4_mapped", None):
        ip = ip.ipv4_mapped
    return ip.is_loopback or ip in TAILNET_V4 or ip in TAILNET_V6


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


def census_coverage(summary):
    """Aggregate observations only: mincore residency is not a disjoint RAM ledger."""
    summary = summary if isinstance(summary, dict) else {}
    result = {}
    for key in ("files", "pids", "pids_denied", "open_errors", "open_timeouts", "dir_timeouts", "truncated_files"):
        value = summary.get(key)
        result[key] = value if type(value) is int and value >= 0 else None
    for key in ("examined_resident_gib", "examined_mapped_resident_gib", "examined_unmapped_resident_gib",
                "examined_modified_gib", "vm_file_backed_gib", "unattributed_gib"):
        value = summary.get(key)
        result[key] = value if type(value) in (int, float) and -1024 * 1024 <= value <= 1024 * 1024 else None
    result["status"] = "PARTIAL_OBSERVATION" if any(v is not None for v in result.values()) else "NOT_VERIFIED"
    return result


def reclaim_observation(lines):
    """Report exact global counter deltas, never an attributed reclaim credit."""
    unavailable = {
        "measurementStatus": "NOT_VERIFIED",
        "strictFreeBeforeBytes": None, "strictFreeAfterBytes": None,
        "strictFreeDeltaBytes": None, "swapoutsDelta": None, "pressureAfter": None,
        "verifiedReclaimedBytes": 0,
    }
    if not isinstance(lines, list) or any(not isinstance(x, dict) for x in lines):
        return unavailable
    before = [(i, x) for i, x in enumerate(lines) if x.get("type") == "vm" and x.get("tag") == "evict_before"]
    after = [(i, x) for i, x in enumerate(lines) if x.get("type") == "vm" and x.get("tag") == "evict_after"]
    ends = [(i, x) for i, x in enumerate(lines) if x.get("type") == "evict_end"]
    if len(before) != 1 or len(after) != 1 or len(ends) != 1:
        return unavailable
    (bi, b), (ai, a), (ei, end) = before[0], after[0], ends[0]
    if not bi < ai < ei:
        return unavailable
    if any(not bi < i < ai for i, x in enumerate(lines) if x.get("type") == "file"):
        return unavailable
    page = b.get("page")
    if type(page) is not int or page not in (4096, 16384) or a.get("page") != page:
        return unavailable
    limit = (1 << 53) - 1
    for v in (b, a):
        if type(v.get("ok")) is not int or v["ok"] != 1:
            return unavailable
        if type(v.get("strict_free_pages")) is not int or not 0 <= v["strict_free_pages"] <= limit // page:
            return unavailable
        if type(v.get("swapouts")) is not int or not 0 <= v["swapouts"] <= limit:
            return unavailable
        if type(v.get("pressure")) is not int or v["pressure"] not in (1, 2, 4):
            return unavailable
    swap_delta = a["swapouts"] - b["swapouts"]
    if swap_delta < 0 or type(end.get("swapouts_delta")) is not int or end["swapouts_delta"] != swap_delta:
        return unavailable
    free_before, free_after = b["strict_free_pages"] * page, a["strict_free_pages"] * page
    return {
        "measurementStatus": "MEASURED_UNATTRIBUTED",
        "strictFreeBeforeBytes": free_before, "strictFreeAfterBytes": free_after,
        "strictFreeDeltaBytes": free_after - free_before,
        "swapoutsDelta": swap_delta, "pressureAfter": a["pressure"],
        "verifiedReclaimedBytes": 0,
    }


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
            return self._plan_locked()
        except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as e:
            return 500, {"error": {"message": f"plan failed: {e}"}}
        finally:
            self._lock.release()

    def _plan_locked(self):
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
            "coverage": census_coverage(summary_line),
            "pressureLevel": (vm or {}).get("pressure"),
            "topCandidates": [{"name": os.path.basename(f["path"]), "residentBytes": f["resident_bytes"]}
                              for f in sorted(cands, key=lambda f: -f["resident_bytes"])[:8]],
        }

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
            return self._evict_locked(plan, budget, lease)
        except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as e:
            return 500, {"error": {"message": f"reclaim failed: {e}"}}
        finally:
            self._lock.release()


    def _evict_locked(self, plan, budget, lease):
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
        observation = reclaim_observation(lines)
        return 200, {
            "lease": lease, "receipt": receipt.name, "stop": end["stop"], "observedAt": _now_iso(),
            "filesInvalidated": sum(1 for x in files if x.get("action") == "INVALIDATED"),
            "filesSkipped": sum(1 for x in files if x.get("action", "").startswith("SKIP")),
            "freedByFileBytes": sum(x.get("freed_bytes", 0) for x in files),
            "freedByFileMeaning": "FILE_MAPPING_RESIDENCY_NOT_NET_PHYSICAL_FREE",
            **observation,
            "aborted": end["stop"].startswith(("ABORT", "PRECHECK")),
        }

    # ---- one-shot Reclaim (the Monitor's button) ------------------------------------------------------------------
    def _procs_snapshot(self):
        r = self.run([self._binary("fbr_procs")], capture_output=True, text=True, timeout=30)
        if r.returncode != 0:
            raise RuntimeError("process snapshot failed: " + (r.stderr or "")[-200:])
        vm, procs = None, []
        for line in r.stdout.splitlines():
            if not line.strip():
                continue
            x = json.loads(line)
            if x.get("type") == "vm" and x.get("ok") == 1:
                vm = x
            elif x.get("type") == "proc":
                procs.append(x)
        return vm, procs

    @staticmethod
    def _free(vm):
        return None if not vm else vm["strict_free_pages"] * vm["page"]

    def run_all(self, body, idle_factory=None):
        """Release idle known AI programs, then drop clean unused file cache. Nothing safe to release: 0 bytes, 200."""
        if self.platform != "darwin":
            return 404, {"error": {"message": "memory reclaim is only available on macOS"}}
        if not isinstance(body, dict) or body.get("confirm") != RUN_CONFIRM:
            return 400, {"error": {"message": f"confirm must be {RUN_CONFIRM}"}}
        if not self._lock.acquire(blocking=False):
            return 409, {"error": {"message": "a reclaim is already running"}}
        t0 = self.clock()
        stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        lease = "run-" + stamp
        log = []
        try:
            vm0, _ = self._procs_snapshot()
            log.append({**(vm0 or {"ok": 0}), "type": "vm", "tag": "run_before"})
            from serve.server_parts.idle_ai_reclaim import IdleAiReclaim
            idle = (idle_factory or IdleAiReclaim)(snapshot=self._procs_snapshot, run=self.run)
            cands, skipped, _, _ = idle.survey()
            programs = []
            for e in cands:
                programs.append(IdleAiReclaim.public(idle.release(e)))
                log.append({"type": "program", **programs[-1]})
            for e in skipped:
                log.append({"type": "program_skipped", **IdleAiReclaim.public(e)})
            file_cache = {"candidateBytes": 0, "freedByFileBytes": 0, "filesInvalidated": 0, "stop": "NO_CANDIDATES"}
            vm_mid, _ = self._procs_snapshot()
            if not vm_mid or vm_mid.get("pressure") != 1:
                file_cache["stop"] = "SKIPPED_PRESSURE_NOT_NORMAL"
            else:
                code, plan = self._plan_locked()
                if code != 200:
                    file_cache["stop"] = "PLAN_FAILED: " + plan.get("error", {}).get("message", "")[:200]
                else:
                    # Preserve the census from the actual Run, even when it finds no target.
                    # No filenames, PIDs or new reclaim eligibility are introduced here.
                    file_cache["coverage"] = plan.get("coverage")
                    for key in ("candidateBytes", "candidateFiles", "protectedBytes", "inUseBytes", "dirtyBytes", "unattributedBytes"):
                        file_cache[key] = plan.get(key)
                if code == 200 and plan["candidateBytes"] > 0:
                    p = self._plan
                    self._plan = None
                    file_cache["candidateBytes"] = plan["candidateBytes"]
                    code, res = self._evict_locked(p, plan["candidateBytes"], lease)
                    if code == 200:
                        file_cache.update({k: res[k] for k in ("freedByFileBytes", "filesInvalidated", "stop", "receipt")})
                    else:
                        file_cache["stop"] = "EVICT_FAILED: " + res.get("error", {}).get("message", "")[:200]
            log.append({"type": "file_cache", **file_cache})
            vm1, _ = self._procs_snapshot()
            log.append({**(vm1 or {"ok": 0}), "type": "vm", "tag": "run_after"})
            before, after = self._free(vm0), self._free(vm1)
            released_programs = sum(p.get("releasedBytes", 0) for p in programs)
            out = {
                "lease": lease, "observedAt": _now_iso(), "elapsedS": round(self.clock() - t0, 2),
                "strictFreeBeforeBytes": before, "strictFreeAfterBytes": after,
                "strictFreeDeltaBytes": None if before is None or after is None else after - before,
                "programsReleasedBytes": released_programs,
                "fileCacheDroppedBytes": file_cache["freedByFileBytes"],
                "releasedBytes": released_programs + file_cache["freedByFileBytes"],
                "programs": programs,
                "skipped": [{k: e[k] for k in ("label", "pid", "reason") if k in e} for e in skipped],
                "fileCache": file_cache,
                "swapoutsDelta": None if not vm0 or not vm1 else vm1["swapouts"] - vm0["swapouts"],
                "pressureAfter": (vm1 or {}).get("pressure"),
                "nothingToRelease": not programs and file_cache["freedByFileBytes"] == 0,
            }
            rdir = self.home / "receipts"
            rdir.mkdir(parents=True, exist_ok=True)
            receipt = rdir / f"{stamp}-{lease}.jsonl"
            log.append({"type": "run_end", **{k: v for k, v in out.items() if k not in ("programs", "skipped", "fileCache")}})
            receipt.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in log), encoding="utf-8")
            out["receipt"] = receipt.name
            return 200, out
        except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as e:
            return 500, {"error": {"message": f"reclaim failed: {e}"}}
        finally:
            self._lock.release()


mac_filebacked_reclaim = MacFileBackedReclaim()
