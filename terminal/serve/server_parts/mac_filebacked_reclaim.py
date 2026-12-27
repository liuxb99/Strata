"""Opt-in reclaim of clean, unused file cache for the terminal Monitor (Darwin only). R4, R5.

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

R5 (2026-12-23): the census looked only at files mapped by a running process and under ~/Movies, so the ~25 GiB of
model weights an H3 run leaves in the file cache after it exits were never found (Reclaim released 0 GiB).  Files are
now also found from: files seen in use by any program at an earlier census (learned.json), Spotlight's large files and
the configured model_dirs.  A walk of the home folder (discover_roots) is off by default: on the Mac Studio it made
macOS recycle vnodes and drop other files' cache, so a preview was not read-only.  The formal Reclaim's default goal is the H3 admission (mac_memory_admission.py): it
drops only the gap to the job's need (plus a margin), oldest files first, not every clean file; goal "all" drops the
whole clean unused pool as before.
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
import stat
import sys
import threading
import time

try:
    from serve.server_parts.mac_memory_admission import admission, H3_NEED_BYTES, LEGACY_H3_NEED_BYTES
    from serve.server_parts import reclaim_verdict, memory_census
except ImportError:                                   # loaded by path (tests, tools)
    from mac_memory_admission import admission, H3_NEED_BYTES, LEGACY_H3_NEED_BYTES
    import reclaim_verdict
    import memory_census

def request_budget_status(budget, requested, files):
    """Validate the request span receipt, not actual physical memory availability."""
    if type(requested) is not int or requested < 0:
        return "NOT_VERIFIED"
    spans = [x.get("requested_bytes") for x in files]
    if not all(type(n) is int and n >= 0 for n in spans):
        return "NOT_VERIFIED"
    return "PASS" if sum(spans) == requested and requested <= budget else "FAIL"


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
    # R5: where else large cached files are looked for, in this order after scan_dirs.  model_dirs: AI model folders
    # the person names; discover_roots: walked within the time limit, every skip_prefixes path left out.
    # discover_roots is EMPTY by default (R5 on-device acceptance, 2026-12-23): walking the whole home folder (~810,000
    # lstat calls) made macOS recycle vnodes at its kern.maxvnodes limit, and a recycled vnode loses its file cache -
    # a 2 GiB control file went from 100 % to 0 % cached.  So a "read-only" preview dropped other files' cache with no
    # budget, no protection list and no receipt.  Large files are found from learned.json and Spotlight instead.
    "model_dirs": [],
    "discover_roots": [],
    "skip_prefixes": ["~/Library/", "~/.Trash/"],
    "spotlight": True,
    "learn": True,
    # fbr_plan.py: files beside a file Strata uses, and every .gguf while Strata runs, are protected (class P)
    "protect_gguf_while_strata_runs": True,
}
WALK_BUDGET_S = 30
LEARN_MIN_BYTES = 256 << 20
LEARN_MAX = 500
GOALS = ("h3", "all", "control")
RUN_RECEIPT = re.compile(r"[0-9]{8}-[0-9]{6}-run-[0-9]{8}-[0-9]{6}(-[0-9]{1,3})?\.jsonl")
SETTLE_S = {"T3_60": 60, "T3_300": 300}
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


# The acceptance switch is local operator configuration, never an HTTP parameter.
# It narrows the normal planner to one exclusively created, private 4 GiB fixture.
# Missing, changed, or ambiguous identity must not fall back to general reclaim.
ACCEPTANCE_BYTES = 4 * GIB

def acceptance_fixture(home):
    manifest = pathlib.Path(home) / "acceptance-fixture.json"
    st = manifest.lstat()
    if not stat.S_ISREG(st.st_mode) or st.st_uid != os.getuid() or st.st_mode & 0o077 or st.st_nlink != 1 or st.st_size > 4096:
        raise ValueError("invalid private acceptance manifest")
    data = json.loads(manifest.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or set(data) != {"path", "dev", "ino", "size", "mtime_ns"}:
        raise ValueError("invalid acceptance manifest fields")
    if not isinstance(data["path"], str) or any(type(data[k]) is not int for k in ("dev", "ino", "size", "mtime_ns")):
        raise ValueError("invalid acceptance manifest identity")
    target = pathlib.Path(data["path"])
    movies = pathlib.Path(real_home()) / "Movies"
    if (target.parent.parent != movies or not re.fullmatch(r"strata-r2-fixture-[A-Za-z0-9]{8,32}", target.parent.name)
            or target.name != "r2-fixture-4g.bin" or target.resolve(strict=True) != target or data["size"] != ACCEPTANCE_BYTES):
        raise ValueError("acceptance fixture is outside the private test scope")
    parent = target.parent.lstat()
    actual = target.lstat()
    if (not stat.S_ISDIR(parent.st_mode) or parent.st_uid != os.getuid() or parent.st_mode & 0o077
            or not stat.S_ISREG(actual.st_mode) or actual.st_uid != os.getuid() or actual.st_mode & 0o077 or actual.st_nlink != 1
            or (actual.st_dev, actual.st_ino, actual.st_size, actual.st_mtime_ns) != tuple(data[k] for k in ("dev", "ino", "size", "mtime_ns"))):
        raise ValueError("acceptance fixture identity changed")
    return data

def acceptance_candidates(cands, scope):
    keys = ("path", "dev", "ino", "size", "mtime_ns")
    matches = [f for f in cands if all(f.get(k) == scope[k] for k in keys)]
    if len(matches) != 1:
        return []
    return matches

class Busy(Exception):
    pass


class MacFileBackedReclaim:
    def __init__(self, home=None, run=subprocess.run, clock=time.monotonic, platform=None, wall=time.time):
        self.home = pathlib.Path(home) if home else default_home()
        self.run, self.clock, self.wall = run, clock, wall
        self.platform = platform or sys.platform
        self._lock = threading.Lock()
        self._plan = None
        self._planner = None
        self._after_classes = None
        self._census = None
        self._acceptance_only = os.environ.get("STRATA_FBR_ACCEPTANCE_ONLY") == "1"

    # ---- helpers -------------------------------------------------------------------------------------------------
    def _planner_module(self):
        if self._planner is None:
            spec = importlib.util.spec_from_file_location("strata_fbr_plan", SRC / "fbr_plan.py")
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            self._planner = mod
        return self._planner

    def protect_config(self):
        cfg = {k: list(v) if isinstance(v, list) else v for k, v in DEFAULT_PROTECT.items()}
        path = self.home / "protect.json"
        if path.is_file():
            user = json.loads(path.read_text(encoding="utf-8"))
            for k in ("protected_path_prefixes", "h3_warm_path_prefixes", "never_evict_path_prefixes", "scan_dirs",
                      "model_dirs", "discover_roots"):
                if isinstance(user.get(k), list):
                    cfg[k] = [str(x) for x in user[k]]
            # skip prefixes can be added to, never removed (they keep the walk out of app data)
            for x in user.get("skip_prefixes", []) or []:
                if str(x) not in cfg["skip_prefixes"]:
                    cfg["skip_prefixes"].append(str(x))
            for k in ("spotlight", "learn", "protect_gguf_while_strata_runs"):
                if isinstance(user.get(k), bool):
                    cfg[k] = user[k]
            if isinstance(user.get("admission"), dict):
                cfg["admission"] = {k: v for k, v in user["admission"].items()
                                    if k in ("needBytes", "compressAllowanceBytes", "reclaimMarginBytes", "maxSwapUsedBytes") and type(v) is int and v >= 0}
                if isinstance(user["admission"].get("strictFreeGate"), bool):
                    cfg["admission"]["strictFreeGate"] = user["admission"]["strictFreeGate"]
            # protected process names can be added to, never removed
            for n in user.get("protected_process_names", []) or []:
                if str(n).lower() not in cfg["protected_process_names"]:
                    cfg["protected_process_names"].append(str(n).lower())
        for k in ("protected_path_prefixes", "h3_warm_path_prefixes", "never_evict_path_prefixes"):
            cfg[k] = [expand(p) for p in cfg[k]]
        for k in ("scan_dirs", "model_dirs", "discover_roots"):
            cfg[k] = [d for d in (expand(p) for p in cfg[k]) if os.path.isdir(d)]
        cfg["skip_prefixes"] = [expand(p) for p in cfg["skip_prefixes"]]
        return cfg

    # ---- R5: where the cached files are -------------------------------------------------------------------------
    def _learned_path(self):
        return self.home / "learned.json"

    def _learned(self):
        try:
            d = json.loads(self._learned_path().read_text(encoding="utf-8"))
            return d if isinstance(d, dict) and isinstance(d.get("files"), dict) else {"files": {}}
        except (OSError, ValueError):
            return {"files": {}}

    def _learn(self, files):
        """Remember large files seen in use by a program, or found cached and unused, so that a later census looks at
        them again after that program has exited.  Paths only, kept under the fbr home on this Mac."""
        d = self._learned()
        now = int(time.time())
        for f in files:
            if f.get("resident_bytes", 0) < LEARN_MIN_BYTES and f.get("size", 0) < 4 * LEARN_MIN_BYTES:
                continue
            if not (f.get("users") or f.get("class") == "C"):
                continue
            names = sorted({(u.get("name") or "")[:40] for u in f.get("users") or []} - {""})[:4]
            prev = d["files"].get(f["path"], {})
            d["files"][f["path"]] = {"size": f.get("size", 0), "seen": now,
                                     "by": names or prev.get("by", [])}
        if len(d["files"]) > LEARN_MAX:
            keep = sorted(d["files"].items(), key=lambda kv: -kv[1].get("seen", 0))[:LEARN_MAX]
            d["files"] = dict(keep)
        tmp = self._learned_path().with_suffix(".tmp")
        tmp.write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, self._learned_path())

    def _spotlight(self):
        """Spotlight's large files (no file is opened).  Nothing when Spotlight is off or slow."""
        try:
            r = self.run(["/usr/bin/mdfind", "-0", "kMDItemFSSize >= 268435456"], capture_output=True, text=True,
                         timeout=8)
        except (OSError, subprocess.SubprocessError):
            return []
        if getattr(r, "returncode", 1) != 0:
            return []
        return [p for p in (r.stdout or "").split("\0") if p.startswith("/") and "\n" not in p][:5000]

    def _binary(self, name):
        src = SRC / f"{name}.c"
        source_bytes = src.read_bytes() + (SRC / "fbr_common.h").read_bytes()
        if name == "fbr_evict":
            source_bytes += (SRC / "fbr_window.h").read_bytes()
        digest = hashlib.sha256(source_bytes).hexdigest()[:16]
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
        scope = acceptance_fixture(self.home) if self._acceptance_only else None
        if scope:
            cfg = {**cfg, "scan_dirs": [], "model_dirs": [], "discover_roots": [], "learn": False, "spotlight": False}
        census_bin = self._binary("fbr_census")
        run_dir = self.home / "last"
        run_dir.mkdir(parents=True, exist_ok=True)
        args = [census_bin, "--min-mib", "1", "--budget-s", "60", "--walk-budget-s", str(WALK_BUDGET_S)]
        named = list(self._learned()["files"]) if cfg.get("learn") else []
        if cfg.get("spotlight"):
            named += self._spotlight()
        if scope:
            named = [scope["path"]]
        if named:
            lst = run_dir / "named.txt"
            lst.write_text("".join(p + "\n" for p in dict.fromkeys(named) if "\n" not in p), encoding="utf-8")
            args += ["--files-from", str(lst)]
        for prefix in cfg["skip_prefixes"]:
            args += ["--skip-prefix", prefix]
        for d in dict.fromkeys(cfg["scan_dirs"] + cfg["model_dirs"] + cfg["discover_roots"]):
            args += ["--scan", d]
        r = self.run(args, capture_output=True, text=True, timeout=90)
        if r.returncode != 0:
            return 500, {"error": {"message": "census failed: " + (r.stderr or "")[-300:]}}
        census = run_dir / "census.jsonl"
        census.write_text(r.stdout, encoding="utf-8")
        P = self._planner_module()
        vm, files, summary_line, _ = P.load(str(census))
        acfg = cfg.get("admission") or {}
        threshold = acfg.get("needBytes", LEGACY_H3_NEED_BYTES if acfg.get("strictFreeGate") else H3_NEED_BYTES)
        summary, cands = P.plan(vm, files, cfg, threshold, 2 * GIB)
        # R2: the per-class view of the same census for the Monitor (no paths, no pids)
        anon = None
        for line in r.stdout.splitlines():
            if '"anon"' in line:
                x = json.loads(line)
                if x.get("type") == "anon":
                    anon = x
        self._census = {"at": self.clock(), "summary": {**memory_census.build(files, summary_line, vm, anon, _now_iso()),
                                                         "acceptanceOnly": bool(scope)}}
        if scope:
            cands = acceptance_candidates(cands, scope)
            summary["classes"]["C"] = {"files": len(cands), "resident_gib": sum(f["resident_bytes"] for f in cands) / GIB}
        if cfg.get("learn"):
            try:
                self._learn(files)
            except OSError:
                pass
        plan_tsv = run_dir / "plan.tsv"
        with open(plan_tsv, "w", encoding="utf-8") as out:
            out.write("# dev\tino\tsize\tmtime_ns\tresident_bytes\tpath\n")
            for f in cands:
                if "\t" in f["path"] or "\n" in f["path"]:
                    continue
                out.write(f'{f["dev"]}\t{f["ino"]}\t{f["size"]}\t{f["mtime_ns"]}\t{f["resident_bytes"]}\t{f["path"]}\n')
        candidate = sum(f["resident_bytes"] for f in cands)
        plan_id = hashlib.sha256(r.stdout.encode()).hexdigest()[:16]
        classes = summary.get("classes", {})
        self._plan = {"id": plan_id, "at": self.clock(), "tsv": str(plan_tsv), "candidate": candidate,
                      "pressure": (vm or {}).get("pressure"), "classes": classes, "vm": vm}
        adm = admission(vm, classes, cfg.get("admission"))
        return 200, {
            "planId": plan_id, "observedAt": _now_iso(), "expiresInSeconds": PLAN_TTL,
            "verdict": summary["verdict"] if adm.get("strictFreeGate") else (
                "ALREADY_ABOVE_THRESHOLD" if adm["verdict"] == "READY_NOW" else
                "BLOCKED_PRESSURE_NOT_NORMAL" if adm["verdict"] == "BLOCKED_PRESSURE" else
                "INSUFFICIENT_CLEAN_UNUSED_POOL" if adm["verdict"] == "NOT_ENOUGH" else "NOT_VERIFIED_NO_VM_SAMPLE"),
            "strictFreeBytes": None if vm is None else vm["strict_free_pages"] * vm["page"],
            "requiredStrictFreeBytes": adm["needBytes"] if adm.get("strictFreeGate") else None,
            "requiredAvailableBytes": adm.get("needBytes") if not adm.get("strictFreeGate") else None,
            "capacityBasis": adm.get("capacityBasis"),
            "gapBytes": (None if summary["gap_gib"] is None else max(0, adm["needBytes"] - vm["strict_free_pages"] * vm["page"])) if adm.get("strictFreeGate") else adm.get("gapBytes"),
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
            "examinedFiles": None if not summary_line else summary_line.get("files"),
            "namedFiles": None if not summary_line else summary_line.get("listed_files"),
            "walkStoppedByTimeLimit": bool(summary_line and summary_line.get("walk_stopped_by_budget")),
            "walkEntries": None if not summary_line else summary_line.get("walk_entries"),
            "admission": adm,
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
        if self._acceptance_only:
            scope = acceptance_fixture(self.home)
            rows = [line for line in pathlib.Path(plan["tsv"]).read_text(encoding="utf-8").splitlines() if line and not line.startswith("#")]
            if len(rows) != 1 or not 0 < budget <= ACCEPTANCE_BYTES:
                return 409, {"error": {"message": "acceptance plan not uniquely scoped"}}
            cols = rows[0].split("\t")
            if len(cols) != 6 or cols[:4] != [str(scope[k]) for k in ("dev", "ino", "size", "mtime_ns")] or cols[5] != scope["path"]:
                return 409, {"error": {"message": "acceptance plan identity changed"}}
        evict_bin = self._binary("fbr_evict")
        rdir = self.home / "receipts"
        rdir.mkdir(parents=True, exist_ok=True)
        receipt = rdir / f"{datetime.datetime.now().strftime('%Y%m%d-%H%M%S')}-{lease}.jsonl"
        r = self.run([evict_bin, "--plan", plan["tsv"], "--budget-gib", f"{budget / GIB:.17g}", "--max-seconds", "120",
                      "--receipt", str(receipt), "--execute", "--lease", lease],
                     capture_output=True, text=True, timeout=180)
        lines = [json.loads(x) for x in receipt.read_text(encoding="utf-8").splitlines() if x.strip()] if receipt.exists() else []
        end = next((x for x in reversed(lines) if x.get("type") == "evict_end"), None)
        if end is None:
            return 500, {"error": {"message": "reclaim left no receipt: " + (r.stderr or "")[-300:]}}
        files = [x for x in lines if x.get("type") == "file"]
        observation = reclaim_observation(lines)
        requested = end.get("requested_bytes")
        budget_status = request_budget_status(budget, requested, files)
        return 200, {
            "lease": lease, "receipt": receipt.name, "stop": end["stop"], "observedAt": _now_iso(),
            "filesInvalidated": sum(1 for x in files if x.get("action") == "INVALIDATED"),
            "filesSkipped": sum(1 for x in files if x.get("action", "").startswith("SKIP")),
            "requestedBudgetBytes": budget,
            "requestedInvalidationBytes": requested,
            "requestBudgetStatus": budget_status,
            "freedByFileBytes": sum(x.get("freed_bytes", 0) for x in files),
            "freedByFileMeaning": "FILE_MAPPING_RESIDENCY_NOT_NET_PHYSICAL_FREE",
            **observation,
            "aborted": budget_status == "FAIL" or end["stop"].startswith(("ABORT", "PRECHECK")),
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

    @staticmethod
    def _strata_wired(procs):
        """Strata's own wired bytes (its GPU keep-alive holds its Metal memory wired up to 120 s after a request)."""
        w = [p.get("wired_bytes", 0) for p in procs
             if "strata" in ((p.get("comm") or "") + " " + os.path.basename(p.get("path") or "")).lower()]
        return max(w) if w else None

    def last_census(self):
        """The Monitor's memoryCensus: the summary of the newest census (plan, admission, run or census), with its age.
        None when no census ran since the server started."""
        c = getattr(self, "_census", None)
        return None if not c else {**c["summary"], "ageS": round(self.clock() - c["at"], 1)}

    def census(self, body=None):
        """POST /mac-memory/census: count the file cache by owner class now.  Read-only for memory (mmap + mincore of
        each file, no data read, nothing released); it also refreshes the reclaim plan, which expires as before."""
        if self.platform != "darwin":
            return 404, {"error": {"message": "the file-cache census is only available on macOS"}}
        if not self._lock.acquire(blocking=False):
            return 409, {"error": {"message": "a reclaim plan or reclaim is already running"}}
        try:
            code, out = self._plan_locked()
            if code != 200:
                return code, out
            return 200, self.last_census()
        except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as e:
            return 500, {"error": {"message": f"census failed: {e}"}}
        finally:
            self._lock.release()

    def admission_now(self, body=None):
        """POST /mac-memory/admission: read-only.  The admission of a job (default H3) from a fresh VM sample and the
        file-cache classes of the last census when it is under PLAN_TTL old, or of a new census when census is true."""
        if self.platform != "darwin":
            return 404, {"error": {"message": "memory admission is only available on macOS"}}
        body = body if isinstance(body, dict) else {}
        if not self._lock.acquire(blocking=False):
            return 409, {"error": {"message": "a reclaim is already running"}}
        try:
            cfg = self.protect_config()
            acfg = dict(cfg.get("admission") or {})
            if type(body.get("needBytes")) is int and 0 < body["needBytes"] <= 1 << 40:
                acfg["needBytes"] = body["needBytes"]
            classes, age = None, None
            if body.get("census") is True:
                code, plan = self._plan_locked()
                if code != 200:
                    return code, plan
            if self._plan and self.clock() - self._plan["at"] <= PLAN_TTL:
                classes, age = self._plan.get("classes"), round(self.clock() - self._plan["at"], 1)
            vm, procs = self._procs_snapshot()
            out = admission(vm, classes, acfg, self._strata_wired(procs))
            out["censusAgeS"] = age
            out["observedAt"] = _now_iso()
            return 200, out
        except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as e:
            return 500, {"error": {"message": f"admission failed: {e}"}}
        finally:
            self._lock.release()

    def run_all(self, body, idle_factory=None):
        """Release idle known AI programs, then drop clean unused file cache. Nothing safe to release: 0 bytes, 200.
        goal "h3" (default): drop only what the H3 admission still needs (its gap on free + speculative + purgeable,
        plus a margin), oldest files first; goal "all": the whole clean unused pool; goal "control": the same census,
        plan and measurements with nothing released (the control arm of an A/B, fbr/fbr_ab.py).
        R2: the receipt also carries the VM ledger at T0 and T2 and a provisional verdict (reclaim_verdict.py);
        finalize() adds the settled T3 verdict 60 s and 300 s later."""
        if self.platform != "darwin":
            return 404, {"error": {"message": "memory reclaim is only available on macOS"}}
        if not isinstance(body, dict) or body.get("confirm") != RUN_CONFIRM:
            return 400, {"error": {"message": f"confirm must be {RUN_CONFIRM}"}}
        goal = body.get("goal", "h3")
        if goal not in GOALS:
            return 400, {"error": {"message": "goal must be h3, all or control"}}
        # R2 acceptance: cap the file-cache budget, and leave programs alone, so an A/B pair moves only its fixture
        cap = body.get("budgetBytes")
        if cap is not None and (type(cap) is not int or not 0 < cap <= 1 << 40):
            return 400, {"error": {"message": "budgetBytes must be a positive integer"}}
        release_programs = body.get("releasePrograms", True)
        if type(release_programs) is not bool:
            return 400, {"error": {"message": "releasePrograms must be true or false"}}
        if self._acceptance_only and (goal not in ("control", "all") or (goal == "all" and (release_programs or cap != ACCEPTANCE_BYTES))):
            return 409, {"error": {"message": "acceptance only: control or fixture-limited all"}}
        if not self._lock.acquire(blocking=False):
            return 409, {"error": {"message": "a reclaim is already running"}}
        t0 = self.clock()
        stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        lease = "run-" + stamp
        for n in range(2, 1000):                        # R2: two runs in one second never share (or overwrite) a receipt
            if not (self.home / "receipts" / f"{stamp}-{lease}.jsonl").exists():
                break
            lease = f"run-{stamp}-{n}"
        log = []
        adm_before = None
        self._after_classes = None
        try:
            vm0, _ = self._procs_snapshot()
            log.append({**(vm0 or {"ok": 0}), "type": "vm", "tag": "run_before"})
            from serve.server_parts.idle_ai_reclaim import IdleAiReclaim
            idle = (idle_factory or IdleAiReclaim)(snapshot=self._procs_snapshot, run=self.run)
            cands, skipped, _, _ = idle.survey()
            if goal == "control":                       # the control arm releases nothing
                cands, skipped = [], []
            elif not release_programs:
                skipped = [dict(e, reason="NOT_ASKED") for e in cands] + list(skipped)
                cands = []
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
                    adm_before = plan.get("admission")
                    budget = plan["candidateBytes"] if goal == "all" else (adm_before or {}).get("reclaimBudgetBytes", 0)
                    if goal == "control":
                        budget = 0
                    elif cap is not None:
                        budget = min(budget, cap)
                        file_cache["budgetCapBytes"] = cap
                    file_cache["candidateBytes"] = plan["candidateBytes"]
                    file_cache["budgetBytes"] = budget
                    if goal == "control":
                        file_cache["stop"] = "CONTROL_NO_RELEASE"
                    elif plan["candidateBytes"] > 0 and budget <= 0:
                        file_cache["stop"] = "NOT_NEEDED_FOR_GOAL"
                    elif budget > 0:
                        p = self._plan
                        self._plan = None
                        code, res = self._evict_locked(p, budget, lease + "-files")   # its own receipt, never the run's
                        if code == 200:
                            file_cache.update({k: res[k] for k in ("freedByFileBytes", "filesInvalidated", "stop", "receipt", "requestedInvalidationBytes", "requestBudgetStatus", "aborted")})
                        else:
                            file_cache["stop"] = "EVICT_FAILED: " + res.get("error", {}).get("message", "")[:200]
                        # the classes of that census, less what was dropped, for the admission after the run
                        classes = dict(p.get("classes") or {})
                        cc = dict(classes.get("C") or {})
                        cc["resident_gib"] = max(0.0, float(cc.get("resident_gib", 0)) - file_cache["freedByFileBytes"] / GIB)
                        classes["C"] = cc
                        self._after_classes = classes
            log.append({"type": "file_cache", **file_cache})
            vm1, procs1 = self._procs_snapshot()
            log.append({**(vm1 or {"ok": 0}), "type": "vm", "tag": "run_after"})
            acfg = self.protect_config().get("admission")
            after_classes = getattr(self, "_after_classes", None) or (self._plan or {}).get("classes")
            self._after_classes = None
            adm_after = admission(vm1, after_classes, acfg, self._strata_wired(procs1))
            before, after = self._free(vm0), self._free(vm1)
            released_programs = sum(p.get("releasedBytes", 0) for p in programs)
            windows = self._evict_windows(file_cache.get("receipt"))
            r2 = reclaim_verdict.verdict(vm0, vm1, "T2", windows=windows, owner_releases=self._owner_releases(programs),
                                         requested_bytes=file_cache.get("budgetBytes"),
                                         pressures=[(vm_mid or {}).get("pressure")], control=goal == "control")
            for phase, v in (("T0", vm0), ("T2", vm1)):
                led = reclaim_verdict.public_ledger(reclaim_verdict.ledger(v), phase)
                if led:
                    log.append(led)
            log.append(r2)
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
                "goal": goal,
                "releasePrograms": release_programs,
                "acceptanceOnly": self._acceptance_only,
                "admissionBefore": adm_before,
                "admissionAfter": adm_after,
                "verdictR2": r2,
                "finalizeAfterS": {k: v for k, v in SETTLE_S.items()},
            }
            rdir = self.home / "receipts"
            rdir.mkdir(parents=True, exist_ok=True)
            receipt = rdir / f"{stamp}-{lease}.jsonl"
            log.append({"type": "run_end", "endedAtEpoch": self.wall(), **{k: v for k, v in out.items()
                                              if k not in ("programs", "skipped", "fileCache", "admissionBefore",
                                                           "admissionAfter", "verdictR2", "finalizeAfterS")}})
            log.append({"type": "admission", "before": adm_before, "after": adm_after})
            receipt.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in log), encoding="utf-8")
            out["receipt"] = receipt.name
            return 200, out
        except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as e:
            return 500, {"error": {"message": f"reclaim failed: {e}"}}
        finally:
            self._lock.release()

    # ---- R2: receipts that tell a real release from pages changing bucket ------------------------------------------
    def _read_receipt(self, name):
        if not name or not isinstance(name, str) or "/" in name or "\\" in name or not name.endswith(".jsonl"):
            return []
        path = self.home / "receipts" / name
        try:
            return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
        except (OSError, ValueError):
            return []

    def _evict_windows(self, name):
        return [x for x in self._read_receipt(name) if x.get("type") == "file"]

    @staticmethod
    def _owner_releases(programs):
        return [{"bytes": int(p.get("releasedBytes") or 0), "result": "DONE"} for p in programs
                if type(p.get("releasedBytes")) is int and p["releasedBytes"] > 0]

    def _refill(self, windows):
        """Bytes of the files this run invalidated that are back in the page cache now (fbr_census, read-only: it maps
        and asks mincore, never reads the data, so measuring cannot cause the refill).  None if not measurable."""
        paths = sorted({w["path"] for w in windows if w.get("action") == "INVALIDATED" and isinstance(w.get("path"), str)
                        and "\n" not in w["path"]})
        if not paths:
            return 0
        run_dir = self.home / "last"
        run_dir.mkdir(parents=True, exist_ok=True)
        lst = run_dir / "refill.txt"
        lst.write_text("".join(p + "\n" for p in paths), encoding="utf-8")
        r = self.run([self._binary("fbr_census"), "--files-from", str(lst), "--min-mib", "0", "--budget-s", "30",
                      "--walk-budget-s", "0"], capture_output=True, text=True, timeout=60)
        if r.returncode != 0:
            return None
        want, seen, total = set(paths), set(), 0
        for line in (r.stdout or "").splitlines():
            try:
                x = json.loads(line)
            except ValueError:
                return None
            if x.get("type") == "file" and x.get("path") in want and x["path"] not in seen:
                seen.add(x["path"])
                total += int(x.get("resident_bytes") or 0)
        return total if seen == want else None          # a file the census could not look at: not measured

    def finalize(self, body):
        """POST /mac-memory/reclaim/finalize {"receipt": "<run receipt>", "phase": "T3_60" | "T3_300"}: the settled
        verdict of a finished run.  Read-only: a VM sample and a mincore census of the files the run invalidated (are
        they back?).  The caller asks once the phase's time has passed; nothing polls in the background."""
        if self.platform != "darwin":
            return 404, {"error": {"message": "memory reclaim is only available on macOS"}}
        body = body if isinstance(body, dict) else {}
        name, phase = body.get("receipt"), body.get("phase", "T3_60")
        if not isinstance(name, str) or not RUN_RECEIPT.fullmatch(name):
            return 400, {"error": {"message": "receipt must be the name of a run receipt"}}
        if phase not in SETTLE_S:
            return 400, {"error": {"message": "phase must be T3_60 or T3_300"}}
        if not self._lock.acquire(blocking=False):
            return 409, {"error": {"message": "a reclaim is already running"}}
        try:
            lines = self._read_receipt(name)
            end = next((x for x in lines if x.get("type") == "run_end"), None)
            vm0 = next((x for x in lines if x.get("type") == "vm" and x.get("tag") == "run_before"), None)
            fc = next((x for x in lines if x.get("type") == "file_cache"), {}) or {}
            if end is None or vm0 is None:
                return 404, {"error": {"message": "no such run receipt"}}
            if any(x.get("type") == "verdict" and x.get("phase") == phase for x in lines):
                return 409, {"error": {"message": f"{phase} is already in this receipt"}}
            ended = end.get("endedAtEpoch")
            if not isinstance(ended, (int, float)):
                return 409, {"error": {"message": "this receipt predates R2 and cannot be finalized"}}
            wait = SETTLE_S[phase] - (self.wall() - ended)
            if wait > 0:
                return 409, {"error": {"message": f"too early for {phase}: ask again in {int(wait) + 1} s"},
                             "retryAfterS": int(wait) + 1}
            vm3, _ = self._procs_snapshot()
            windows = self._evict_windows(fc.get("receipt"))
            refill = self._refill(windows)
            programs = [x for x in lines if x.get("type") == "program"]
            v = reclaim_verdict.verdict(vm0, vm3, phase, windows=windows, owner_releases=self._owner_releases(programs),
                                        refill_bytes=refill or 0, requested_bytes=fc.get("budgetBytes"),
                                        control=end.get("goal") == "control")
            if refill is None and v["verdict"] not in ("NOT_VERIFIED", "CONTROL", "NO_SAFE_TARGET", "CLASSIFICATION_SHIFT"):
                v = {**v, "verdict": "NOT_VERIFIED", "reason": "could not measure whether the invalidated files came back"}
            v["settledAfterS"] = round(self.wall() - ended, 1)
            add = [x for x in (reclaim_verdict.public_ledger(reclaim_verdict.ledger(vm3), phase),) if x] + [v]
            with open(self.home / "receipts" / name, "a", encoding="utf-8") as f:
                f.write("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in add))
            return 200, {"receipt": name, "observedAt": _now_iso(), **{k: v[k] for k in v if k != "type"}}
        except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as e:
            return 500, {"error": {"message": f"finalize failed: {e}"}}
        finally:
            self._lock.release()


mac_filebacked_reclaim = MacFileBackedReclaim()
