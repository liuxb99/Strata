"""Census R2 summary for the Monitor: file pages by owner class, in bytes, with coverage.  Pure; no I/O.

Built from one fbr_census run after fbr_plan.plan() has set each file's class.  It is the aggregate the Monitor shows
(GET /metrics?memory_ledger=1 -> memoryCensus, POST /mac-memory/census): what kind of file holds the page cache, which
known models are resident, what Reclaim could drop, and how much of the file cache the census could not see.  It never
carries a folder path or a process id: model and candidate names are file names only, a privacy-protected file has no
name at all.  Design: docs/research/filebacked-census-reclaim-r2/02 and 06 (branch research/filebacked-census-reclaim-r2-20261225).

Without an owner manifest from the engine (R2-4, not built yet) "active model" means: a model file (by its extension)
that Strata maps, or that Reclaim protects because Strata runs.  Without an idle-GPU sample the unattributed file cache
is an interval: the census cannot tell file pages in Wired from pageable ones.
"""
import os

GIB = 1 << 30
MODEL_SUFFIXES = (".gguf", ".safetensors", ".strata", ".bin", ".mlpackage", ".pt", ".pth", ".ckpt", ".mlmodelc")
MODEL_MIN_BYTES = 256 << 20
ORDER = ("ACTIVE_MODEL", "IDLE_MODEL", "GENERAL_CACHE", "OTHER_ACTIVE", "OPEN_RO", "WRITE_OPEN", "DIRTY", "PROTECTED",
         "H3_WARM", "SYSTEM", "REGION_ONLY")
STATE = {"ACTIVE_MODEL": "active", "IDLE_MODEL": "idle", "GENERAL_CACHE": "idle", "OTHER_ACTIVE": "active",
         "OPEN_RO": "active", "WRITE_OPEN": "active", "DIRTY": "active", "PROTECTED": "protected", "H3_WARM": "protected",
         "SYSTEM": "protected", "REGION_ONLY": "unknown"}
RECLAIMABLE = ("IDLE_MODEL", "GENERAL_CACHE")


def is_model(f):
    p = (f.get("path") or "").lower()
    return p.endswith(MODEL_SUFFIXES) and (f.get("size") or 0) >= MODEL_MIN_BYTES


def r2_class(f):
    """fbr_plan letter -> R2 class name."""
    c = f.get("class")
    if c == "R":
        return "REGION_ONLY"
    if c == "X":
        return "SYSTEM"
    if c == "P":
        return "ACTIVE_MODEL" if is_model(f) else "PROTECTED"
    if c == "C":
        return "IDLE_MODEL" if is_model(f) else "GENERAL_CACHE"
    return {"W": "H3_WARM", "M": "OTHER_ACTIVE", "B": "WRITE_OPEN", "O": "OPEN_RO", "D": "DIRTY"}.get(c, "PROTECTED")


def owner_label(f, strata_names=("strata",)):
    names = [(u.get("name") or "").lower() for u in f.get("users") or []]
    if any(any(s in n for s in strata_names) for n in names):
        return "Strata"
    if names:
        return "other program"
    return "no process"


def name_of(f):
    if f.get("private") or not f.get("path"):
        return None
    return os.path.basename(f["path"])[:120]


def build(files, summary_line, vm, anon=None, observed_at=None, top=8):
    """files: census file records with "class" (fbr_plan).  summary_line: the census summary.  vm: census_start vm."""
    classes = {k: {"class": k, "state": STATE[k], "residentBytes": 0, "files": 0, "reclaimable": k in RECLAIMABLE}
               for k in ORDER}
    models = {k: [] for k in ("ACTIVE_MODEL", "IDLE_MODEL")}
    cands = []
    for f in files:
        k = r2_class(f)
        b = classes[k]
        b["residentBytes"] += int(f.get("resident_bytes") or 0)
        b["files"] += 1
        if k in models and f.get("resident_bytes"):
            models[k].append({"name": name_of(f), "owner": owner_label(f), "state": STATE[k],
                              "residentBytes": int(f["resident_bytes"]), "sizeBytes": int(f.get("size") or 0)})
        if k in RECLAIMABLE and f.get("resident_bytes"):
            cands.append({"name": name_of(f), "kind": k, "residentBytes": int(f["resident_bytes"])})
    for k, v in models.items():
        v.sort(key=lambda m: -m["residentBytes"])
        classes[k]["models"] = v[:top]
    s = summary_line or {}
    g = lambda key: None if s.get(key) is None else int(round(float(s[key]) * GIB))  # noqa: E731
    fb = None if not vm or vm.get("ok") != 1 else vm.get("file_backed_pages", 0) * vm.get("page", 16384)
    seen = sum(c["residentBytes"] for k, c in classes.items() if k != "REGION_ONLY")
    cov = None
    if fb:
        cov = round((seen + classes["REGION_ONLY"]["residentBytes"]) / fb, 4)
    cands.sort(key=lambda c: -c["residentBytes"])
    return {
        "schema": "strata.memcensus-summary/2", "observedAt": observed_at,
        "sampleState": s.get("sample_state", "UNKNOWN"),
        "fileBackedBytes": fb,
        "classes": [classes[k] for k in ORDER],
        "candidates": {"bytes": sum(classes[k]["residentBytes"] for k in RECLAIMABLE),
                       "files": sum(classes[k]["files"] for k in RECLAIMABLE), "top": cands[:top]},
        "unattributed": {"lowBytes": g("unattributed_low_gib"), "highBytes": g("unattributed_high_gib")},
        "coverage": {"programsTotal": s.get("pids"), "programsDenied": s.get("pids_denied"), "filesOpened": s.get("files"),
                     "openErrors": s.get("open_errors"), "openTimeouts": s.get("open_timeouts"),
                     "regionOnlyFiles": s.get("region_only_files"), "regionOnlyBytes": classes["REGION_ONLY"]["residentBytes"],
                     "systemFiles": s.get("system_files"), "truncatedFiles": s.get("truncated_files"),
                     "seenOverFileBacked": cov},
        "anonymous": None if not anon else {"mallocBytes": anon.get("malloc_bytes"), "gpuIokitBytes": anon.get("gpu_iokit_bytes"),
                                           "otherBytes": anon.get("other_bytes")},
        "cowPrivateBytes": g("cow_private_gib"),
        "notes": ["Resident sizes are measured with mincore; a page Metal has pinned is resident but counted as Wired, "
                  "so seenOverFileBacked can exceed 1 while the GPU works.",
                  "Metal allocation sizes are never added here: Strata's model buffers are the same pages as its files."],
    }
