#!/usr/bin/env python3
"""Reference model for Census & Reclaim R2 (pure arithmetic, no I/O, no side effects).

This is the specification in code for docs/research/filebacked-census-reclaim-r2/02 and 05: how census records are
deduplicated and classified, how the host ledger is split without counting a page twice, and how a reclaim receipt is
judged.  It reads nothing from the machine.  The product code (fbr_plan.py, mac_filebacked_reclaim.py) should match
these functions; the tests in test_census_r2_ref.py are the acceptance cases.

Units: bytes.  A "vm" sample is a dict with keys total, strictFree, speculative, fileBacked, anonymous, wired,
compressor, other, swapouts, pressure (fbr vm line / mac_memory_ledger, converted to bytes).
"""

GIB = 1 << 30
MIB = 1 << 20
PAGE = 16384
MODEL_SUFFIXES = (".gguf", ".safetensors", ".strata", ".bin", ".mlpackage", ".pt")
MODEL_MIN_BYTES = 256 * MIB
OCCUPIED_BUCKETS = ("fileBacked", "anonymous", "wired", "compressor", "other")
RECLAIMABLE = ("IDLE_MODEL", "GENERAL_CACHE")
ACTIVE_STATES = ("ACTIVE", "ACTIVE_CLOSED", "POISON")


# ---- census ------------------------------------------------------------------------------------------------------
def dedupe(records):
    """records: census file/region records.  One entry per (dev, ino); a record that could not be opened
    (access REGION_ONLY) contributes the maximum region-resident count seen for its VM object (a lower bound).
    Users are merged.  APFS clones are different inodes and stay separate (they have separate page caches)."""
    out = {}
    for r in records:
        key = (r["dev"], r["ino"])
        cur = out.get(key)
        if cur is None:
            cur = dict(r)
            cur["users"] = list(r.get("users", []))
            cur.setdefault("access", "OPENED")
            out[key] = cur
            continue
        cur["users"] += [u for u in r.get("users", []) if u not in cur["users"]]
        if r.get("access", "OPENED") == "OPENED" and cur.get("access") != "OPENED":
            keep_users = cur["users"]
            cur.update(r)
            cur["users"] = keep_users
        elif cur.get("access") == "REGION_ONLY" and r.get("access") == "REGION_ONLY":
            cur["resident_bytes"] = max(cur.get("resident_bytes", 0), r.get("resident_bytes", 0))
    return list(out.values())


def owners_by_file(manifests, now_pid_start):
    """manifests: strata.memowner/1 documents.  now_pid_start: {pid: (startSec, startUsec)} of live processes.
    A manifest whose owner is not alive with the same start time is void (returns nothing for it)."""
    by = {}
    for m in manifests:
        o = m.get("owner", {})
        if now_pid_start.get(o.get("pid")) != (o.get("startSec"), o.get("startUsec")):
            continue
        for res in m.get("resources", []):
            if res.get("kind") == "model_file":
                by[(res["dev"], res["ino"])] = res
    return by


def is_model_like(f):
    p = (f.get("path") or "").lower()
    return f.get("size", 0) >= MODEL_MIN_BYTES and p.endswith(MODEL_SUFFIXES)


def classify(f, owners, cfg=None):
    cfg = cfg or {}
    if f.get("system"):
        return "SYSTEM"
    if f.get("access") == "REGION_ONLY":
        return "REGION_ONLY"
    res = owners.get((f["dev"], f["ino"]))
    if res is not None and res.get("state") in ACTIVE_STATES:
        return "ACTIVE_MODEL"
    p = f.get("path") or ""
    users = f.get("users", [])
    names = [n.lower() for n in cfg.get("protected_process_names", [])]
    if any(p.startswith(x) for x in cfg.get("protected_path_prefixes", [])):
        return "PROTECTED"
    if any(any(n in (u.get("name") or "").lower() for n in names) for u in users):
        return "PROTECTED"
    if any(p.startswith(x) for x in cfg.get("h3_warm_path_prefixes", [])):
        return "H3_WARM"
    if any(u.get("mapped") for u in users):
        return "OTHER_ACTIVE"
    if any(u.get("write_open") for u in users):
        return "WRITE_OPEN"
    if users:
        return "OPEN_RO"
    if f.get("modified_bytes", 0) > 0:
        return "DIRTY"
    if res is not None and res.get("state") == "IDLE":
        return "IDLE_MODEL"
    if is_model_like(f) or f.get("known_model"):
        return "IDLE_MODEL"
    return "GENERAL_CACHE"


def ledger(vm, files, owners, sample_state, cfg=None):
    """Splits the host file-backed count without counting a page twice.  -> dict.
    sample_state QUIESCENT: the GPU has been idle long enough that model pages are pageable again (E-W1), so
    unattributed is exact.  ACTIVE: model pages may be wired, unattributed is an interval."""
    files = dedupe(files)
    classes = {}
    for f in files:
        c = classify(f, owners, cfg)
        f["class"] = c
        b = classes.setdefault(c, {"residentBytes": 0, "files": 0})
        b["residentBytes"] += f.get("resident_bytes", 0)
        b["files"] += 1
    seen = sum(f.get("resident_bytes", 0) for f in files if f["class"] != "REGION_ONLY")
    region_only = classes.get("REGION_ONLY", {}).get("residentBytes", 0)
    fb, wired = vm["fileBacked"], vm["wired"]
    if sample_state == "QUIESCENT":
        u = fb - seen
        low = high = max(0, u)
        flag = "WIRED_FILE_PAGES_PRESENT" if u < 0 else None
    else:
        low = max(0, fb - seen)
        high = fb - max(0, seen - wired)
        flag = None
    return {
        "sampleState": sample_state, "classes": classes,
        "candidateBytes": sum(classes.get(k, {}).get("residentBytes", 0) for k in RECLAIMABLE),
        "unattributed": {"lowBytes": low, "highBytes": max(low, high)},
        "regionOnlyBytes": region_only,
        "coverageRatio": None if sample_state != "QUIESCENT" or fb <= 0 else round(min(1.0, seen / fb), 4),
        "flag": flag,
    }


# ---- receipts ----------------------------------------------------------------------------------------------------
def occupied(vm):
    return vm["total"] - vm["strictFree"] - vm["speculative"]


def shift_bytes(a, b):
    """Pages that changed bucket without leaving the occupied set: each moved page is counted out of one bucket and
    into another, hence the half."""
    moved = sum(abs(b[k] - a[k]) for k in OCCUPIED_BUCKETS)
    return max(0, (moved - abs(occupied(b) - occupied(a))) // 2)


def verdict(t0, t3, windows=(), owner_releases=(), refill_bytes=0, requested_bytes=None, pressures=(1,),
            ab_effects=None):
    """t0, t3: vm samples (medians of the T0 and T3_300 windows).  windows: per-window residency drop records
    ({'residentBefore','residentAfter'}).  owner_releases: [{'bytes', 'result'}].  ab_effects: list of
    (real_T - real_C) from paired control/treatment runs, or None for a single production run.  -> dict."""
    drop = sum(max(0, w["residentBefore"] - w["residentAfter"]) for w in windows)
    declared = sum(r.get("bytes", 0) for r in owner_releases if r.get("result") == "DONE")
    acted = drop + declared
    real = occupied(t0) - occupied(t3)
    shift = shift_bytes(t0, t3)
    d_swap = t3["swapouts"] - t0["swapouts"]
    d_comp = t3["compressor"] - t0["compressor"]
    out = {"realReleaseBytes": real, "classificationShiftBytes": shift, "windowResidencyDropBytes": drop,
           "ownerReleasedBytes": declared, "refilledBytes": refill_bytes, "swapoutsDelta": d_swap,
           "compressorDeltaBytes": d_comp}
    if any(p not in (1, 2, 4) for p in pressures) or t0.get("pressure") is None or t3.get("pressure") is None:
        return {**out, "verdict": "NOT_VERIFIED", "reason": "pressure unknown"}
    if requested_bytes is not None and drop > requested_bytes + PAGE:
        return {**out, "verdict": "OVER_BUDGET"}
    if acted == 0:
        if shift >= GIB and abs(real) < max(GIB, shift // 20):
            return {**out, "verdict": "CLASSIFICATION_SHIFT", "note": "nothing was acted on; buckets moved"}
        return {**out, "verdict": "NO_SAFE_TARGET"}
    if any(p != 1 for p in pressures):
        return {**out, "verdict": "NOT_VERIFIED", "reason": "pressure left normal during the run"}
    if refill_bytes >= acted // 2:
        return {**out, "verdict": "REFILLED"}
    free_gain = (t3["strictFree"] + t3["speculative"]) - (t0["strictFree"] + t0["speculative"])
    if free_gain > 0 and (d_swap > 0 or d_comp >= free_gain // 2):
        return {**out, "verdict": "PAID_BY_COMPRESSION"}
    if real < max(256 * MIB, acted // 2):
        if shift >= GIB:
            return {**out, "verdict": "CLASSIFICATION_SHIFT"}
        return {**out, "verdict": "NOT_VERIFIED", "reason": "release smaller than half of what was acted on"}
    if d_comp > 256 * MIB:
        return {**out, "verdict": "PAID_BY_COMPRESSION"}
    if ab_effects is None:
        return {**out, "verdict": "REAL_RELEASE_SINGLE", "note": "single run: needs the paired A/B before it counts"}
    if len(ab_effects) < 2 or min(ab_effects) <= 0:
        return {**out, "verdict": "NOT_VERIFIED", "reason": "A/B pairs missing or not all positive"}
    eff = sorted(ab_effects)
    return {**out, "verdict": "REAL_RELEASE", "abEffectMedianBytes": eff[len(eff) // 2],
            "abEffectMinBytes": eff[0], "abEffectMaxBytes": eff[-1]}
