"""Reclaim R2 verdict: was memory really given back, or did pages only change bucket?  Pure arithmetic, no I/O.

macOS counts a file page as "File-backed" only while it is on a pageable queue (xnu osfmk/kern/host.c:
external_page_count = vm_page_pageable_external_count); vm_page_wire() takes it off those queues and it is counted as
Wired instead.  Metal pins Strata's no-copy model pages and its GPU buffers while the GPU works and lets them go when
it is idle, so File-backed and Wired swing by tens of GiB with no page freed (Mac Studio, 2026-12-25: File-backed
61.15 -> 15.58 GiB, Wired 4.76 -> 69.49 GiB, strict free 17.55 -> 17.06 GiB).  A drop of File-backed is therefore no
evidence of reclaim.  The one figure that does not depend on the buckets is

    occupied O = total - strict free - speculative

and a real release is a fall of O that is still there after the system settles (phase T3), not paid for by the
compressor or swap, and not read back.  A single run can only be REAL_RELEASE_SINGLE; REAL_RELEASE needs paired control
runs (fbr/fbr_ab.py).  Design: docs/research/filebacked-census-reclaim-r2/05_RECLAIM_AUTH_RECEIPT.zh-TW.md; the
reference model and its cases: docs/research/filebacked-census-reclaim-r2/reference/.
"""

GIB = 1 << 30
MIB = 1 << 20
BUCKETS = ("fileBacked", "anonymous", "wired", "compressor", "other")
_PAGES = {"strictFree": "strict_free_pages", "speculative": "speculative_pages", "fileBacked": "file_backed_pages",
          "anonymous": "anonymous_pages", "wired": "wired_pages", "compressor": "compressor_pages"}
_LIMIT = (1 << 53) - 1
SCHEMA = "strata.reclaim-receipt/2"


def ledger(vm):
    """An fbr vm line (fbr_common.h fbr_print_vm_json) -> byte buckets, or None when anything is missing.
    total comes from total_gib (printed to 1 MiB); it is the same in every sample of one Mac, so it cancels in every
    difference used below."""
    if not isinstance(vm, dict) or vm.get("ok") != 1:
        return None
    page = vm.get("page")
    if type(page) is not int or page not in (4096, 16384):
        return None
    out = {}
    for k, key in _PAGES.items():
        v = vm.get(key)
        if type(v) is not int or not 0 <= v <= _LIMIT // page:
            return None
        out[k] = v * page
    total = vm.get("total_bytes")
    if type(total) is not int:
        tg = vm.get("total_gib")
        if not isinstance(tg, (int, float)) or isinstance(tg, bool) or not 0 < tg < 1 << 20:
            return None
        total = int(round(tg * GIB / MIB)) * MIB
    other = total - out["strictFree"] - out["fileBacked"] - out["anonymous"] - out["wired"] - out["compressor"]
    if other < -64 * MIB:                         # counters taken a moment apart can overlap by a few pages
        return None
    out["other"] = max(0, other)
    out["total"] = total
    sw, pr = vm.get("swapouts"), vm.get("pressure")
    if type(sw) is not int or sw < 0 or type(pr) is not int or pr not in (1, 2, 4):
        return None
    out["swapouts"], out["pressure"] = sw, pr
    return out


def occupied(b):
    return b["total"] - b["strictFree"] - b["speculative"]


def shift_bytes(a, b):
    """Bytes that changed bucket without leaving the occupied set (each moved page leaves one bucket and enters
    another, hence the half)."""
    moved = sum(abs(b[k] - a[k]) for k in BUCKETS)
    return max(0, (moved - abs(occupied(b) - occupied(a))) // 2)


def public_ledger(b, phase):
    return None if b is None else {"type": "ledger", "phase": phase, **{k: b[k] for k in (
        "total", "strictFree", "speculative", *BUCKETS, "swapouts", "pressure")}, "occupied": occupied(b)}


def verdict(vm_before, vm_after, phase, windows=(), owner_releases=(), refill_bytes=0, requested_bytes=None,
            pressures=(), control=False):
    """vm_before / vm_after: fbr vm lines (T0 and T2 or T3).  windows: fbr_evict "file" lines (freed_bytes =
    residency drop observed by mincore around each msync window).  owner_releases: [{"bytes", "result"}].
    -> a JSON-ready dict whose "verdict" is one of NOT_VERIFIED, CONTROL, OVER_BUDGET, CLASSIFICATION_SHIFT,
    NO_SAFE_TARGET, REFILLED, PAID_BY_COMPRESSION, REAL_RELEASE_SINGLE."""
    a, b = ledger(vm_before), ledger(vm_after)
    base = {"type": "verdict", "schema": SCHEMA, "phase": phase, "final": phase.startswith("T3")}
    if a is None or b is None:
        return {**base, "verdict": "NOT_VERIFIED", "reason": "a VM sample is missing or incomplete"}
    if a["total"] != b["total"]:
        return {**base, "verdict": "NOT_VERIFIED", "reason": "total memory differs between samples"}
    drop = sum(max(0, int(w.get("freed_bytes") or 0)) for w in windows if w.get("action") == "INVALIDATED")
    declared = sum(max(0, int(r.get("bytes") or 0)) for r in owner_releases if r.get("result") == "DONE")
    acted = drop + declared
    real = occupied(a) - occupied(b)
    shift = shift_bytes(a, b)
    d_swap, d_comp = b["swapouts"] - a["swapouts"], b["compressor"] - a["compressor"]
    out = {**base, "realReleaseBytes": real, "classificationShiftBytes": shift, "windowResidencyDropBytes": drop,
           "ownerReleasedBytes": declared, "refilledBytes": refill_bytes, "swapoutsDelta": d_swap,
           "compressorDeltaBytes": d_comp}
    ps = [p for p in pressures] + [a["pressure"], b["pressure"]]
    if any(p not in (1, 2, 4) for p in ps):
        return {**out, "verdict": "NOT_VERIFIED", "reason": "pressure unknown"}
    if control:
        return {**out, "verdict": "CONTROL", "note": "census and plan only; nothing released (A/B control arm)"}
    if requested_bytes is not None and drop > requested_bytes + 16384:
        return {**out, "verdict": "OVER_BUDGET"}
    if acted == 0:
        if shift >= GIB and abs(real) < max(GIB, shift // 20):
            return {**out, "verdict": "CLASSIFICATION_SHIFT", "note": "nothing was released; pages changed bucket"}
        return {**out, "verdict": "NO_SAFE_TARGET"}
    if any(p != 1 for p in ps):
        return {**out, "verdict": "NOT_VERIFIED", "reason": "memory pressure left normal"}
    if refill_bytes >= acted // 2:
        return {**out, "verdict": "REFILLED"}
    gain = (b["strictFree"] + b["speculative"]) - (a["strictFree"] + a["speculative"])
    if gain > 0 and (d_swap > 0 or d_comp >= gain // 2):
        return {**out, "verdict": "PAID_BY_COMPRESSION"}
    if real < max(256 * MIB, acted // 2):
        if shift >= GIB:
            return {**out, "verdict": "CLASSIFICATION_SHIFT"}
        return {**out, "verdict": "NOT_VERIFIED", "reason": "occupied memory fell by less than half of what was released"}
    if d_comp > 256 * MIB:
        return {**out, "verdict": "PAID_BY_COMPRESSION"}
    return {**out, "verdict": "REAL_RELEASE_SINGLE",
            "note": "one run; it counts as REAL_RELEASE only with paired control runs (fbr/fbr_ab.py)"}


def ab(pairs):
    """pairs: [(control_verdict, treatment_verdict)], each a final (T3) verdict dict from one receipt.  The effect of
    one pair is the treatment's real release minus the control's (background drift cancels).  -> dict."""
    eff = []
    for c, t in pairs:
        if not (isinstance(c, dict) and isinstance(t, dict) and c.get("verdict") == "CONTROL" and c.get("final")
                and t.get("final") and t.get("verdict") == "REAL_RELEASE_SINGLE"):
            return {"verdict": "NOT_VERIFIED", "reason": "each pair needs a final CONTROL and a final REAL_RELEASE_SINGLE"}
        eff.append(t["realReleaseBytes"] - c["realReleaseBytes"])
    if len(eff) < 2:
        return {"verdict": "NOT_VERIFIED", "reason": "at least two control/treatment pairs are needed", "effectsBytes": eff}
    s = sorted(eff)
    if s[0] <= 0:
        return {"verdict": "NOT_VERIFIED", "reason": "not every pair shows a release beyond its control", "effectsBytes": eff}
    return {"verdict": "REAL_RELEASE", "effectsBytes": eff, "effectMedianBytes": s[len(s) // 2],
            "effectMinBytes": s[0], "effectMaxBytes": s[-1]}
