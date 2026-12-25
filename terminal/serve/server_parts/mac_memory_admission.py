"""Memory admission for a large GPU job beside a resident Strata (Darwin). R5. Pure arithmetic: no tool, no side effect.

The old gate asked one thing: strict free (vm_stat "Pages free") >= the job's need (H3: 2373718 x 16 KiB = 36.22 GiB,
AI-Movies-go native_video_capacity.go).  Strict free is the wrong single test on macOS: a page of clean file cache is
given to a new allocation as soon as the kernel needs it, and a 22-frame H3 run leaves ~25 GiB of exactly that behind.
But not every file-backed page is available either:

  vm.vm_page_filecache_min  macOS keeps this much file cache (~27-29 % of RAM on a 128 GB Mac).  Below it, the kernel
                            compresses (then swaps) anonymous memory - Strata's K/V among it - instead of dropping file
                            cache.  So the kernel frees, on its own, only the file cache ABOVE that floor.
  in-use file pages         files mapped or open by a running program (Strata's model, an app's database) are not
                            counted: dropping them only moves the cost to that program's next page fault.
  wired                     never available.  Strata's GPU keep-alive (engine/metal/src/mtl_rt.mm) keeps its Metal
                            allocations wired for 120 s after the last command buffer and pauses under pressure; when
                            it ends, those pages are still resident (anonymous K/V, the model's file pages), just no
                            longer pinned: it changes what CAN be compressed, not what is free.

Sources, in the order a job would get them:
  now         free + speculative (read-ahead, given first) + purgeable (volatile objects; emptied first)
  kernel      clean file cache above the floor and not in use                       (no action, no compression)
  reclaim     Reclaim's clean, unmapped, unopened files (msync MS_INVALIDATE)       (works below the floor too)
  compress    a bounded allowance of normal compression / swap, only while pressure is normal
memoryVerdict: READY_NOW, READY_KERNEL_DROPS_CACHE, READY_AFTER_RECLAIM, READY_WITH_COMPRESSION, NOT_ENOUGH,
BLOCKED_PRESSURE, NOT_MEASURED.  verdict: the same, unless strictFreeGate (default, because Director's preflight and
H3's own guard still read strict free): then READY_NOW needs strict free >= need, READY_AFTER_RECLAIM needs Reclaim's
pool to close the strict gap, and otherwise NOT_ENOUGH_FOR_STRICT_GATE.  The figures are an admission model, not a promise: the job's own run decides, which is
why the Monitor measures before, during and after it (docs/MAC-FILEBACKED-RECLAIM.zh-en.md, R5).
"""

GIB = 1 << 30
H3_NEED_BYTES = 2373718 * 16384               # AI-Movies-go native_video_capacity.go nativeVideoMinFreePages
DEFAULTS = {
    "needBytes": H3_NEED_BYTES,
    "compressAllowanceBytes": 6 * GIB,          # physical memory the job may win by normal compression / swap
    "reclaimMarginBytes": 2 * GIB,              # Reclaim drops this much more than the computed gap
    "maxCompressorShare": 0.12,                 # no compression allowance once the compressor holds this share of RAM
    # The gates in use today (Director's preflight, H3's own guard) read STRICT free.  While they do, "verdict" says
    # whether such a gate would pass now or after Reclaim; "memoryVerdict" is the wider model below.  False: the two
    # are the same (for a caller that uses the wider model itself).
    "strictFreeGate": True,
}
IN_USE_CLASSES = ("P", "W", "M", "B", "O", "D", "X", "R")   # fbr_plan.py: protected, H3-warm, mapped, written, open, dirty; R2: system and region-only files are mapped by running programs


def _pages(vm, key):
    v = vm.get(key)
    return v * vm["page"] if type(v) is int and v >= 0 else None


def vm_bytes(vm):
    """The page counts fbr_common.h prints, in bytes (None where a count is missing)."""
    if not isinstance(vm, dict) or vm.get("ok") != 1 or type(vm.get("page")) is not int or vm["page"] <= 0:
        return None
    out = {k: _pages(vm, k + "_pages") for k in ("strict_free", "speculative", "purgeable", "file_backed", "anonymous",
                                                  "wired", "compressor", "inactive", "filecache_min")}
    out["total"] = int(vm.get("total_gib", 0) * GIB) if vm.get("total_gib") else None
    out["pressure"] = vm.get("pressure")
    out["swapouts"] = vm.get("swapouts")
    return out


def admission(vm, classes=None, cfg=None, strata_wired_bytes=None):
    """vm: an fbr vm line.  classes: fbr_plan summary "classes" ({"C": {"resident_gib": ..}, ...}) from a census of
    this moment, or None when no census was taken (then nothing is counted from the file cache).  -> dict."""
    c = dict(DEFAULTS, **(cfg or {}))
    need = int(c["needBytes"])
    b = vm_bytes(vm)
    base = {"profile": c.get("profile", "h3"), "needBytes": need, "model": "R5 admission (free + clean file cache above "
            "the floor + Reclaim + bounded compression)", "strictFreeBytes": None if b is None else b["strict_free"]}
    if b is None or b["strict_free"] is None:
        return {**base, "verdict": "NOT_MEASURED", "reason": "no VM sample"}
    now = b["strict_free"] + (b["speculative"] or 0) + (b["purgeable"] or 0)
    floor = b["filecache_min"] or 0
    fb = b["file_backed"] or 0
    if classes is None:
        in_use = None
        c_bytes = 0
    else:
        g = lambda k: int(float((classes.get(k) or {}).get("resident_gib", 0)) * GIB)
        in_use = sum(g(k) for k in IN_USE_CLASSES)
        c_bytes = g("C")
    # file cache the kernel drops by itself: above the floor, not in use; with no census, the in-use part is unknown
    # and the whole file cache is treated as in use (nothing counted)
    free_file = 0 if in_use is None else max(0, fb - in_use)
    kernel = max(0, min(free_file, fb - floor)) if floor else 0
    after_fb = fb - c_bytes
    after_reclaim = now + c_bytes + (max(0, min(free_file - c_bytes, after_fb - floor)) if floor and in_use is not None else 0)
    total = b["total"] or 0
    comp_ok = b["pressure"] == 1 and (not total or (b["compressor"] or 0) <= c["maxCompressorShare"] * total)
    allowance = int(c["compressAllowanceBytes"]) if comp_ok else 0
    out = {**base,
           "nowBytes": now, "kernelDropsBytes": kernel, "reclaimCandidateBytes": c_bytes,
           "afterReclaimBytes": after_reclaim, "compressAllowanceBytes": allowance,
           "fileCacheFloorBytes": floor or None, "fileBackedBytes": fb, "fileInUseBytes": in_use,
           "wiredBytes": b["wired"], "strataWiredBytes": strata_wired_bytes,
           "compressorBytes": b["compressor"], "pressureLevel": b["pressure"],
           "censusTaken": classes is not None}
    # what Reclaim should drop: the gap to the need on STRICT free (what Director's preflight and H3's own guard
    # read), never more than the clean unused pool.  Dropping clean, unmapped cache - speculative read-ahead included,
    # as an H3 text encoder leaves 22 GiB of it - costs nothing, and those gates then see the memory as free.
    gap_strict = max(0, need - b["strict_free"])
    out["reclaimBudgetBytes"] = 0 if gap_strict == 0 or c_bytes == 0 else min(c_bytes, gap_strict + int(c["reclaimMarginBytes"]))
    if b["pressure"] != 1:
        memory = "BLOCKED_PRESSURE"
    elif now >= need:
        memory = "READY_NOW"
    elif now + kernel >= need:
        memory = "READY_KERNEL_DROPS_CACHE"
    elif after_reclaim >= need:
        memory = "READY_AFTER_RECLAIM"
    elif after_reclaim + allowance >= need:
        memory = "READY_WITH_COMPRESSION"
    else:
        memory = "NOT_ENOUGH"
    out["memoryVerdict"] = memory
    verdict = memory
    if c["strictFreeGate"] and memory != "BLOCKED_PRESSURE":
        # 2026-12-24 on-device: right after H3, strict free 16.1 GiB with 24.5 GiB of read-ahead read as READY_NOW,
        # but H3's guard (strict free >= 36.22 GiB) would have refused.  Here only strict free counts as "now", and
        # Reclaim's pool is what can close the gap.
        strict = b["strict_free"]
        if strict >= need:
            verdict = "READY_NOW"
        elif strict + c_bytes >= need:
            verdict = "READY_AFTER_RECLAIM"
        else:
            verdict = "NOT_ENOUGH_FOR_STRICT_GATE"
    out["verdict"] = verdict
    out["strictFreeGate"] = bool(c["strictFreeGate"])
    out["admit"] = verdict.startswith("READY")
    out["shortBytes"] = max(0, need - (after_reclaim + allowance))
    if strata_wired_bytes and strata_wired_bytes > 4 * GIB:
        out["note"] = ("Strata's Metal memory is wired (its GPU keep-alive holds it for up to 120 s after the last "
                       "request); it becomes compressible, not free, when that ends.")
    return out
