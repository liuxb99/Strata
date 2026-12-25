#!/usr/bin/env python3
"""fbr_plan.py — classify fbr_census output and write an eviction plan (pure computation, no side effects).

Classes (a file gets the first that applies):
  R  not opened (privacy-protected, denied or timed out): resident from the mapping processes' regions, a lower bound
  X  excluded system path (never candidate; R2: measured when a process maps it)
  P  protected: used (mapped or open) by a protected process, under a protected path prefix, or in the same folder
     as a file a Strata process uses
  W  H3-warm: under an H3 model/checkpoint prefix (keep: H3 will read it again; evicting it only moves the cost)
  M  mapped by an unprotected live process (reclaim only by that owner's normal exit — R3 G3 — then re-census)
  B  open for write by any process
  O  open read-only by an unprotected process (skipped by default: it may be reading it right now)
  D  has modified pages (needs owner fsync; skipped)
  C  clean, unmapped, not open, not protected: eviction candidate
Usage: fbr_plan.py census.jsonl --protect fbr_protect.json [--threshold-gib 36.22] [--margin-gib 2]
                   [--plan-out plan.tsv] [--summary-out plan_summary.json]
"""
import argparse, json, sys

GIB = 1 << 30
H3_REQUIRED_BYTES = 2373718 * 16384   # AI-Movies-go native_video_capacity.go nativeVideoMinFreePages
EXCLUDED = ("/System/", "/usr/", "/bin/", "/sbin/", "/Library/Apple/", "/private/var/vm/",
            "/System/Volumes/VM/", "/System/Volumes/Preboot/", "/private/var/db/dyld/", "/dev/")


def load(path):
    vm, files, summary, host = None, [], None, None
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            o = json.loads(line)
            t = o.get("type")
            if t == "vm" and o.get("tag") == "census_start":
                vm = o
            elif t == "file":
                files.append(o)
            elif t == "summary":
                summary = o
            elif t == "host":
                host = o
    return vm, files, summary, host


def classify(f, cfg):
    p = f["path"]
    if f.get("access") == "REGION_ONLY":   # R2: not opened (private, denied, timed out); measured from mappings only
        return "R"
    names = [n.lower() for n in cfg.get("protected_process_names", [])]
    users = f.get("users", [])
    if p.startswith(EXCLUDED):
        return "X"
    if any(p.startswith(x) for x in cfg.get("protected_path_prefixes", [])):
        return "P"
    if any(any(n in (u.get("name") or "").lower() for n in names) for u in users):
        return "P"
    if any(p.startswith(x) for x in cfg.get("h3_warm_path_prefixes", [])):
        return "W"
    if any(p.startswith(x) for x in cfg.get("never_evict_path_prefixes", [])):
        return "P"
    if f.get("mapped"):
        return "M"
    if f.get("write_open"):
        return "B"
    if users:
        return "O"
    if f.get("modified_bytes", 0) > 0:
        return "D"
    return "C"


def strata_dirs(files, cfg):
    """Folders of the files a Strata process maps or opens.  Their other files (the vision projector it loaded into
    memory and closed, a second quantisation of the model) are Strata's too: dropping their cache only slows its next
    start (2026-12-24: 0.84 GiB of the 8080 vision model's file cache was dropped as unused)."""
    names = [n.lower() for n in cfg.get("strata_process_names", ["strata"])]
    out = set()
    for f in files:
        if any(any(n in (u.get("name") or "").lower() for n in names) for u in f.get("users", [])):
            d = f["path"].rsplit("/", 1)[0]
            if d and d.count("/") >= 3:            # never a whole volume or home folder
                out.add(d + "/")
    return out


def plan(vm, files, cfg, threshold_bytes, margin_bytes):
    by = {}
    cands = []
    sdirs = strata_dirs(files, cfg)
    # while Strata runs, every GGUF file is kept: it is Strata's model format (its trunk, vision projector and other
    # quantisations may sit in folders it does not map), and H3's weights - the cache Reclaim is for - are safetensors
    gguf = bool(sdirs) and cfg.get("protect_gguf_while_strata_runs", True)
    for f in files:
        c = classify(f, cfg)
        if c in ("C", "O", "M", "D") and (
                any(f["path"].startswith(d) and "/" not in f["path"][len(d):] for d in sdirs)
                or (gguf and f["path"].lower().endswith(".gguf"))):
            c = "P"
        f["class"] = c
        by.setdefault(c, [0, 0])
        by[c][0] += 1
        by[c][1] += f.get("resident_bytes", 0)
        if c == "C" and f.get("resident_bytes", 0) > 0:
            cands.append(f)
    # Oldest access first, then the biggest: least likely to be wanted again soon.
    cands.sort(key=lambda f: (f.get("atime", 0), -f.get("resident_bytes", 0)))
    page = vm["page"] if vm else 16384
    strict = vm["strict_free_pages"] * page if vm else None
    gap = None if strict is None else max(0, threshold_bytes - strict)
    c_total = by.get("C", [0, 0])[1]
    budget = None if gap is None else (0 if gap == 0 else gap + margin_bytes)
    if strict is None:
        verdict = "NOT_VERIFIED_NO_VM_SAMPLE"
    elif gap == 0:
        verdict = "ALREADY_ABOVE_THRESHOLD"
    elif vm.get("pressure") != 1:
        verdict = "BLOCKED_PRESSURE_NOT_NORMAL"
    elif c_total >= budget:
        verdict = "CANDIDATE_POOL_SUFFICIENT_PENDING_MEASURED_TRIAL"
    else:
        verdict = "INSUFFICIENT_CLEAN_UNUSED_POOL"
    summary = {
        "type": "plan_summary",
        "threshold_gib": round(threshold_bytes / GIB, 3),
        "strict_free_gib": None if strict is None else round(strict / GIB, 3),
        "gap_gib": None if gap is None else round(gap / GIB, 3),
        "budget_gib": None if budget is None else round(budget / GIB, 3),
        "classes": {k: {"files": v[0], "resident_gib": round(v[1] / GIB, 3)} for k, v in sorted(by.items())},
        "candidate_gib": round(c_total / GIB, 3),
        "verdict": verdict,
        "note": "A candidate pool is not capacity. Only strict free measured after a real eviction counts.",
    }
    return summary, cands


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("census")
    ap.add_argument("--protect", required=True)
    ap.add_argument("--threshold-gib", type=float, default=None)
    ap.add_argument("--margin-gib", type=float, default=2.0)
    ap.add_argument("--plan-out", default="plan.tsv")
    ap.add_argument("--summary-out", default=None)
    a = ap.parse_args(argv)
    cfg = json.load(open(a.protect, encoding="utf-8"))
    vm, files, _, _ = load(a.census)
    thr = H3_REQUIRED_BYTES if a.threshold_gib is None else int(a.threshold_gib * GIB)
    summary, cands = plan(vm, files, cfg, thr, int(a.margin_gib * GIB))
    with open(a.plan_out, "w", encoding="utf-8") as out:
        out.write("# dev\tino\tsize\tmtime_ns\tresident_bytes\tpath\n")
        for f in cands:
            if "\t" in f["path"] or "\n" in f["path"]:
                continue
            out.write(f'{f["dev"]}\t{f["ino"]}\t{f["size"]}\t{f["mtime_ns"]}\t{f["resident_bytes"]}\t{f["path"]}\n')
    js = json.dumps(summary, ensure_ascii=False, indent=1)
    if a.summary_out:
        open(a.summary_out, "w", encoding="utf-8").write(js + "\n")
    print(js)
    return 0


if __name__ == "__main__":
    sys.exit(main())
