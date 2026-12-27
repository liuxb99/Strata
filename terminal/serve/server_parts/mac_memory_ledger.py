"""Bounded read-only Darwin host accounting for the terminal's existing Monitor."""
import datetime
import re
import subprocess
import threading
import time
from serve.server_parts.mac_memory_admission import capacity_view, H3_NEED_BYTES, H3_SWAP_LIMIT_BYTES, H3_SOURCE, LEGACY_H3_NEED_BYTES

PAGE = 16384
MAX_EXACT = (1 << 53) - 1
REQUIRED = H3_NEED_BYTES
VM_HEADER = re.compile(r"Mach Virtual Memory Statistics: \(page size of (\d+) bytes\)", re.ASCII)
COUNTER = re.compile(r"\s*([0-9]{1,16})\.\s*", re.ASCII)
SWAP = re.compile(r"\bused\s*=\s*([0-9]+(?:\.[0-9]+)?)\s*([KMG])\b", re.ASCII)
SOURCES = {
    "total": "Darwin sysctl hw.memsize",
    "physical": "Darwin vm_stat",
    "swap": "Darwin sysctl vm.swapusage (rounded display units)",
    "pressure": "Darwin kern.memorystatus_vm_pressure_level",
    "process": "No approved terminal process-footprint sensor",
}


def scale(value, multiplier):
    return value * multiplier if value is not None and 0 <= value * multiplier <= MAX_EXACT else None


def parse_ledger(raw, swap, pressure, total, timestamp, previous_swapouts, policy=None):
    lines = raw.splitlines()
    headers = [m[1] for line in lines if (m := VM_HEADER.fullmatch(line))]
    page = int(headers[0]) if len(headers) == 1 and len(headers[0]) <= 8 else None
    total = total if type(total) is int and 0 < total <= MAX_EXACT else None

    def count(label):
        if page != PAGE:
            return None
        entries = [line[len(label) + 1:] for line in lines if line.startswith(label + ":")]
        match = COUNTER.fullmatch(entries[0]) if len(entries) == 1 else None
        return scale(int(match[1]), 1) if match else None

    def physical(label):
        return scale(count(label), PAGE)

    strict = physical("Pages free")  # vm_stat already excludes speculative pages.
    if total is None or strict is None or strict > total:
        strict = None
    wired, anonymous, compressed, file_backed = (
        physical("Pages wired down"), physical("Anonymous pages"),
        physical("Pages occupied by compressor"), physical("File-backed pages"),
    )
    active, inactive, speculative = (
        physical("Pages active"), physical("Pages inactive"), physical("Pages speculative"),
    )
    bins = (strict, wired, anonymous, compressed, file_backed)
    # XNU includes throttled pages in wired. Alternate VM classifications are
    # cross-checks only; never add them, purgeable, or speculative to free.
    complete = all(n is not None for n in (*bins, active, inactive, speculative))
    other = total - sum(bins) if complete and anonymous + file_backed == active + inactive + speculative else None
    if other is not None and other < 0:
        other = None
    # Same-sample Darwin availability estimate (psutil 7.2.2's formula:
    # available = inactive + free INCLUDING speculative). This is a second,
    # overlapping view, never an additive physical bucket or admission credit.
    available = strict + inactive + speculative if other is not None else None
    if available is not None and not 0 <= available <= total:
        available = None
    pageable_delta = (anonymous + file_backed - active - inactive - speculative
                      if all(n is not None for n in (anonymous, file_backed, active, inactive, speculative)) else None)
    swapouts = count("Swapouts")
    swap_delta = scale(swapouts - previous_swapouts, PAGE) if (
        swapouts is not None and previous_swapouts is not None and swapouts >= previous_swapouts
    ) else None
    swap_value = SWAP.search(swap)
    swap_bytes = None
    if swap_value and len(swap_value[1]) <= 17:
        swap_bytes = scale(int(float(swap_value[1]) * 1024 ** ("KMG".index(swap_value[2]) + 1) + .5), 1)
    pressure_level = int(pressure.strip()) if pressure.strip() in ("1", "2", "4") else None
    observed_file_backed = file_backed if total is not None and file_backed is not None and file_backed <= total else None
    policy = policy or {}
    if policy.get("strictFreeGate") is True:
        need = policy.get("needBytes", LEGACY_H3_NEED_BYTES)
        h3 = {"requiredStrictFreeBytes": need, "strictFreeBytes": strict,
              "gapBytes": max(0, need - strict) if strict is not None else None,
              "memoryGateStatus": "NOT_VERIFIED" if strict is None else "PASS" if strict >= need else "BLOCKED",
              "admissionStatus": "NOT_VERIFIED", "requiredSource": "explicit legacy strict-free profile"}
    else:
        need = policy.get("needBytes", H3_NEED_BYTES)
        h3 = capacity_view(available, swap_bytes, pressure_level, need, policy.get("maxSwapUsedBytes", H3_SWAP_LIMIT_BYTES))
        h3 = {**h3, "requiredAvailableBytes": need, "requiredSource": H3_SOURCE,
              "strictFreeBytes": strict,
              "memoryGateStatus": "PASS" if h3["admit"] else "NOT_VERIFIED" if h3["verdict"] == "NOT_MEASURED" else "BLOCKED",
              "admissionStatus": "NOT_VERIFIED"}
    return {
        "observedAt": timestamp, "status": "MEASURED" if other is not None else "NOT_VERIFIED",
        "pageSizeBytes": page, "totalBytes": total,
        "strictFreeBytes": strict, "wiredBytes": wired, "anonymousBytes": anonymous,
        "compressedBytes": compressed, "fileBackedBytes": file_backed, "otherBytes": other,
        "activeBytes": active, "inactiveBytes": inactive,
        "osAvailableEstimateBytes": available,
        "osUsedEstimateBytes": total - available if available is not None else None,
        "accountingChecks": {
            "physicalPartitionStatus": "MEASURED" if other is not None else "NOT_VERIFIED",
            "physicalSumBytes": sum(bins) + other if other is not None else None,
            "pageableIdentityDeltaBytes": pageable_delta,
            "osAvailableFormula": "strictFreeBytes + inactiveBytes + speculativeBytes",
            "osEstimateStatus": "MEASURED" if available is not None else "NOT_VERIFIED",
            "otherIsResidual": True,
        },
        "speculativeBytes": speculative, "purgeableBytes": physical("Pages purgeable"),
        "throttledBytes": physical("Pages throttled"), "swapUsedBytes": swap_bytes,
        "swapOutPages": swapouts, "swapOutDeltaBytes": swap_delta, "pressureLevel": pressure_level,
        "fileBackedAssessment": {
            "source": "DARWIN_VM_STAT_FILE_BACKED", "status": "NOT_VERIFIED",
            "reason": "NO_FILE_BACKED_OBSERVATION" if observed_file_backed is None else
                      "NO_DISJOINT_OWNERSHIP_OR_CLEAN_DIRTY_EVIDENCE",
            "totalBytes": observed_file_backed, "unclassifiedBytes": observed_file_backed,
            "cleanDiscardableBytes": None, "needsWritebackBytes": None,
            "protectedBytes": None, "guaranteedReclaimableBytes": 0,
        },
        "processStatus": "NOT_VERIFIED", "processes": [], "reclaimableCandidatesBytes": None,
        "sources": SOURCES,
        "h3": h3,
    }


def read_native(*argv):
    try:
        return subprocess.run(argv, capture_output=True, text=True, errors="replace",
                              timeout=.6, check=True).stdout
    except (OSError, subprocess.SubprocessError):
        return ""


class MacMemoryLedger:
    """Cache only inside the existing server; no poller, threads, or mutation."""
    def __init__(self, read=read_native, monotonic=time.monotonic, policy_provider=None):
        self.read, self.monotonic = read, monotonic
        self.policy_provider = policy_provider
        self._lock = threading.Lock()
        self._last = None

    def __call__(self):
        now = self.monotonic()
        previous = self._last
        if previous is not None and now - previous[0] < 10:
            return previous[1]
        if not self._lock.acquire(blocking=False):
            return None
        try:
            # Another completed request may have refreshed while we acquired.
            previous = self._last
            if previous is not None and self.monotonic() - previous[0] < 10:
                return previous[1]
            total = self.read("/usr/sbin/sysctl", "-n", "hw.memsize").strip()
            total = int(total) if re.fullmatch(r"[0-9]{1,16}", total) else None
            raw = self.read("/usr/bin/vm_stat")
            swap = self.read("/usr/sbin/sysctl", "-n", "vm.swapusage")
            pressure = self.read("/usr/sbin/sysctl", "-n", "kern.memorystatus_vm_pressure_level")
            stamp = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="milliseconds")
            delta_base = previous[1]["swapOutPages"] if previous is not None else None
            try:
                policy = self.policy_provider() if self.policy_provider else None
            except (OSError, ValueError, TypeError):
                policy = {"needBytes": 0}  # Invalid local policy must not imply READY.
            sample = parse_ledger(raw, swap, pressure, total, stamp, delta_base, policy)
            self._last = (self.monotonic(), sample)
            return sample
        finally:
            self._lock.release()


def current_capacity_policy():
    from serve.server_parts.mac_filebacked_reclaim import mac_filebacked_reclaim
    return mac_filebacked_reclaim.protect_config().get("admission") or {}


mac_memory_ledger = MacMemoryLedger(policy_provider=current_capacity_policy)
