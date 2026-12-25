"""Bounded, current-start native allocation/mapping-mode receipt; not a physical-page sensor."""
import re

_MAP = re.compile(r"^\[metal\] weight-map (main|dmtp5)=(shared-ro|private-rw) bytes=([0-9]{1,15})$")
_SHARD2 = re.compile(r"^\[metal\] weight-map shard=2 (shared-ro) bytes=([0-9]{1,15})$")
_READY = re.compile(r"^native_multi_ready_gate actual=([0-9]{1,15}) reserve_including_vision=([0-9]{1,15}) limit=([0-9]{1,15}) allowed=1$")

def parse_weight_receipt(text):
    modes, ready = {}, []
    for line in text.splitlines():
        m = _MAP.fullmatch(line)
        if m:
            if m[1] in modes: return None
            modes[m[1]] = {"mode":m[2], "mappedVirtualBytes":int(m[3])}
        m2 = _SHARD2.fullmatch(line)
        if m2:
            if "shard2" in modes: return None
            modes["shard2"] = {"mode":m2[1], "mappedVirtualBytes":int(m2[2])}
        r = _READY.fullmatch(line)
        if r: ready.append(tuple(map(int, r.groups())))
    if len(ready) != 1 or "main" not in modes: return None
    actual, reserve, limit = ready[0]
    if actual <= 0 or actual + reserve > limit or any(x["mappedVirtualBytes"] <= 0 for x in modes.values()): return None
    if "shard2" in modes:
        if modes["main"]["mode"] != "shared-ro": return None
        first, second = modes["main"], modes.pop("shard2")
        modes["main"] = {"mode":"shared-ro", "mappedVirtualBytes":first["mappedVirtualBytes"]+second["mappedVirtualBytes"],
                         "shards":[first,second]}
    return {"status":"MEASURED_AT_READY", "metalAllocatedAtReadyBytes":actual,
            "mappedWeights":modes, "weightPhysicalResidentBytes":None,
            "weightDuplicatePhysicalBytes":None, "physicalOwnershipStatus":"NOT_VERIFIED_LIVE",
            "nonAdditive":True}

def read_weight_receipt(path, start):
    if not path or not isinstance(start,int) or start < 0: return None
    try:
        with open(path,"rb") as f:
            f.seek(start); b=f.read(1024*1024+1)
        if len(b)>1024*1024: return None
        return parse_weight_receipt(b.decode("utf-8","replace"))
    except (OSError,ValueError,TypeError): return None
