"""Read and write the teacher-forced golden files of `strata-nemochonk-metal --golden-in DIR --golden-out DIR`.

Input  <id>.tids.bin : int32 n, int32 seq[n], int32 teacher_top64[n][64]
Output <id>.bin      : int32 n, then n records of 772 bytes:
                       float32 lse, int32 ids[64], float32 vals[64], float32 at[64]
                       (lse = log-sum-exp over all 262,144 logits; ids/vals = the engine's own top-64;
                        at = the engine's logits at the teacher's top-64 ids)
Layout taken from engine/src/nemochonk/pack/metal/nc_engine.mm run_golden (struct Rec, static_assert 772).
"""
from __future__ import annotations

import struct
from pathlib import Path

import numpy as np

REC = np.dtype([("lse", "<f4"), ("ids", "<i4", (64,)), ("vals", "<f4", (64,)), ("at", "<f4", (64,))])
assert REC.itemsize == 772


def write_tids(path, seq, teacher=None) -> None:
    seq = np.asarray(seq, dtype="<i4")
    n = int(seq.size)
    if teacher is None:
        teacher = np.tile(np.arange(64, dtype="<i4"), (n, 1))
    teacher = np.asarray(teacher, dtype="<i4")
    if teacher.shape != (n, 64):
        raise ValueError(f"teacher ids must be [{n},64], got {teacher.shape}")
    with open(path, "wb") as f:
        f.write(struct.pack("<i", n))
        f.write(seq.tobytes())
        f.write(teacher.tobytes())


def read_tids(path):
    raw = Path(path).read_bytes()
    n = struct.unpack_from("<i", raw, 0)[0]
    seq = np.frombuffer(raw, "<i4", n, 4)
    teacher = np.frombuffer(raw, "<i4", n * 64, 4 + 4 * n).reshape(n, 64)
    if len(raw) != 4 + 4 * n + 256 * n:
        raise ValueError(f"{path}: size {len(raw)} does not match n={n}")
    return seq, teacher


def read_out(path):
    raw = Path(path).read_bytes()
    n = struct.unpack_from("<i", raw, 0)[0]
    if len(raw) != 4 + n * REC.itemsize:
        raise ValueError(f"{path}: size {len(raw)} does not match n={n} records of 772 bytes")
    return np.frombuffer(raw, REC, n, 4)


def write_out(path, recs) -> None:
    recs = np.asarray(recs, dtype=REC)
    with open(path, "wb") as f:
        f.write(struct.pack("<i", int(recs.size)))
        f.write(recs.tobytes())
