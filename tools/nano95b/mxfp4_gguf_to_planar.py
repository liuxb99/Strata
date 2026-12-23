#!/usr/bin/env python3
"""Reference (CPU, standard library) for the R1 Metal change: turn GGUF MXFP4 blocks (ggml type 39) into the planar MXFP4
layout that the upstream NemoChonk Metal kernels already decode for `.strata` packs (codec 9, nc_kernels.metal nc_dec8t<NC_MX>).

GGUF block_mxfp4 (llama.cpp ggml-common.h): 17 bytes per 32 weights = { uint8 e (E8M0); uint8 qs[16] }, weight j (j<16) is the LOW
nibble of qs[j], weight j+16 the HIGH nibble of qs[j]; value = kvalues_mxfp4[nibble] * 2^(e-128) with
kvalues_mxfp4 = {0,1,2,3,4,6,8,12,0,-1,-2,-3,-4,-6,-8,-12} (the E2M1 values doubled, hence the -128).
Planar (nc_kernels.metal): plane 0 = K/2 bytes per row, weight 2i in the LOW nibble and 2i+1 in the HIGH nibble of byte i;
scale plane = one E8M0 byte per 32 weights; value = NC_MXLUT[nibble] * 2^(e-127) with NC_MXLUT = E2M1 {0,.5,1,1.5,2,3,4,6,...}.
Both give the same real number for the same (e, nibble), kvalues[n]*2^(e-128) == NC_MXLUT[n]*2^(e-127), for e in 1..254 (checked
bit-exact in the test).  e == 0: the Metal kernel builds the scale as float bits e<<23, i.e. 0.0, where ggml gives 2^-128 times
at most 12 (< 4e-38): numerically nil, not bit-exact.  So the conversion is a nibble shuffle; the scale byte is copied unchanged.
"""
from __future__ import annotations

KVALUES_MXFP4 = (0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12)
NC_MXLUT = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)
QK = 32
BLOCK = 17


def gguf_row_decode(row: bytes) -> list[float]:
    out = []
    for b in range(len(row) // BLOCK):
        blk = row[b * BLOCK:(b + 1) * BLOCK]
        e, qs = blk[0], blk[1:]
        d = 2.0 ** (e - 128) if e else 2.0 ** -128
        lo = [KVALUES_MXFP4[q & 15] * d for q in qs]
        hi = [KVALUES_MXFP4[q >> 4] * d for q in qs]
        out += lo + hi
    return out


def gguf_row_to_planar(row: bytes) -> tuple[bytes, bytes]:
    """One matrix row (K weights, K % 32 == 0) of GGUF MXFP4 -> (plane0 K/2 bytes, scale plane K/32 bytes)."""
    if len(row) % BLOCK:
        raise ValueError("row is not whole MXFP4 blocks")
    plane, scales = bytearray(), bytearray()
    for b in range(len(row) // BLOCK):
        blk = row[b * BLOCK:(b + 1) * BLOCK]
        scales.append(blk[0])
        nib = [q & 15 for q in blk[1:]] + [q >> 4 for q in blk[1:]]   # weights 0..31 in order
        for i in range(0, QK, 2):
            plane.append(nib[i] | (nib[i + 1] << 4))
    return bytes(plane), bytes(scales)


def planar_row_decode(plane: bytes, scales: bytes) -> list[float]:
    out = []
    for k in range(len(plane) * 2):
        byte = plane[k >> 1]
        n = (byte & 15) if (k & 1) == 0 else (byte >> 4)
        e = scales[k >> 5]
        out.append(NC_MXLUT[n] * (2.0 ** (e - 127)))
    return out
