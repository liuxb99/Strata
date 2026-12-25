#!/usr/bin/env python3
"""Segment-wise quality metrics for long generations (E5 / E9 of the R0 matrix).

  longgen_eval.py TEXT [TEXT ...] [--kind poem|prose|code] [--expect-parts 10] [--expect-chars 10000]
                  [--json out.json] [--csv out.csv]

Every number here is a text statistic, computed the same way for every run so that runs can be compared.  None of
them is a literary judgement.  `對仗` and `押韻` are PROXIES (equal half-line length, same-position character
reuse, pinyin finals of line-end characters); they flag mechanical failure, not quality.

Per part (split by headings such as 其一 / 第三篇 / 第3章 / Markdown '#', else evenly by length) and globally:
  chars, sentences, distinct-2/3/4 (CJK chars), repeated-4gram rate inside the part, novel-bigram rate vs earlier
  parts, copy rate (share of the part's 8-char shingles already present in earlier parts), longest substring shared
  with earlier parts, exact duplicate sentences (inside / across parts), template repetition (share of sentences
  whose 2-char opening or 2-char ending repeats >=3 times in the part), loop onset (first offset at which a
  >=L-char substring occurs for the 3rd time), parallelism proxies and rhyme proxy (pypinyin if installed).
Code mode: duplicate non-trivial lines and duplicate 5-line windows instead of sentences.
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import re
import sys
from pathlib import Path

CJK = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
CN_NUM = "一二三四五六七八九十百零〇两兩"
HEADING = re.compile(
    rf"^\s*(?:#{{1,6}}\s*.*|(?:其|第)[{CN_NUM}0-9０-９]+[篇首章節节回部段曲]?.*|[{CN_NUM}]+[、．.]\s*.*|"
    rf"(?:Part|Chapter|Section)\s+\d+.*|【.*】|〔.*〕|（[{CN_NUM}0-9]+）.*)\s*$", re.I)
SENT_END = re.compile(r"[，,。！？!?；;：:\n]+")


def cjk_only(s: str) -> str:
    return "".join(CJK.findall(s))


CODE_HEADING = re.compile(r"^\s*#\s*Part\s+\d+", re.I)


def split_parts(text: str, expect: int | None, kind: str = "poem"):
    lines = text.splitlines()
    rx = CODE_HEADING if kind == "code" else HEADING
    starts = [i for i, ln in enumerate(lines) if ln.strip() and len(ln.strip()) <= 60 and rx.match(ln)]
    parts = []
    if len(starts) >= 2:
        if starts[0] > 0 and cjk_only("\n".join(lines[: starts[0]])):
            parts.append(("(preamble)", "\n".join(lines[: starts[0]])))
        for a, b in zip(starts, starts[1:] + [len(lines)]):
            parts.append((lines[a].strip(), "\n".join(lines[a + 1:b])))
        return parts, "headings"
    n = expect or 10
    step = max(1, len(text) // n)
    return [(f"(even {k + 1})", text[k * step:(k + 1) * step if k < n - 1 else len(text)]) for k in range(n)], "even"


def sentences(part: str):
    return [s.strip() for s in SENT_END.split(part) if cjk_only(s)]


def ngrams(s: str, n: int):
    return [s[i:i + n] for i in range(len(s) - n + 1)]


def distinct(s: str, n: int):
    g = ngrams(s, n)
    return len(set(g)) / len(g) if g else None


def repeated_rate(s: str, n: int):
    g = ngrams(s, n)
    if not g:
        return None
    c = collections.Counter(g)
    return sum(v for v in c.values() if v > 1) / len(g)


def longest_common_substring(a: str, b: str, cap: int = 400) -> int:
    """Length of the longest substring of `a` that occurs in `b` (binary search on length, set lookups)."""
    if not a or not b:
        return 0
    lo, hi = 0, min(len(a), len(b), cap)

    def ok(L):
        if L == 0:
            return True
        subs = {b[i:i + L] for i in range(len(b) - L + 1)}
        return any(a[i:i + L] in subs for i in range(len(a) - L + 1))

    while lo < hi:
        mid = (lo + hi + 1) // 2
        if ok(mid):
            lo = mid
        else:
            hi = mid - 1
    return lo


def loop_onset(s: str, L: int = 12, times: int = 3):
    """First offset (in CJK chars) where some L-char substring occurs for the `times`-th time; None if never."""
    seen = collections.Counter()
    for i in range(len(s) - L + 1):
        g = s[i:i + L]
        seen[g] += 1
        if seen[g] >= times:
            return i
    return None


def template_rate(sents, k=2, min_count=3):
    if not sents:
        return None
    heads = collections.Counter(cjk_only(x)[:k] for x in sents)
    tails = collections.Counter(cjk_only(x)[-k:] for x in sents)
    hit = sum(1 for x in sents if heads[cjk_only(x)[:k]] >= min_count or tails[cjk_only(x)[-k:]] >= min_count)
    return hit / len(sents)


def couplet_proxies(sents):
    """Pairs (s0,s1),(s2,s3)...: share with equal CJK length; share of pairs reusing a char at the same position."""
    pairs = [(cjk_only(sents[i]), cjk_only(sents[i + 1])) for i in range(0, len(sents) - 1, 2)]
    pairs = [(a, b) for a, b in pairs if a and b]
    if not pairs:
        return None, None
    eq = sum(1 for a, b in pairs if len(a) == len(b)) / len(pairs)
    same = sum(1 for a, b in pairs if any(x == y for x, y in zip(a, b))) / len(pairs)
    return eq, same


_PINYIN = None


def _final(ch: str):
    global _PINYIN
    if _PINYIN is None:
        try:
            from pypinyin import Style, lazy_pinyin  # type: ignore
            _PINYIN = (lazy_pinyin, Style)
        except Exception:  # noqa: BLE001
            _PINYIN = False
    if not _PINYIN:
        return None
    lazy_pinyin, Style = _PINYIN
    f = lazy_pinyin(ch, style=Style.FINALS, strict=False)
    f = (f[0] if f else "").replace("v", "ü")
    # merge finals that rhyme in modern Mandarin (proxy only; 平水韻 is not modelled)
    groups = {"ang": "ang", "iang": "ang", "uang": "ang", "an": "an", "ian": "an", "uan": "an", "üan": "an",
              "en": "en", "in": "en", "un": "en", "ün": "en", "eng": "eng", "ing": "eng", "ong": "eng", "iong": "eng",
              "a": "a", "ia": "a", "ua": "a", "o": "o", "uo": "o", "e": "e", "ie": "e", "üe": "e", "ai": "ai", "uai": "ai",
              "ei": "ei", "ui": "ei", "uei": "ei", "ao": "ao", "iao": "ao", "ou": "ou", "iu": "ou", "iou": "ou",
              "i": "i", "ü": "i", "u": "u"}
    return groups.get(f, f)


def rhyme_proxy(sents):
    ends = [cjk_only(s)[-1:] for s in sents[1::2] if cjk_only(s)]
    finals = [_final(c) for c in ends]
    if not finals or any(f is None for f in finals):
        return None
    c = collections.Counter(finals)
    return c.most_common(1)[0][1] / len(finals)


def code_stats(part: str):
    lines = [ln.strip() for ln in part.splitlines() if len(ln.strip()) >= 8]
    c = collections.Counter(lines)
    dup = sum(v for v in c.values() if v > 1) / len(lines) if lines else None
    win = ["\n".join(lines[i:i + 5]) for i in range(max(0, len(lines) - 4))]
    cw = collections.Counter(win)
    dupw = sum(v for v in cw.values() if v > 1) / len(win) if win else None
    return {"code_lines": len(lines), "dup_line_rate": dup, "dup_5line_window_rate": dupw}


def evaluate(text: str, kind: str = "poem", expect_parts=None, expect_chars=None, loop_len=12):
    parts, how = split_parts(text, expect_parts, kind)
    all_cjk = "".join(cjk_only(body) for _, body in parts)  # headings excluded, so loop offsets map onto parts
    earlier = ""
    earlier_bigrams: set = set()
    earlier_sents: set = set()
    rows = []
    for idx, (title, body) in enumerate(parts):
        s = cjk_only(body)
        sents = sentences(body)
        shingles = ngrams(s, 8)
        copy = (sum(1 for g in shingles if g in earlier) / len(shingles)) if (shingles and earlier) else 0.0
        big = ngrams(s, 2)
        novel = (sum(1 for g in big if g not in earlier_bigrams) / len(big)) if big else None
        cs = [cjk_only(x) for x in sents]
        dup_in = (len(cs) - len(set(cs))) / len(cs) if cs else None
        dup_across = (sum(1 for x in cs if x in earlier_sents) / len(cs)) if cs else None
        eq, same = couplet_proxies(sents) if kind == "poem" else (None, None)
        row = {"part": idx + 1, "title": title, "chars": len(s), "sentences": len(sents),
               "distinct2": distinct(s, 2), "distinct3": distinct(s, 3), "distinct4": distinct(s, 4),
               "repeated4_rate": repeated_rate(s, 4), "novel_bigram_rate": novel, "copy8_rate": round(copy, 4),
               "lcs_with_earlier": longest_common_substring(s, earlier) if earlier else 0,
               "dup_sentence_in_part": dup_in, "dup_sentence_from_earlier": dup_across,
               "template_rate": template_rate(sents), "loop_onset_in_part": loop_onset(s, loop_len),
               "couplet_equal_len": eq, "couplet_same_pos_char": same,
               "rhyme_proxy": rhyme_proxy(sents) if kind == "poem" else None}
        if kind == "code":
            row.update(code_stats(body))
        rows.append(row)
        earlier += "\u0000" + s
        earlier_bigrams.update(big)
        earlier_sents.update(cs)
    onset = loop_onset(all_cjk, loop_len)
    glob = {"kind": kind, "split": how, "parts": len(parts), "chars_total": len(all_cjk),
            "distinct3_total": distinct(all_cjk, 3), "repeated4_rate_total": repeated_rate(all_cjk, 4),
            "loop_onset_total": onset,
            "loop_onset_part": (next((r["part"] for r, acc in _cum(rows) if acc > onset), None) if onset is not None else None),
            "rhyme_proxy_available": _final("天") is not None if kind == "poem" else None}
    if expect_parts:
        glob["parts_match"] = (len(parts) == expect_parts) if how == "headings" else None
    if expect_chars:
        glob["chars_ratio"] = round(len(all_cjk) / expect_chars, 3)
    return {"global": glob, "parts": rows}


def _cum(rows):
    acc = 0
    for r in rows:
        acc += r["chars"]
        yield r, acc


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("texts", nargs="+")
    ap.add_argument("--kind", choices=("poem", "prose", "code"), default="poem")
    ap.add_argument("--expect-parts", type=int)
    ap.add_argument("--expect-chars", type=int)
    ap.add_argument("--loop-len", type=int, default=12)
    ap.add_argument("--json")
    ap.add_argument("--csv")
    a = ap.parse_args(argv)
    res = {}
    for t in a.texts:
        res[t] = evaluate(Path(t).read_text(encoding="utf-8"), a.kind, a.expect_parts, a.expect_chars, a.loop_len)
    text = json.dumps(res, ensure_ascii=False, indent=1)
    if a.json:
        Path(a.json).write_text(text + "\n", encoding="utf-8")
    else:
        print(text)
    if a.csv:
        with open(a.csv, "w", newline="", encoding="utf-8") as f:
            w = None
            for t, r in res.items():
                for row in r["parts"]:
                    row = {"file": t, **row}
                    if w is None:
                        w = csv.DictWriter(f, fieldnames=list(row))
                        w.writeheader()
                    w.writerow(row)
    return 0


if __name__ == "__main__":
    sys.exit(main())
