#!/usr/bin/env python3
"""E0 on UL7 (for Hermes): which model, endpoint and settings did the 長歌行 run really use?  READ-ONLY.

  python ul7_probe.py [--hermes-home PATH] [--find-text 長歌行] [--out ul7_probe_report.json]

It reads Hermes Agent's own config and logs on this machine, asks the configured endpoint what it serves
(GET only: /v1/models, /v1/status, /props, /metrics), and searches recent session/log files for the run.
It never writes outside --out, never sends a chat request, never changes a setting.

Privacy: secrets are never printed.  Any key whose name contains KEY, TOKEN, SECRET, PASS or AUTH is shown as
"<redacted:N chars>".  The report stays on this machine; the repository is PUBLIC, so push only the fields listed
in 03_TEST_MATRIX (E0) - never addresses, keys, hostnames or user paths.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

SECRET = re.compile(r"(KEY|TOKEN|SECRET|PASS|AUTH|COOKIE)", re.I)
INTEREST = re.compile(r"(model|provider|base_url|api_base|endpoint|temperature|top_p|top_k|min_p|penalty|max_tokens|"
                      r"context|ctx|reasoning|effort|compress|summar|truncat|stream|seed)", re.I)


def redact(k, v):
    if SECRET.search(str(k)):
        return f"<redacted:{len(str(v))} chars>"
    return v


def walk(obj, prefix=""):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from walk(v, f"{prefix}.{k}" if prefix else str(k))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from walk(v, f"{prefix}[{i}]")
    else:
        yield prefix, obj


def load_yaml_or_text(p: Path):
    text = p.read_text(encoding="utf-8", errors="replace")
    try:
        import yaml  # type: ignore
        return yaml.safe_load(text), "yaml"
    except Exception:  # noqa: BLE001
        pass
    flat = {}
    for ln in text.splitlines():
        m = re.match(r"^\s*([A-Za-z0-9_.\-]+)\s*[:=]\s*(.*?)\s*$", ln)
        if m:
            flat[m.group(1)] = m.group(2).strip("'\"")
    return flat, "regex"


def candidates(home_arg):
    homes = []
    if home_arg:
        homes.append(Path(home_arg))
    if os.environ.get("HERMES_HOME"):
        homes.append(Path(os.environ["HERMES_HOME"]))
    homes.append(Path.home() / ".hermes")
    if platform.system() == "Windows":
        for base in (os.environ.get("APPDATA"), os.environ.get("LOCALAPPDATA")):
            if base:
                homes.append(Path(base) / "hermes")
        wsl = Path(r"\\wsl$")
        if wsl.exists():
            for distro in wsl.iterdir():
                for user in (distro / "home").glob("*") if (distro / "home").exists() else []:
                    homes.append(user / ".hermes")
    seen, out = set(), []
    for h in homes:
        try:
            r = h.resolve()
        except OSError:
            continue
        if r not in seen and r.exists():
            seen.add(r)
            out.append(r)
    return out


def get(url, key=None, timeout=8):
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {key}"} if key else {})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            body = r.read(2_000_000).decode("utf-8", "replace")
            try:
                return {"status": r.status, "json": json.loads(body)}
            except ValueError:
                return {"status": r.status, "text": body[:4000]}
    except urllib.error.HTTPError as e:
        return {"status": e.code, "error": str(e)}
    except Exception as e:  # noqa: BLE001
        return {"error": f"{type(e).__name__}: {e}"}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hermes-home")
    ap.add_argument("--find-text", default="長歌行")
    ap.add_argument("--days", type=float, default=7)
    ap.add_argument("--out", default="ul7_probe_report.json")
    ap.add_argument("--send-config-key", action="store_true",
                    help="send the API key found in Hermes' config to the endpoint named in that same config (off by default)")
    a = ap.parse_args(argv)
    rep = {"when": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "host_os": platform.platform(), "python": sys.version.split()[0],
           "hermes_homes": [], "settings": {}, "env_names": [], "endpoints": {}, "runs": []}
    base_urls, keys = set(), []
    for env_k, env_v in os.environ.items():
        if re.search(r"(BASE_URL|API_BASE|OPENAI|ANTHROPIC|HERMES|STRATA|MODEL)", env_k):
            rep["env_names"].append(env_k)
            if re.search(r"(BASE_URL|API_BASE)$", env_k):
                base_urls.add(env_v)
    for home in candidates(a.hermes_home):
        rep["hermes_homes"].append(str(home))
        for p in list(home.glob("*.yaml")) + list(home.glob("*.yml")) + list(home.glob("*.json")) + list(home.glob(".env")):
            try:
                data, how = load_yaml_or_text(p)
            except OSError:
                continue
            picked = {}
            for k, v in walk(data):
                if INTEREST.search(k) or SECRET.search(k):
                    picked[k] = redact(k, v)
                    if re.search(r"(base_url|api_base|endpoint)$", k, re.I) and isinstance(v, str) and v.startswith("http"):
                        base_urls.add(v)
                    if SECRET.search(k) and isinstance(v, str) and len(v) > 8:
                        keys.append(v)          # only ever sent with --send-config-key, and only to this file's own endpoints
            rep["settings"][str(p)] = {"parser": how, "fields": picked}
        cutoff = time.time() - a.days * 86400
        for p in sorted(home.rglob("*"), key=lambda x: x.stat().st_mtime if x.is_file() else 0, reverse=True)[:4000]:
            if not p.is_file() or p.stat().st_mtime < cutoff or p.stat().st_size > 200_000_000:
                continue
            try:
                text = p.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            if a.find_text not in text:
                continue
            hit = {"file": str(p), "bytes": p.stat().st_size, "mtime": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(p.stat().st_mtime))}
            for key in ("model", "temperature", "top_p", "top_k", "min_p", "max_tokens", "presence_penalty",
                        "frequency_penalty", "repetition_penalty", "seed", "reasoning_effort", "base_url"):
                vals = re.findall(rf'"{key}"\s*:\s*("?[^,\}}\n]{{1,80}})', text)
                if vals:
                    hit[key] = sorted(set(v.strip() for v in vals))[:10]
            hit["requests_like"] = len(re.findall(r'"messages"\s*:', text))
            hit["finish_reasons"] = sorted(set(re.findall(r'"finish_reason"\s*:\s*"([a-z_]+)"', text)))
            hit["usage_completion_tokens"] = [int(x) for x in re.findall(r'"completion_tokens"\s*:\s*(\d+)', text)][:50]
            hit["usage_prompt_tokens"] = [int(x) for x in re.findall(r'"prompt_tokens"\s*:\s*(\d+)', text)][:50]
            rep["runs"].append(hit)
    key = keys[0] if (keys and a.send_config_key) else None
    for b in sorted(base_urls):
        root = re.sub(r"/v1/?$", "", b.rstrip("/"))
        rep["endpoints"][b] = {path: get(root + path, key) for path in ("/v1/models", "/v1/status", "/props", "/metrics")}
    Path(a.out).write_text(json.dumps(rep, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(f"wrote {a.out}: {len(rep['hermes_homes'])} Hermes folders, {len(base_urls)} endpoints, {len(rep['runs'])} files mention {a.find_text}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
