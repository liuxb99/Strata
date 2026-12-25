"""Small OpenAI-compatible client shared by run_longgen.py and concurrency_check.py (stdlib only)."""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request


class Client:
    def __init__(self, url: str, key_env: str | None = "STRATA_KEY", timeout: float = 3600):
        self.url = url.rstrip("/")
        self.key = os.environ.get(key_env) if key_env else None
        self.timeout = timeout

    def _req(self, method, path, body=None, timeout=None):
        data = json.dumps(body).encode() if body is not None else None
        h = {"Content-Type": "application/json"}
        if self.key:
            h["Authorization"] = f"Bearer {self.key}"
        r = urllib.request.Request(self.url + path, data=data, headers=h, method=method)
        try:
            with urllib.request.urlopen(r, timeout=timeout or self.timeout) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8", "replace") or "null")
        except urllib.error.HTTPError as e:
            return e.code, {"error": e.read().decode("utf-8", "replace")[:2000]}

    def slots(self):
        st, d = self._req("GET", "/slots", timeout=10)
        s = d if isinstance(d, list) else (d or {}).get("slots", []) if isinstance(d, dict) else []
        return st, s

    def idle_slots(self):
        st, s = self.slots()
        if st != 200:
            return None
        return sum(1 for x in s if isinstance(x, dict) and not x.get("is_processing"))

    def wait_idle(self, need: int, max_wait: float = 7200, poll: float = 10, log=print):
        t0 = time.time()
        while True:
            n = self.idle_slots()
            if n is None:
                raise RuntimeError("GET /slots failed (key? port?)")
            if n >= need:
                return n
            if time.time() - t0 > max_wait:
                raise TimeoutError(f"fewer than {need} idle slots for {max_wait}s")
            log(f"waiting: {n} idle slots, need {need}")
            time.sleep(poll)

    def chat(self, messages, **params):
        body = {"model": params.pop("model", "nemochonk"), "messages": messages, "stream": False}
        body.update({k: v for k, v in params.items() if v is not None})
        t0 = time.time()
        st, d = self._req("POST", "/v1/chat/completions", body)
        return st, d, time.time() - t0, body

    def tokenize(self, **body):
        return self._req("POST", "/tokenize", body, timeout=120)
