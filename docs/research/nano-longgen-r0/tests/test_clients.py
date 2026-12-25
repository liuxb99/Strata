"""Client plumbing tests against a local mock of the Strata routes they use (/slots, /v1/chat/completions,
/tokenize).  The mock is NOT the model: it only checks that the scripts send what they claim and parse replies."""
from __future__ import annotations

import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parents[1] / "tools"
sys.path.insert(0, str(TOOLS))

import concurrency_check  # noqa: E402
import run_longgen  # noqa: E402

SEEN = []


class Mock(BaseHTTPRequestHandler):
    busy = 0

    def log_message(self, *a):
        pass

    def _send(self, code, obj):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        if self.path == "/slots":
            self._send(200, [{"id": i, "is_processing": i < Mock.busy} for i in range(4)])
        else:
            self._send(404, {})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        SEEN.append((self.path, body))
        if self.path == "/v1/chat/completions":
            prompt = body["messages"][0]["content"]
            seed = body.get("seed", 0)
            text = "其一\n" + "".join(f"山河{prompt[:2]}{seed}{i}，" for i in range(5)) + "。"
            self._send(200, {"choices": [{"message": {"content": text}, "finish_reason": "stop"}],
                             "usage": {"prompt_tokens": 10, "completion_tokens": 20}})
        elif self.path == "/tokenize":
            n = len(body.get("prompt", "")) or 7
            self._send(200, {"count": n, "tokens": list(range(n))})
        else:
            self._send(404, {})


@pytest.fixture()
def server():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Mock)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    yield f"http://127.0.0.1:{srv.server_port}"
    srv.shutdown()


def test_run_longgen(server, tmp_path):
    SEEN.clear()
    prompts = TOOLS.parent / "prompts"
    cfg = tmp_path / "c.json"
    cfg.write_text(json.dumps([{"name": "card", "temperature": 1.0, "max_tokens": 50, "_note": "x"},
                               {"name": "dflt", "temperature": None}]))
    rc = run_longgen.main(["--url", server, "--prompts", str(prompts), "--configs", str(cfg), "--out", str(tmp_path / "o"),
                           "--only", "changge_10k", "--seeds", "1,2", "--key-env", "NO_SUCH_ENV"])
    assert rc == 0
    chats = [b for p, b in SEEN if p == "/v1/chat/completions"]
    assert len(chats) == 4
    assert all("_note" not in b and "name" not in b for b in chats)
    assert {b.get("seed") for b in chats} == {1, 2}
    assert not any("temperature" in b for b in chats if b.get("max_tokens") is None)  # None = server default, not sent
    ev = json.loads((tmp_path / "o" / "changge_10k__card__s1.eval.json").read_text())
    assert ev["finish_reason"] == "stop" and ev["global"]["chars_total"] > 0
    ids = json.loads((tmp_path / "o" / "changge_10k__card__s1.ids.json").read_text())
    assert ids["prompt_len"] == 7 and len(ids["ids"]) > 7


def test_concurrency_check(server, tmp_path):
    rc = concurrency_check.main(["--url", server, "--prompts", str(TOOLS.parent / "prompts"), "--out", str(tmp_path),
                                 "--max-tokens", "16", "--rounds", "2", "--key-env", "NO_SUCH_ENV"])
    assert rc == 0
    rep = json.loads((tmp_path / "concurrency_report.json").read_text())
    for arm in rep["arms"].values():
        assert all(arm["P4_identical"]) and all(arm["S_repeat_identical"])
        assert all(arm["R4_identical"])


def test_first_diff():
    assert concurrency_check.first_diff("abc", "abc") is None
    assert concurrency_check.first_diff("abc", "abd") == 2
    assert concurrency_check.first_diff("ab", "abc") == 2
