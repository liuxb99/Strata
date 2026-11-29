# DF2-R43 dual-path A/B client: 2 parallel greedy requests x (warmup + 2 measured runs).
# Usage: python3 ab_bench.py <label> <outdir>
# Measures effective dual output t/s = total completion_tokens / wall of both requests finishing.
import json, sys, time, hashlib, urllib.request, concurrent.futures

LABEL, OUT = sys.argv[1], sys.argv[2]
PORT = 8080
BASE = f"http://127.0.0.1:{PORT}"

P0 = ("任務：閱讀下面的繁體中文說明與 Python 程式碼，先用兩句話摘要說明，"
      "再重寫 walk_maze 支援對角線移動（八方向），最後用一句話指出原程式碼的邊界錯誤。\n\n"
      "【說明】迷宮以二維字串陣列表示，'#' 是牆壁，'.' 是可通行的地面，'S' 是起點，'G' 是終點。"
      "行走規則：每一步可移動到相鄰的地面格或終點格，不可穿牆，不可重複走同一格。"
      "最短路徑以 BFS 求得，路徑長度是步數；若有多條最短路徑，輸出任意一條即可。"
      "迷宫的寬與高皆不超過 2000，記憶體限制為 512MB。若起點或終點不存在，回傳 None。"
      "在大型迷宮中，請注意 deque 的 popleft 複雜度與 parent 指針追蹤的記憶體用量，"
      "並說明為何使用 dict 儲存 predecessor 比 list 儲存更合適。\n\n"
      "【程式碼】\n"
      "def walk_maze(grid, start, goal):\n"
      "    from collections import deque\n"
      "    dirs = [(0,1),(1,0),(0,-1),(-1,0)]\n"
      "    q = deque([start]); prev = {start: None}\n"
      "    while q:\n"
      "        cur = q.popleft()\n"
      "        if cur == goal:\n"
      "            path = []\n"
      "            while cur: path.append(cur); cur = prev[cur]\n"
      "            return path[::-1]\n"
      "        for dx, dy in dirs:\n"
      "            nx, ny = cur[0]+dx, cur[1]+dy\n"
      "            if grid[nx][ny] != '#' and (nx,ny) not in prev:\n"
      "                prev[(nx,ny)] = cur; q.append((nx,ny))\n"
      "    return None\n")

P1 = ("先用繁體中文解釋以下 JavaScript 函式的時間與空間複雜度與閉包陷阱，"
      "再改寫成 TypeScript 並補上完整型別註解與一Row測試範例，最後列出兩個使用注意事項。\n\n"
      "function makeCounter(start, step) {\n"
      "  let count = start;\n"
      "  const listeners = [];\n"
      "  return {\n"
      "    next() { count += step; listeners.forEach(f => f(count)); return count; },\n"
      "    on(f) { listeners.push(f); return () => { const i = listeners.indexOf(f); if (i >= 0) listeners.splice(i, 1); }; },\n"
      "  };\n"
      "}\n\n"
      "補充要求：next() 必須是純同步；on() 回傳的取消函式必須冪等（呼叫兩次不能誤刪別人的訂閱）；"
      "listeners 遍歷時若有人在回呼中取消訂閱，必須避免索引錯置；"
      "請於說明中比較 splice 與 filter 重建兩種取消策略的複雜度差異，"
      "以及 WeakRef 在訂閱管理上的適用性與限制。程式碼註解請使用繁體中文。")

PROMPTS = [P0, P1, "請詳細分析 Rust ownership 與 borrowing，並以多執行緒工作佇列為例。", "請推導 Dijkstra 演算法的正確性與複雜度，並提供 Python 實作及測試。"]

def wait_ready(timeout_s=300):
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        try:
            with urllib.request.urlopen(BASE + "/v1/models", timeout=3) as r:
                if b"loaded" in r.read():
                    return True
        except Exception:
            pass
        time.sleep(2)
    return False

def call(i, max_tokens):
    p = {"model": "qwen3.8-flash-next-gsq-rco-iq3_xxs",
         "messages": [{"role": "user", "content": PROMPTS[i]}],
         "max_tokens": max_tokens, "temperature": 0, "stream": False}
    req = urllib.request.Request(BASE + "/v1/chat/completions", data=json.dumps(p).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    r = json.load(urllib.request.urlopen(req, timeout=600))
    t1 = time.time()
    msg = r["choices"][0]["message"]
    text = (msg.get("reasoning_content") or "") + "\x00" + (msg.get("content") or "")
    return {"wall_s": round(t1 - t0, 3), "usage": r.get("usage"),
            "content_sha256": hashlib.sha256(text.encode()).hexdigest(),
            "content_len": len(text)}

def run_pair(max_tokens, label_suffix):
    t0 = time.time()
    with concurrent.futures.ThreadPoolExecutor(4) as ex:
        res = list(ex.map(lambda i: call(i, max_tokens), range(4)))
    wall = time.time() - t0
    toks = sum(r["usage"]["completion_tokens"] for r in res)
    out = {"run": label_suffix, "wall_s": round(wall, 3), "completion_tokens_total": toks,
           "effective_dual_tps": round(toks / wall, 2), "per_request": res}
    print(json.dumps(out, ensure_ascii=False))
    return out

def main():
    if not wait_ready():
        print("READY_TIMEOUT"); sys.exit(2)
    result = {"label": LABEL, "warmup": None, "runs": []}
    result["warmup"] = run_pair(16, "warm16")
    for k in (1, 2):
        result["runs"].append(run_pair(512, f"measured_{k}"))
    with open(f"{OUT}/ab-result-{LABEL}.json", "w") as f:
        json.dump(result, f, ensure_ascii=False, indent=1)
    print("DONE")

if __name__ == "__main__":
    main()
