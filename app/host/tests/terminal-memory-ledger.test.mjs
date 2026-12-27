import test from "node:test";
import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import {runInNewContext} from "node:vm";

const web = new URL("../../../terminal/serve/web/", import.meta.url);
const script = readFileSync(new URL("app.js", web), "utf8");
const html = readFileSync(new URL("index.html", web), "utf8");
const start = script.indexOf("function terminalMemoryLedger(sample)");
const end = script.indexOf("function clearTerminalMemoryLedger()", start);
assert.ok(start >= 0 && end > start);
const project = runInNewContext(script.slice(start, end) + "\nterminalMemoryLedger;");
const GiB = 1073741824, required = 38890995712;
const ordinary = (free = 43) => ({
  status: "MEASURED", observedAt: "2026-12-22T07:18:16.027Z",
  totalBytes: 128 * GiB, strictFreeBytes: free * GiB, wiredBytes: 39 * GiB,
  anonymousBytes: 19 * GiB, compressedBytes: 7 * GiB, fileBackedBytes: 18 * GiB,
  otherBytes: (45 - free) * GiB, pressureLevel: 1, swapUsedBytes: 512 * 1048576, swapOutDeltaBytes: 0,
  fileBackedAssessment: {
    status: "NOT_VERIFIED", source: "DARWIN_VM_STAT_FILE_BACKED",
    reason: "NO_DISJOINT_OWNERSHIP_OR_CLEAN_DIRTY_EVIDENCE",
    totalBytes: 18 * GiB, unclassifiedBytes: 18 * GiB, guaranteedReclaimableBytes: 0,
    cleanDiscardableBytes: null, needsWritebackBytes: null, protectedBytes: null,
  },
  h3: {
    requiredStrictFreeBytes: required, strictFreeBytes: free * GiB,
    gapBytes: Math.max(0, required - free * GiB), memoryGateStatus: free * GiB >= required ? "PASS" : "BLOCKED",
    admissionStatus: "NOT_VERIFIED",
  },
});

test("existing terminal Monitor polls opted-in aggregate without adding a second request", () => {
  assert.match(script, /if \(tab === "monitor"\) query\.set\("memory_ledger", "1"\)/);
  assert.match(script, /if \(reqShowAll && tab === "monitor"\) query\.set\("requests", "all"\)/);
  assert.match(html, /<section class="view view--monitor"[\s\S]*?id="terminal-memory-ledger"/);
  assert.match(html, /<button[^>]*id="mon-reclaim-preview"[^>]*>Preview reclaim<\/button>/);
  assert.match(html, /<button[^>]*id="mon-reclaim-run">Reclaim<\/button>/);
  assert.match(script, /fmtField\("admission", "Native admission not verified"\)/);
  assert.match(script, /fmtField\("action", "Not verified"\)/);
});

test("one measured physical partition and no invented reclaimable capacity", () => {
  const result = project(ordinary());
  assert.equal(result.complete, true);
  assert.equal(result.total, 128 * GiB);
  assert.equal(result.unclassified, 18 * GiB);
  assert.equal(result.guaranteed, 0);
  assert.equal(result.gate, "Pass");
  assert.equal(project(ordinary(18)).gate, "Blocked");
});

test("absent or inconsistent data remain unknown and never inflate admission", () => {
  const sample = ordinary();
  const missing = project(undefined);
  assert.equal(missing.complete, false);
  assert.equal(missing.gate, "Not verified");
  assert.equal(missing.guaranteed, null);
  assert.equal(project({...sample, otherBytes: sample.otherBytes + 1}).complete, false);
  assert.equal(project({...sample, fileBackedAssessment: {...sample.fileBackedAssessment, guaranteedReclaimableBytes: 1}}).guaranteed, null);
  assert.equal(project({...sample, h3: {...sample.h3, gapBytes: 1}}).gate, "Not verified");
  assert.doesNotMatch(script.slice(start, script.indexOf("function renderMonitor(", end)), /innerHTML|\.processes|\.pid|admissionStatus/);
});

test("terminal ledger renders data and clears the old DOM on a failed poll", () => {
  const attrs = new Map();
  const elements = new Map([...html.matchAll(/id="(mon-mem-[^"]+|mon-native-weight-receipt)"/g)].map(([, id]) => [id, {
    textContent: "", hidden: false, children: [],
    dateTime: "",
    removeAttribute(key) { attrs.set(key, "removed"); },
    replaceChildren() { this.children.length = 0; },
    append(child) { this.children.push(child); },
  }]));
  const $ = id => {
    const el = elements.get(id);
    assert.ok(el, id);
    return el;
  };
  const range = script.indexOf("function renderMonitor(", end);
  assert.ok(range > end);
  const sandbox = {
    $, fmt: (n, digits) => n.toFixed(digits),
    document: {createElement: () => ({dataset: {}, style: {}})},
    tab: "monitor", lastMetrics: {memoryLedger: ordinary()},
  };
  const {renderTerminalMemoryLedger, clearTerminalMemoryLedger, systemRamEstimate} = runInNewContext(
    script.slice(start, range) + "\n({renderTerminalMemoryLedger, clearTerminalMemoryLedger, systemRamEstimate});", sandbox);
  assert.equal(systemRamEstimate({ram_total:137438953472,ram_used:96828620800}).available,40610332672);
  assert.equal(systemRamEstimate({ram_total:128*GiB,ram_used:129*GiB}),null);
  assert.equal(systemRamEstimate({ram_total:128*GiB}),null);
  const same = {status:"MEASURED",totalBytes:128*GiB, strictFreeBytes:13*GiB,inactiveBytes:23*GiB,
    speculativeBytes:GiB,osAvailableEstimateBytes:37*GiB,osUsedEstimateBytes:91*GiB,
    accountingChecks:{osEstimateStatus:"MEASURED"}};
  assert.equal(systemRamEstimate({ram_total:128*GiB,ram_used:90*GiB},same).available,37*GiB);
  assert.equal(systemRamEstimate({ram_total:128*GiB,ram_used:90*GiB},{...same,inactiveBytes:24*GiB}),null);
  assert.equal(systemRamEstimate({ram_total:128*GiB,ram_used:90*GiB},{...same,status:"NOT_VERIFIED"}),null);
  renderTerminalMemoryLedger(sandbox.lastMetrics.memoryLedger, {ram_total:128*GiB,ram_used:90*GiB});
  assert.equal($("mon-mem-total").textContent, "128.00 GiB");
  assert.equal($("mon-mem-free").textContent, "43.00 GiB");
  assert.equal($("mon-mem-os-available").textContent, "38.00 GiB");
  assert.equal($("mon-mem-os-used").textContent, "90.00 GiB");
  assert.match($("mon-mem-availability").textContent, /128\.00 GiB = occupied .*85\.00 GiB \+ strict free 43\.00 GiB/);
  assert.equal($("mon-mem-gate").textContent, "Pass");
  assert.equal($("mon-mem-admission").textContent, "Native admission not verified");
  assert.equal($("mon-mem-guaranteed").textContent, "0.00 GiB");
  assert.equal($("mon-mem-time").dateTime, ordinary().observedAt);
  assert.equal($("mon-mem-stack").children.length, 6);
  assert.equal($("mon-mem-stack").hidden, false);
  clearTerminalMemoryLedger();
  assert.equal(sandbox.lastMetrics.memoryLedger, null);
  assert.equal($("mon-mem-total").textContent, "Unknown");
  assert.equal($("mon-mem-os-available").textContent, "Unknown");
  assert.equal($("mon-mem-availability").textContent, "Physical partition not verified.");
  assert.equal($("mon-mem-gate").textContent, "Not verified");
  assert.equal($("mon-mem-time").hidden, true);
  assert.equal(attrs.get("datetime"), "removed");
  assert.equal($("mon-mem-stack").children.length, 0);
  assert.equal($("mon-mem-stack").hidden, true);
});

const rstart = script.indexOf("function reclaimPlanView(plan)");
const rend = script.indexOf("let reclaimPlan = null;", rstart);
assert.ok(rstart >= 0 && rend > rstart);
const planView = runInNewContext(script.slice(rstart, rend) + "\nreclaimPlanView;");

test("reclaim preview never offers more than the clean unused pool", () => {
  const base = {planId: "p", candidateBytes: 40 * GiB, gapBytes: 35 * GiB, protectedBytes: 19 * GiB,
                inUseBytes: 2 * GiB, pressureLevel: 1, verdict: "CANDIDATE_POOL_SUFFICIENT_PENDING_MEASURED_TRIAL"};
  const v = planView(base);
  assert.equal(v.budget, 37 * GiB);
  assert.equal(v.kept, 21 * GiB);
  assert.equal(v.canRun, true);
  assert.equal(planView({...base, candidateBytes: 5 * GiB}).budget, 5 * GiB);
  assert.equal(planView({...base, gapBytes: 0}).budget, 40 * GiB);
  assert.equal(planView({...base, pressureLevel: 2, verdict: "BLOCKED_PRESSURE_NOT_NORMAL"}).canRun, false);
  assert.equal(planView({...base, candidateBytes: 0}).canRun, false);
  assert.equal(planView({...base, gapBytes: null}).canRun, false);
  assert.equal(planView({planId: 3}), null);
  assert.equal(planView(undefined), null);
});

test("reclaim runs only after an explicit confirm and sends the fixed confirmation token", () => {
  const body = script.slice(script.indexOf("async function runReclaim()"), script.indexOf("function renderMonitor("));
  assert.match(body, /if \(!confirm\(/);
  assert.match(body, /confirm: "RECLAIM_IDLE_AI_AND_CLEAN_FILE_CACHE"/);
  assert.match(body, /fetch\("mac-memory\/reclaim\/run"/);
  assert.doesNotMatch(body, /purge|kill|sudo/);
});

test("reclaim result reports released bytes, time and the measured whole-machine change; 0 GiB when nothing is safe", async () => {
  const body = script.slice(script.indexOf("function reclaimGiB("), script.indexOf("function renderMonitor("));
  const elements = new Map();
  const $ = id => {
    if (!elements.has(id)) elements.set(id, {disabled: false, hidden: true, textContent: ""});
    return elements.get(id);
  };
  const run = async (answer) => {
    elements.clear();
    let sent = null;
    const ctx = {$, apiKey: "test", authBlocked: false, fmt: (n, d) => n.toFixed(d), headers: () => ({}), confirm: () => true,
      fetch: async (url, opts) => { sent = {url, body: JSON.parse(opts.body)}; return {ok: true, json: async () => answer}; }};
    runInNewContext(body + "\nlet reclaimPlan = null;\nglobalThis.go = runReclaim;", ctx);
    await ctx.go();
    return {sent, text: $("mon-reclaim-result").textContent, run: $("mon-reclaim-run")};
  };
  const G = 1073741824;
  let r = await run({nothingToRelease: false, releasedBytes: 21 * G, elapsedS: 9.4, strictFreeBeforeBytes: 30 * G,
    strictFreeAfterBytes: 50 * G, strictFreeDeltaBytes: 20 * G, fileCacheDroppedBytes: G,
    programs: [{label: "Legacy H3 server (port 7836)", releasedBytes: 20 * G, action: "SIGTERM"}],
    fileCache: {filesInvalidated: 3}, skipped: [{label: "Ollama models", reason: "a client is connected"}], receipt: "r.jsonl"});
  assert.equal(r.sent.url, "mac-memory/reclaim/run");
  assert.equal(r.sent.body.confirm, "RECLAIM_IDLE_AI_AND_CLEAN_FILE_CACHE");
  assert.match(r.text, /^Released 21\.00 GiB in 9\.4 s\. Strict free 30\.00 GiB → 50\.00 GiB \(\+20\.00 GiB, whole machine\)/);
  assert.match(r.text, /Legacy H3 server \(port 7836\): 20\.00 GiB \(SIGTERM\)/);
  assert.match(r.text, /Left alone: Ollama models \(a client is connected\)/);
  assert.equal(r.run.disabled, false);
  r = await run({nothingToRelease: true, releasedBytes: 0, elapsedS: 6.1, strictFreeBeforeBytes: 30 * G,
    strictFreeAfterBytes: 30 * G, strictFreeDeltaBytes: 0, fileCacheDroppedBytes: 0, programs: [], fileCache: {}, skipped: [], receipt: "z.jsonl"});
  assert.match(r.text, /^No safe target: released 0\.00 GiB in 6\.1 s/);
});

test("R5: the H3 admission line names the verdict, the need and what Reclaim leaves; the button asks for goal h3", () => {
  const body = script.slice(script.indexOf("function reclaimAdmissionText(a)"), script.indexOf("let reclaimPlan = null;"));
  const text = runInNewContext(body + "\nreclaimAdmissionText;");
  assert.equal(text(null), "Not measured");
  assert.equal(text({verdict: "NOT_MEASURED"}), "Not measured");
  const line = text({verdict: "READY_AFTER_RECLAIM", needBytes: 36 * GiB, nowBytes: 20 * GiB, afterReclaimBytes: 45 * GiB, shortBytes: 0});
  assert.match(line, /^Ready after Reclaim: needs 36\.00 GiB; free now 20\.00 GiB, after Reclaim 45\.00 GiB$/);
  assert.match(text({verdict: "NOT_ENOUGH", needBytes: 36 * GiB, nowBytes: 1, afterReclaimBytes: 2, shortBytes: 3 * GiB}), /3\.00 GiB short$/);
  const run = script.slice(script.indexOf("async function runReclaim()"), script.indexOf("function renderMonitor("));
  assert.match(run, /goal: "h3"/);
  assert.match(html, /id="mon-reclaim-admission"/);
});


test("new upstream credential boundary does not reveal a late reclaim response", async () => {
  const body = script.slice(script.indexOf("function reclaimGiB("), script.indexOf("function renderMonitor("));
  const elements = new Map();
  const $ = id => {
    if (!elements.has(id)) elements.set(id, {disabled: false, hidden: true, textContent: ""});
    return elements.get(id);
  };
  let reply;
  const ctx = {$, apiKey: "first", authBlocked: false, fmt: (n, d) => n.toFixed(d), headers: () => ({}),
    confirm: () => true, fetch: () => new Promise(resolve => {reply = resolve;})};
  runInNewContext(body + "\nlet reclaimPlan = null;\nglobalThis.go = runReclaim;", ctx);
  const pending = ctx.go();
  ctx.apiKey = "second";
  reply({ok: true, json: async () => ({releasedBytes: GiB, receipt: "earlier-caller.jsonl"})});
  await pending;
  assert.equal($("mon-reclaim-result").hidden, true);
  assert.equal($("mon-reclaim-result").textContent, "");
  assert.equal($("mon-reclaim-run").disabled, false);
  assert.match(script, /clearTerminalMemoryLedger\(\);\s*clearReclaimReadings\(\);/);
});
