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
  assert.match(script, /if \(reqShowAll\) query\.set\("requests", "all"\)/);
  assert.match(html, /<section class="view view--monitor"[\s\S]*?id="terminal-memory-ledger"/);
  assert.match(html, /<button[^>]*id="mon-reclaim-preview"[^>]*>Preview memory<\/button>/);
  assert.match(html, /<button[^>]*id="mon-reclaim-run"[^>]* disabled>Reclaim<\/button>/);
  assert.match(script, /fmtField\("admission", "Not verified"\)/);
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
  const elements = new Map([...html.matchAll(/id="(mon-mem-[^"]+)"/g)].map(([, id]) => [id, {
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
  const {renderTerminalMemoryLedger, clearTerminalMemoryLedger} = runInNewContext(
    script.slice(start, range) + "\n({renderTerminalMemoryLedger, clearTerminalMemoryLedger});", sandbox);
  renderTerminalMemoryLedger(sandbox.lastMetrics.memoryLedger);
  assert.equal($("mon-mem-total").textContent, "128.00 GiB");
  assert.equal($("mon-mem-free").textContent, "43.00 GiB");
  assert.equal($("mon-mem-gate").textContent, "Pass");
  assert.equal($("mon-mem-admission").textContent, "Not verified");
  assert.equal($("mon-mem-guaranteed").textContent, "0.00 GiB");
  assert.equal($("mon-mem-time").dateTime, ordinary().observedAt);
  assert.equal($("mon-mem-stack").children.length, 6);
  assert.equal($("mon-mem-stack").hidden, false);
  clearTerminalMemoryLedger();
  assert.equal(sandbox.lastMetrics.memoryLedger, null);
  assert.equal($("mon-mem-total").textContent, "Unknown");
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
  assert.equal(v.canRun, false); // Estimates do not authorize file-cache operations.
  assert.equal(planView({...base, candidateBytes: 5 * GiB}).budget, 5 * GiB);
  assert.equal(planView({...base, gapBytes: 0}).budget, 40 * GiB);
  assert.equal(planView({...base, pressureLevel: 2, verdict: "BLOCKED_PRESSURE_NOT_NORMAL"}).canRun, false);
  assert.equal(planView({...base, candidateBytes: 0}).canRun, false);
  assert.equal(planView({...base, gapBytes: null}).canRun, false);
  assert.equal(planView({planId: 3}), null);
  assert.equal(planView(undefined), null);
});

test("read-only preview reports current aggregate and zero executed reclaim without HTTP", async () => {
  const body = script.slice(script.indexOf("async function previewReclaim()"), script.indexOf("function renderMonitor("));
  const elements = new Map();
  const $ = id => {
    if (!elements.has(id)) elements.set(id, {disabled: false, textContent: ""});
    return elements.get(id);
  };
  let networkCalls = 0;
  const sandbox = {$, terminalMemoryLedger: project, lastMetrics: {memoryLedger: ordinary()},
    fmt: (n, digits) => n.toFixed(digits), reclaimGiB: n => n == null ? "Unknown" : `${(n/GiB).toFixed(2)} GiB`,
    fetch: () => {networkCalls++; throw new Error("network must not be called");}};
  const {previewReclaim, runReclaim} = runInNewContext(
    body + "\n({previewReclaim, runReclaim});", sandbox
  );
  await previewReclaim();
  await runReclaim();
  assert.equal(networkCalls, 0);
  assert.equal($("mon-reclaim-preview").disabled, false);
  assert.equal($("mon-reclaim-run").disabled, true);
  assert.equal($("mon-reclaim-gap").textContent, "0.00 GiB");
  assert.match($("mon-reclaim-status").textContent, /43.00 GiB/);
  assert.match($("mon-reclaim-status").textContent, /verified local Director owner/);
  assert.match($("mon-reclaim-result").textContent, /0.00 GiB.*no operation performed/);
  assert.match($("mon-reclaim-candidate").textContent, /Unknown/);
  sandbox.lastMetrics = {memoryLedger: null};
  await previewReclaim();
  assert.equal($("mon-reclaim-gap").textContent, "Unknown");
  assert.match($("mon-reclaim-status").textContent, /No verified memory snapshot/);
  assert.doesNotMatch($("mon-reclaim-status").textContent, /43.00 GiB/);
  assert.equal($("mon-reclaim-run").disabled, true);
  assert.equal(networkCalls, 0);
});
