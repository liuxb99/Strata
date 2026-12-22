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
  assert.match(html, /<button[^>]* disabled>Request Director approval<\/button>/);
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
