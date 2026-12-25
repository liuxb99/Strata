import test from "node:test";
import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import {runInNewContext} from "node:vm";

// R2: the Monitor's "File cache by owner" table (terminal/serve/web/app.js renderMemoryCensus).
const web = new URL("../../../terminal/serve/web/", import.meta.url);
const script = readFileSync(new URL("app.js", web), "utf8");
const html = readFileSync(new URL("index.html", web), "utf8");
const start = script.indexOf("const CENSUS_LABELS");
const end = script.indexOf("async function runCensus", start);
assert.ok(start >= 0 && end > start);
const GiB = 1073741824;

function dom() {
  const els = {};
  const make = (tag) => ({tag, hidden: false, textContent: "", children: [],
    appendChild(c) { this.children.push(c); }, replaceChildren() { this.children = []; }});
  for (const id of ["mon-census-table", "mon-census-body", "mon-census-models", "mon-census-coverage", "mon-census-status"])
    els[id] = make("x");
  const ctx = {
    $: (id) => els[id], document: {createElement: make},
    fmt: (n, d) => Number(n).toFixed(d), reclaimGiB: (n) => n == null ? "Unknown" : `${(n / GiB).toFixed(2)} GiB`,
  };
  runInNewContext(script.slice(start, end) + "\nthis.render = renderMemoryCensus;", ctx);
  return {els, render: ctx.render};
}

const census = {
  ageS: 30, sampleState: "UNKNOWN",
  classes: [
    {class: "ACTIVE_MODEL", state: "active", residentBytes: 44 * GiB, files: 2, reclaimable: false,
     models: [{name: "nano-00001-of-00002.gguf", owner: "Strata", state: "active", residentBytes: 37 * GiB}]},
    {class: "IDLE_MODEL", state: "idle", residentBytes: 4 * GiB, files: 1, reclaimable: true, models: []},
    {class: "GENERAL_CACHE", state: "idle", residentBytes: 0, files: 0, reclaimable: true},
    {class: "REGION_ONLY", state: "unknown", residentBytes: GiB, files: 3, reclaimable: false},
  ],
  candidates: {bytes: 4 * GiB, files: 1},
  unattributed: {lowBytes: 2 * GiB, highBytes: 9 * GiB},
  coverage: {programsTotal: 765, programsDenied: 242, openErrors: 187, regionOnlyBytes: GiB},
};

test("the census card is in the Monitor and has a read-only count button", () => {
  assert.match(html, /<button[^>]*id="mon-census-run">Count file cache<\/button>/);
  assert.match(script, /fetch\("mac-memory\/census"/);
  assert.doesNotMatch(script.slice(start, end), /innerHTML/);
});

test("rows per non-empty class, models by file name, unattributed shown as an interval", () => {
  const {els, render} = dom();
  render(census);
  assert.equal(els["mon-census-table"].hidden, false);
  const rows = els["mon-census-body"].children.map((tr) => tr.children.map((td) => td.textContent));
  assert.deepEqual(rows.map((r) => r[0]), ["Model in use", "Model nobody uses", "Could not open (at least)"]);
  assert.deepEqual(rows[1], ["Model nobody uses", "idle", "4.00 GiB", "1", "yes"]);
  assert.match(els["mon-census-models"].textContent, /nano-00001-of-00002\.gguf \(Strata, in use\): 37\.00 GiB/);
  assert.match(els["mon-census-coverage"].textContent, /Not attributed: 2\.00 GiB to 9\.00 GiB/);
  assert.match(els["mon-census-coverage"].textContent, /242 of 765/);
});

test("no census hides the table", () => {
  const {els, render} = dom();
  render(census);
  render(null);
  assert.equal(els["mon-census-table"].hidden, true);
  assert.equal(els["mon-census-coverage"].hidden, true);
});
