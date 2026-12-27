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
  ageS: 30, sampleState: "UNKNOWN", fileBackedBytes: 16 * GiB,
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
  assert.deepEqual(rows.map((r) => r[0]), ["Model protected or mapped", "Unused model candidate", "Could not open (at least)"]);
  assert.deepEqual(rows[1], ["Unused model candidate", "idle", "4.00 GiB", "1", "yes"]);
  assert.match(els["mon-census-models"].textContent, /nano-00001-of-00002\.gguf \(Strata, in use\): 37\.00 GiB/);
  assert.match(els["mon-census-coverage"].textContent, /Pageable File-backed unattributed interval: 2\.00 GiB to 9\.00 GiB/);
  assert.match(els["mon-census-coverage"].textContent, /242 of 765/);
});

test("no census hides the table", () => {
  const {els, render} = dom();
  render(census);
  render(null);
  assert.equal(els["mon-census-table"].hidden, true);
  assert.equal(els["mon-census-coverage"].hidden, true);
});

test("resident census above pageable bucket is explicitly non-additive", () => {
  const {els, render} = dom();
  render(census);
  const t = els["mon-census-coverage"].textContent;
  assert.match(t, /Counted file residency: 49\.00 GiB/);
  assert.match(t, /pageable File-backed at census start: 16\.00 GiB/);
  assert.match(t, /Non-additive excess: 33\.00 GiB/);
  assert.match(t, /Physical owner partition: NOT_VERIFIED/);
  assert.match(t, /Never add this table to the physical ledger/);
  assert.match(els["mon-census-status"].textContent, /Sample state: UNKNOWN/);
});
test("missing or smaller counts do not invent a disjoint owner balance", () => {
  const {els, render} = dom();
  render({...census, fileBackedBytes: 61 * GiB});
  assert.match(els["mon-census-coverage"].textContent, /does not establish a physical remainder/);
  render({...census, fileBackedBytes: null});
  assert.match(els["mon-census-coverage"].textContent, /Census totals not verified/);
  assert.doesNotMatch(els["mon-census-coverage"].textContent, /Non-additive excess/);
});

test("real Mac 15:30 accounting counters show excess, not free RAM", () => {
  const {els, render} = dom();
  render({...census, fileBackedBytes: 17705959424, ageS: 200.8,
    classes: [{class:"ACTIVE_MODEL",state:"active",residentBytes:53278375936,files:1,reclaimable:false}]});
  const t = els["mon-census-coverage"].textContent;
  assert.match(t, /49\.62 GiB; pageable File-backed at census start: 16\.49 GiB/);
  assert.match(t, /Non-additive excess: 33\.13 GiB/);
  assert.match(t, /not additional occupied RAM or an exact Wired attribution/);
  assert.match(els["mon-census-status"].textContent, /3\.3 min ago/);
});
