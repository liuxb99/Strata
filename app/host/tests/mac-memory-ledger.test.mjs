import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createMacMemoryLedgerSampler, parseMacMemoryLedger, recordMemoryLedgerSample } from '../server/mac-memory-ledger.mjs';

const vm = `Mach Virtual Memory Statistics: (page size of 16384 bytes)
Pages free: 2978960.
Pages active: 1040183.
Pages inactive: 1190632.
Pages speculative: 12119.
Pages throttled: 0.
Pages wired down: 2769124.
Pages purgeable: 2201.
File-backed pages: 967460.
Anonymous pages: 1275474.
Pages occupied by compressor: 345717.
Swapouts: 132563079.`;
const total = 137438953472, swap = 'total = 2048.00M used = 373.50M free = 1674.50M (encrypted)';
const read = (raw=vm,previous=132563079)=>parseMacMemoryLedger(raw,swap,'1',total,1,previous);

test('actual before/after file-backed reductions do not certify reclaimable pages',()=>{
  const historical=`Mach Virtual Memory Statistics: (page size of 16384 bytes)
Pages free: 131683.
Pages active: 1812882.
Pages inactive: 3451998.
Pages speculative: 3034.
Pages wired down: 2779998.
Pages purgeable: 8138.
File-backed pages: 3278630.
Anonymous pages: 1989284.
Pages occupied by compressor: 157140.
Swapouts: 132563079.`;
  const before=read(historical), after=read();
  assert.equal(before.status,'MEASURED');
  assert.equal(before.fileBackedAssessment.totalBytes,3278630*16384);
  assert.ok(before.fileBackedAssessment.totalBytes>after.fileBackedAssessment.totalBytes);
  for(const sample of [before,after]) {
    const a=sample.fileBackedAssessment;
    assert.equal(a.status,'NOT_VERIFIED');
    assert.equal(a.unclassifiedBytes,a.totalBytes);
    assert.equal(a.guaranteedReclaimableBytes,0);
    assert.equal(a.cleanDiscardableBytes,null);
    assert.equal(a.needsWritebackBytes,null);
    assert.equal(a.protectedBytes,null);
  }
  assert.equal(before.h3.memoryGateStatus,'BLOCKED');
  assert.equal(after.h3.memoryGateStatus,'PASS');
  const unknown=read(vm.replace('File-backed pages: 967460.','')).fileBackedAssessment;
  assert.equal(unknown.totalBytes,null);
  assert.equal(unknown.unclassifiedBytes,null);
  assert.equal(unknown.reason,'NO_FILE_BACKED_OBSERVATION');
  assert.equal(unknown.guaranteedReclaimableBytes,0);
});

test('history contains only the latest 60 actual samples and preserves missing readings',()=>{
  let history=[];
  for(let i=0;i<65;i++) history=recordMemoryLedgerSample(history,{...read(),observedAt:new Date(i*10000).toISOString()});
  assert.equal(history.length,60);
  assert.equal(history[0].observedAt,new Date(50000).toISOString());
  assert.equal(recordMemoryLedgerSample(history,{observedAt:history.at(-1).observedAt}),history);
  const empty={observedAt:new Date(650000).toISOString(),strictFreeBytes:null,swapUsedBytes:null,swapOutDeltaBytes:null,pressureLevel:null};
  history=recordMemoryLedgerSample(history,{...empty,processes:[{name:'not history data'}]});
  assert.deepEqual(history.at(-1),empty);
});

test('actual Mac sample reconciles once without adding overlapping annotations or engine figures',()=>{
  const a=read();
  assert.equal(a.status,'MEASURED');
  assert.equal(a.strictFreeBytes,2978960*16384);
  assert.equal(a.otherBytes,51873*16384);
  assert.equal(['strictFreeBytes','wiredBytes','compressedBytes','anonymousBytes','fileBackedBytes','otherBytes'].reduce((s,k)=>s+a[k],0),total);
  assert.equal(a.swapUsedBytes,373.5*1024**2);
  assert.equal(a.swapOutDeltaBytes,0);
  assert.equal(a.h3.requiredStrictFreeBytes,38890995712);
  assert.equal(a.h3.nativeRequiredStrictFreeBytes,38890958976);
  assert.equal(a.h3.memoryGateStatus,'PASS');
  assert.equal(a.h3.admissionStatus,'NOT_VERIFIED');
  assert.equal(a.reclaimableCandidatesBytes,null);
});

test('same raw threshold boundary as Director; speculative pages do not count',()=>{
  const under=read(vm.replace('2978960.','2373717.'));
  assert.equal(under.h3.memoryGateStatus,'BLOCKED');
  assert.equal(under.h3.gapBytes,16384);
  assert.equal(read(vm.replace('2978960.','2373718.')).h3.memoryGateStatus,'PASS');
});

test('throttled pages are a wired annotation, not a residual requirement',()=>{
  const a=read(vm.replace('Pages throttled: 0.','Pages throttled: 60000.'));
  assert.equal(a.throttledBytes,60000*16384);
  assert.ok(a.throttledBytes>a.otherBytes);
  assert.equal(a.otherBytes,51873*16384);
  assert.equal(a.status,'MEASURED');
  assert.equal(a.h3.memoryGateStatus,read().h3.memoryGateStatus);
});

test('unknown sensors, inconsistent physical buckets, and reset counters stay unknown',()=>{
  assert.equal(read(vm.replace('16384 bytes','4096 bytes')).h3.memoryGateStatus,'NOT_VERIFIED');
  assert.equal(read(vm+'\nPages free: 3000000.').strictFreeBytes,null);
  const bad=read(vm.replace('967460.','967459.'));
  assert.equal(bad.status,'NOT_VERIFIED');
  assert.equal(bad.otherBytes,null);
  assert.equal(read(vm,132563080).swapOutDeltaBytes,null);
  assert.equal(read(vm.replace('2978960.','3978960.')).otherBytes,null);
});

test('existing sampler shares one bounded observation across simultaneous reads and caches 10s',async()=>{
  let now=0, calls=0;
  const sample=createMacMemoryLedgerSampler({now:()=>now,run:async(_path,args)=>{
    calls++;
    return args.length?args.includes('vm.swapusage')?swap:'1':vm;
  }});
  const first=await Promise.all([sample(total),sample(total)]);
  assert.deepEqual(first[0],first[1]);
  assert.equal(calls,3);
  now=9999;
  await sample(total);
  assert.equal(calls,3);
  now=10000;
  assert.equal((await sample(total)).swapOutDeltaBytes,0);
  assert.equal(calls,6);
});
