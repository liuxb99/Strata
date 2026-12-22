import assert from 'node:assert/strict';
import test from 'node:test';
import { memoryGateReading, observedMemoryManagement, physicalMemoryPartition } from '../src/lib/memory-ledger.ts';

const GiB = 1024 ** 3;
const ledger = {
  observedAt: '2026-12-22T06:45:41Z',
  status: 'MEASURED',
  totalBytes: 128 * GiB,
  strictFreeBytes: 32 * GiB,
  wiredBytes: 36 * GiB,
  anonymousBytes: 18 * GiB,
  compressedBytes: 3 * GiB,
  fileBackedBytes: 38 * GiB,
  otherBytes: GiB,
  speculativeBytes: 2 * GiB, purgeableBytes: GiB, swapUsedBytes: 3 * GiB,
  h3: { requiredStrictFreeBytes: 38_890_995_712, strictFreeBytes: 32 * GiB,
    gapBytes: 38_890_995_712 - 32 * GiB, memoryGateStatus: 'BLOCKED', admissionStatus: 'NOT_VERIFIED' },
};

test('verified physical breakdown conserves exactly, without counting overlapping annotations', () => {
  const result = physicalMemoryPartition(ledger);
  assert.equal(result.total, 128 * GiB);
  assert.equal(result.parts.length, 6);
  assert.equal(result.parts.reduce((sum, row) => sum + row.bytes, 0), result.total);
  assert.ok(!result.parts.some(part => ['speculativeBytes', 'purgeableBytes', 'swapUsedBytes'].includes(part.key)));
  assert.equal(physicalMemoryPartition({ ...ledger, totalBytes: 256 * GiB, otherBytes: 129 * GiB }).total, 256 * GiB);
});

test('unknown, inconsistent or fractional physical partitions are never painted as 100 percent', () => {
  for (const incomplete of [
    { status: 'NOT_VERIFIED' }, { fileBackedBytes: null }, { otherBytes: 0 },
    { wiredBytes: -1 }, { compressedBytes: 0.5 }, { totalBytes: 0 },
  ]) assert.equal(physicalMemoryPartition({ ...ledger, ...incomplete }), null);
});

test('numeric threshold is validated separately and does not assert actual H3 admission', () => {
  assert.deepEqual(memoryGateReading(ledger), { status: 'BLOCKED', gap: ledger.h3.gapBytes });
  assert.equal(ledger.h3.admissionStatus, 'NOT_VERIFIED');
  assert.equal(memoryGateReading({ ...ledger, h3: { ...ledger.h3, memoryGateStatus: 'PASS' } }), null);
  assert.equal(memoryGateReading({ ...ledger, h3: { ...ledger.h3, gapBytes: 0 } }), null);
  assert.equal(memoryGateReading({ ...ledger, strictFreeBytes: 40 * GiB }), null);
  assert.deepEqual(memoryGateReading({ ...ledger, strictFreeBytes: 40 * GiB,
    h3: { ...ledger.h3, strictFreeBytes: 40 * GiB, gapBytes: 0, memoryGateStatus: 'PASS' } }), { status: 'PASS', gap: 0 });
});

test('memory management only shows measured file-backed pages and never infers usable capacity or authority', () => {
  assert.deepEqual(observedMemoryManagement({ ...ledger, reclaimableCandidatesBytes: 30 * GiB, h3: { ...ledger.h3, admissionStatus: 'PASS' } }), {
    fileBackedBytes: 38 * GiB, unclassifiedBytes: null, guaranteedReclaimableBytes: null, verifiedReclaimableBytes: null, actionStatus: 'BLOCKED', admissionStatus: 'NOT_VERIFIED',
  });
  assert.equal(observedMemoryManagement({ ...ledger, otherBytes: 0 }).fileBackedBytes, null);
  assert.equal(observedMemoryManagement({ ...ledger, status: 'NOT_VERIFIED' }).fileBackedBytes, null);
});

test('a same-snapshot file-backed assessment preserves zero credit and unknown actual reclaimability', () => {
  const fact = { source: 'DARWIN_VM_STAT_FILE_BACKED', status: 'NOT_VERIFIED',
    reason: 'NO_DISJOINT_OWNERSHIP_OR_CLEAN_DIRTY_EVIDENCE', totalBytes: 38 * GiB, unclassifiedBytes: 38 * GiB,
    cleanDiscardableBytes: null, needsWritebackBytes: null, protectedBytes: null, guaranteedReclaimableBytes: 0 };
  const result = observedMemoryManagement({ ...ledger, fileBackedAssessment: fact });
  assert.equal(result.unclassifiedBytes, 38 * GiB);
  assert.equal(result.guaranteedReclaimableBytes, 0);
  assert.equal(result.verifiedReclaimableBytes, null);
  assert.equal(result.actionStatus, 'BLOCKED');
  for (const mismatch of [{ totalBytes: 32 * GiB }, { unclassifiedBytes: 0 }, { source: 'UNAVAILABLE' },
    { cleanDiscardableBytes: 0 }, { guaranteedReclaimableBytes: 1 }, { status: 'MEASURED' }])
    assert.equal(observedMemoryManagement({ ...ledger, fileBackedAssessment: { ...fact, ...mismatch } }).guaranteedReclaimableBytes, null);
  const missing = observedMemoryManagement({ ...ledger, status: 'NOT_VERIFIED', fileBackedBytes: null,
    fileBackedAssessment: { ...fact, totalBytes: null, unclassifiedBytes: null, reason: 'NO_FILE_BACKED_OBSERVATION' } });
  assert.equal(missing.fileBackedBytes, null);
  assert.equal(missing.verifiedReclaimableBytes, null);
  assert.equal(missing.guaranteedReclaimableBytes, 0);
});
