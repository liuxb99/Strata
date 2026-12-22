interface MemoryCounters {
  observedAt: string;
  swapUsedBytes?: number | null;
  swapOutPages?: number | null;
  swapOutDeltaBytes?: number | null;
  pressureLevel?: number | null;
}

export interface MemoryLedger extends MemoryCounters {
  status: 'MEASURED' | 'NOT_VERIFIED';
  totalBytes?: number | null;
  strictFreeBytes?: number | null;
  wiredBytes?: number | null;
  anonymousBytes?: number | null;
  compressedBytes?: number | null;
  fileBackedBytes?: number | null;
  otherBytes?: number | null;
  fileBackedAssessment?: {
    source: 'DARWIN_VM_STAT_FILE_BACKED';
    status: 'NOT_VERIFIED';
    reason: 'NO_FILE_BACKED_OBSERVATION' | 'NO_DISJOINT_OWNERSHIP_OR_CLEAN_DIRTY_EVIDENCE';
    totalBytes: number | null;
    unclassifiedBytes: number | null;
    cleanDiscardableBytes: null;
    needsWritebackBytes: null;
    protectedBytes: null;
    guaranteedReclaimableBytes: 0;
  };
  speculativeBytes?: number | null;
  purgeableBytes?: number | null;
  processes?: MemoryLedgerProcess[];
  processStatus?: string;
  reclaimableCandidatesBytes?: number | null;
  h3?: {
    requiredStrictFreeBytes?: number | null;
    strictFreeBytes?: number | null;
    gapBytes?: number | null;
    memoryGateStatus?: 'PASS' | 'BLOCKED' | 'NOT_VERIFIED';
    admissionStatus?: string;
  };
}

export interface MemoryLedgerProcess {
  pid: number;
  name: string;
  physicalFootprintBytes?: number | null;
  status?: string;
}

export type MemoryLedgerHistory = MemoryCounters[];
export const physicalMemoryCategories = [
  ['strictFreeBytes', 'Strict physical free'],
  ['wiredBytes', 'Wired'],
  ['anonymousBytes', 'Anonymous'],
  ['compressedBytes', 'Compressed'],
  ['fileBackedBytes', 'File-backed'],
  ['otherBytes', 'Other physical memory'],
] as const;

export function memoryByteCount(value: unknown): value is number {
  return typeof value === 'number' && Number.isSafeInteger(value) && value >= 0;
}

export function physicalMemoryPartition(ledger: MemoryLedger) {
  if (ledger.status !== 'MEASURED' || !memoryByteCount(ledger.totalBytes) || ledger.totalBytes === 0) return null;
  const parts = physicalMemoryCategories.map(([key, label]) => ({ key, label, bytes: ledger[key] }));
  const exact = parts.filter((part): part is typeof part & { bytes: number } => memoryByteCount(part.bytes));
  if (exact.length !== parts.length || exact.reduce((sum, part) => sum + part.bytes, 0) !== ledger.totalBytes) return null;
  return { total: ledger.totalBytes, parts: exact };
}

export function memoryGateReading(ledger: MemoryLedger) {
  const h3 = ledger.h3;
  if (!h3 || !memoryByteCount(h3.strictFreeBytes) ||
    !memoryByteCount(h3.requiredStrictFreeBytes) || h3.requiredStrictFreeBytes === 0 ||
    h3.strictFreeBytes !== ledger.strictFreeBytes) return null;
  const gap = Math.max(0, h3.requiredStrictFreeBytes - h3.strictFreeBytes);
  const status = gap === 0 ? 'PASS' : 'BLOCKED';
  return h3.gapBytes === gap && h3.memoryGateStatus === status ? { gap, status } : null;
}

/** Physical pages are observable; a reclaim plan or receipt is not currently available over this transport. */
export function observedMemoryManagement(ledger: MemoryLedger) {
  const fileBackedBytes = physicalMemoryPartition(ledger)?.parts.find(part => part.key === 'fileBackedBytes')?.bytes ?? null;
  const fact = ledger.fileBackedAssessment;
  const consistent = fact?.source === 'DARWIN_VM_STAT_FILE_BACKED' && fact.status === 'NOT_VERIFIED' &&
    fact.totalBytes === fileBackedBytes && fact.unclassifiedBytes === fileBackedBytes &&
    fact.cleanDiscardableBytes === null && fact.needsWritebackBytes === null && fact.protectedBytes === null &&
    fact.guaranteedReclaimableBytes === 0 &&
    (fileBackedBytes === null
      ? ledger.fileBackedBytes == null && fact.reason === 'NO_FILE_BACKED_OBSERVATION'
      : fact.reason === 'NO_DISJOINT_OWNERSHIP_OR_CLEAN_DIRTY_EVIDENCE');
  return { fileBackedBytes, unclassifiedBytes: consistent ? fact.unclassifiedBytes : null,
    guaranteedReclaimableBytes: consistent ? fact.guaranteedReclaimableBytes : null,
    verifiedReclaimableBytes: null, actionStatus: 'BLOCKED', admissionStatus: 'NOT_VERIFIED' } as const;
}
