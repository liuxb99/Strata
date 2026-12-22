/** Read-only Mac accounting for the existing host monitor. No admission decision is made here. */
import { probe } from './util.mjs';

const PAGE = 16384;
const NATIVE_REQUIRED_BYTES = 38890958976;
const DIRECTOR_REQUIRED_BYTES = 2373718 * PAGE;
const bytes = (pages, page) => Number.isSafeInteger(pages * page) ? pages * page : null;
const count = (raw, label) => {
  const lines = raw.split('\n').filter(line => line.startsWith(label + ':'));
  if (lines.length !== 1) return null;
  const m = /^\s*(\d+)\.\s*$/.exec(lines[0].slice(label.length + 1));
  const n = m ? Number(m[1]) : null;
  return Number.isSafeInteger(n) ? n : null;
};

function assessFileBacked(fileBackedBytes, physicalTotal) {
  const totalBytes = Number.isSafeInteger(fileBackedBytes) && Number.isSafeInteger(physicalTotal)
    && fileBackedBytes <= physicalTotal ? fileBackedBytes : null;
  // XNU HOST_VM_INFO64 external_page_count identifies pageable file-backed
  // pages, not a disjoint clean/dirty, protected-owner, or reclaimability split.
  return {
    status:'NOT_VERIFIED',totalBytes,cleanDiscardableBytes:null,needsWritebackBytes:null,protectedBytes:null,
    unclassifiedBytes:totalBytes,guaranteedReclaimableBytes:0,
    reason:totalBytes === null?'NO_FILE_BACKED_OBSERVATION':'NO_DISJOINT_OWNERSHIP_OR_CLEAN_DIRTY_EVIDENCE',
    source:'DARWIN_VM_STAT_FILE_BACKED',
  };
}

export function parseMacMemoryLedger(raw, swapRaw, pressureRaw, totalBytes, time, previousSwapOutPages = null) {
  const headers = [...raw.matchAll(/^Mach Virtual Memory Statistics: \(page size of (\d+) bytes\)$/gm)];
  const page = headers.length === 1 ? Number(headers[0][1]) : null;
  const val = label => page === PAGE && count(raw, label) !== null ? bytes(count(raw,label), page) : null;
  const free = val('Pages free');
  const physicalTotal = Number.isSafeInteger(totalBytes) && totalBytes > 0 ? totalBytes : null;
  const strictFreeBytes = physicalTotal !== null && free !== null && free <= physicalTotal ? free : null;
  const wiredBytes = val('Pages wired down'), anonymousBytes = val('Anonymous pages');
  const compressedBytes = val('Pages occupied by compressor'), fileBackedBytes = val('File-backed pages');
  const speculativeBytes = val('Pages speculative'), purgeableBytes = val('Pages purgeable');
  const active = val('Pages active'), inactive = val('Pages inactive'), throttledBytes = val('Pages throttled');
  const primary = [strictFreeBytes, wiredBytes, anonymousBytes, compressedBytes, fileBackedBytes];
  const complete = primary.concat([active,inactive,speculativeBytes]).every(Number.isSafeInteger)
    && anonymousBytes + fileBackedBytes === active + inactive + speculativeBytes
    && Number.isSafeInteger(totalBytes) && totalBytes > 0;
  const residual = complete ? totalBytes - primary.reduce((a,b)=>a+b,0) : null;
  // macOS XNU includes throttled_count in wire_count (osfmk/kern/host.c).
  const otherBytes = residual !== null && residual >= 0 ? residual : null;
  const swapOutPages = page === PAGE ? count(raw,'Swapouts') : null;
  const swapMatch = /\bused\s*=\s*(\d+(?:\.\d+)?)\s*([KMG])\b/.exec(swapRaw);
  const swapUsedBytes = swapMatch ? Math.round(Number(swapMatch[1]) * 1024 ** ({K:1,M:2,G:3}[swapMatch[2]])) : null;
  const pressureLevel = /^[124]$/.test(pressureRaw.trim()) ? Number(pressureRaw.trim()) : null;
  return {
    observedAt:new Date(time).toISOString(), status:otherBytes === null ? 'NOT_VERIFIED' : 'MEASURED',
    pageSizeBytes:page, totalBytes:physicalTotal,
    strictFreeBytes,wiredBytes,anonymousBytes,compressedBytes,fileBackedBytes,otherBytes,speculativeBytes,purgeableBytes,throttledBytes,
    fileBackedAssessment:assessFileBacked(fileBackedBytes,physicalTotal),
    swapUsedBytes,swapOutPages,
    swapOutDeltaBytes:swapOutPages !== null && Number.isSafeInteger(previousSwapOutPages) && swapOutPages >= previousSwapOutPages
      ? bytes(swapOutPages-previousSwapOutPages,PAGE) : null,
    pressureLevel,processStatus:'NOT_VERIFIED',processes:[],reclaimableCandidatesBytes:null,
    sources:{total:'Node os.totalmem (host physical RAM)',physical:'Darwin vm_stat',swap:'Darwin sysctl vm.swapusage (rounded display units)',
      pressure:'Darwin kern.memorystatus_vm_pressure_level',process:'No approved packaged process-footprint sensor'},
    h3:{requiredStrictFreeBytes:DIRECTOR_REQUIRED_BYTES,nativeRequiredStrictFreeBytes:NATIVE_REQUIRED_BYTES,
      requiredSource:'AI-Movies-go Director native_video_capacity.go: 2373718 x 16384',
      strictFreeBytes,gapBytes:strictFreeBytes === null ? null : Math.max(0,DIRECTOR_REQUIRED_BYTES-strictFreeBytes),
      memoryGateStatus:strictFreeBytes === null?'NOT_VERIFIED':strictFreeBytes>=DIRECTOR_REQUIRED_BYTES?'PASS':'BLOCKED',
      admissionStatus:'NOT_VERIFIED'},
  };
}

export function createMacMemoryLedgerSampler({run=probe,now=Date.now,intervalMs=10000}={}) {
  let last=null, pending=null;
  return totalBytes=>{
    if(pending)return pending;
    if(last&&now()-Date.parse(last.observedAt)<intervalMs)return Promise.resolve(last);
    pending=Promise.all([
      run('/usr/bin/vm_stat',[],1200),
      run('/usr/sbin/sysctl',['-n','vm.swapusage'],1200),
      run('/usr/sbin/sysctl',['-n','kern.memorystatus_vm_pressure_level'],1200),
    ]).then(([raw,swap,pressure])=>{
      last=parseMacMemoryLedger(raw,swap,pressure,totalBytes,now(),last?.swapOutPages);
      return last;
    }).finally(()=>{pending=null;});
    return pending;
  };
}

export function recordMemoryLedgerSample(history, ledger, limit = 60) {
  if (!ledger || ledger.observedAt === history.at(-1)?.observedAt) return history;
  return [...history,{observedAt:ledger.observedAt,strictFreeBytes:ledger.strictFreeBytes,swapUsedBytes:ledger.swapUsedBytes,
    swapOutDeltaBytes:ledger.swapOutDeltaBytes,pressureLevel:ledger.pressureLevel}].slice(-limit);
}
