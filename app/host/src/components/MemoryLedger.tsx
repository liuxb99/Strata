import { ReferenceSpark } from './charts';
import { localeTag, tr } from '../lib/i18n';
import { observedMemoryManagement, memoryByteCount, memoryGateReading, physicalMemoryPartition, type MemoryLedger, type MemoryLedgerHistory } from '../lib/memory-ledger';

const gib = (value: unknown) => memoryByteCount(value) ? value / 1073741824 : null;
const count = (value: unknown) => memoryByteCount(value) ? value.toLocaleString(localeTag()) : tr('Unknown');
const size = (value: unknown) => {
  const n = gib(value);
  if (n === null) return tr('Unknown');
  if (n > 0 && n < .01) return `${(n * 1024).toLocaleString(localeTag(), { maximumFractionDigits: 2 })} MiB`;
  return `${n.toLocaleString(localeTag(), { maximumFractionDigits: 2 })} GiB`;
};
const state = (value?: string) => value === 'PASS' ? tr('Pass') : value === 'BLOCKED' ? tr('Blocked') : tr('Not verified');

export function MemoryLedgerCard({ ledger, history = [] }: { ledger: MemoryLedger; history?: MemoryLedgerHistory }) {
  const partition = physicalMemoryPartition(ledger);
  const h3 = ledger.h3;
  const gate = memoryGateReading(ledger);
  const observed = Date.parse(ledger.observedAt);
  const recent = history.map(sample => ({ ...sample, time: Date.parse(sample.observedAt) }))
    .filter(sample => Number.isFinite(sample.time) && sample.time <= observed && sample.time >= observed - 60_000)
    .sort((a, b) => a.time - b.time);
  const trends = ([
    ['Swap used', 'GiB', recent.map(sample => gib(sample.swapUsedBytes))],
    ['Swap-out delta (page-equivalent)', 'MiB', recent.map(sample => memoryByteCount(sample.swapOutDeltaBytes) ? sample.swapOutDeltaBytes / 1048576 : null)],
    ['Pressure level', tr('level'), recent.map(sample => memoryByteCount(sample.pressureLevel) ? sample.pressureLevel : null)],
  ] as const).filter(([, , samples]) => samples.filter(value => value !== null).length >= 2);
  const management = observedMemoryManagement(ledger);
  return <section className="st-card monitor-ledger" aria-label={tr('Physical memory ledger')}>
    <header className="section-toolbar"><div><h2 className="h4">{tr('Physical memory ledger')}</h2>
      <p className="muted small">{tr('CPU and GPU share one physical memory pool. Do not add their readings together.')}</p></div>
      {Number.isFinite(observed) ? <time className="muted small" dateTime={ledger.observedAt}>{tr('Sampled {0}', [new Date(observed).toLocaleString(localeTag())])}</time> : null}
    </header>
    {partition ? <>
      <p className="num"><strong>{tr('{0} total physical memory', [size(partition.total)])}</strong></p>
      <div className="monitor-ledger__stack" role="img" aria-label={tr('{0} total physical memory', [size(partition.total)])}>
        {partition.parts.filter(part => part.bytes > 0).map(part => <span key={part.key} data-memory-kind={part.key}
          style={{ flexBasis: `${part.bytes / partition.total * 100}%` }} title={`${tr(part.label)}: ${size(part.bytes)}`}/>)}
      </div>
      <dl className="monitor-ledger__facts">
        {partition.parts.map(part => <div key={part.key}><dt><i data-memory-kind={part.key} aria-hidden="true"/>{tr(part.label)}</dt><dd>{size(part.bytes)}</dd></div>)}
      </dl>
    </> : <p className="muted">{tr('Physical memory breakdown unknown: the available readings do not verify a complete, non-overlapping total.')}</p>}
    <p className="small muted">{tr('Speculative: {0} · Purgeable: {1}. These are annotations, not additional available memory.', [size(ledger.speculativeBytes), size(ledger.purgeableBytes)])}</p>
    <div className="monitor-ledger__details">
      <div>
        <h3 className="h4">{tr('Memory pressure and swap')}</h3>
        <dl className="monitor-ledger__facts">
          <div><dt>{tr('Pressure level')}</dt><dd>{count(ledger.pressureLevel)}</dd></div>
          <div><dt>{tr('Swap used')}</dt><dd>{size(ledger.swapUsedBytes)}</dd></div>
          <div><dt>{tr('Swap-out delta (page-equivalent)')}</dt><dd>{size(ledger.swapOutDeltaBytes)}</dd></div>
          <div><dt>{tr('Total swap-out pages')}</dt><dd>{count(ledger.swapOutPages)}</dd></div>
        </dl>
        {trends.length ? <><p className="small muted">{tr('Sample history, ordered by observation.')}</p><div className="monitor-ledger__trend">
          {trends.map(([label, unit, samples]) => <div key={label}><small>{tr(label)}</small>
            <ReferenceSpark label={tr(label)} unit={unit} timestamps={recent.map(sample => sample.time)} data={samples}/></div>)}
        </div></> : <p className="small muted">{tr('Not enough measured samples for a trend.')}</p>}
      </div>
      <div>
        <h3 className="h4">{tr('H3 memory readiness')}</h3>
        <dl className="monitor-ledger__facts">
          <div><dt>{tr('Strict physical free')}</dt><dd>{size(h3?.strictFreeBytes)}</dd></div>
          <div><dt>{tr('Required strict free')}</dt><dd>{size(h3?.requiredStrictFreeBytes)}</dd></div>
          <div><dt>{tr('Shortfall')}</dt><dd>{size(gate?.gap)}</dd></div>
          <div><dt>{tr('Memory threshold')}</dt><dd>{state(gate?.status)}</dd></div>
          <div><dt>{tr('Actual admission')}</dt><dd>{state(management.admissionStatus)}</dd></div>
        </dl>
        <p className="small muted">{tr('Meeting the memory threshold does not grant permission to start H3.')}</p>
      </div>
    </div>
    <section aria-label={tr('AI memory management')}>
      <h3 className="h4">{tr('AI memory management')}</h3>
      <dl className="monitor-ledger__facts">
        <div><dt>{tr('File-backed')}</dt><dd>{size(management.fileBackedBytes)}</dd></div>
        <div><dt>{tr('Unclassified file-backed bytes')}</dt><dd>{size(management.unclassifiedBytes)}</dd></div>
        <div><dt>{tr('Verified reclaimable bytes')}</dt><dd>{size(management.verifiedReclaimableBytes)}</dd></div>
        <div><dt>{tr('Guaranteed additional capacity')}</dt><dd>{size(management.guaranteedReclaimableBytes)}</dd></div>
        <div><dt>{tr('Proposed action and expected impact')}</dt><dd>{tr('Unknown')}</dd></div>
        <div><dt>{tr('Director approval')}</dt><dd>{state(management.actionStatus)}</dd></div>
        <div><dt>{tr('Before and after memory')}</dt><dd>{tr('Unknown')}</dd></div>
      </dl>
      <p className="small muted">{tr('File-backed pages are measured, not guaranteed reclaimable. No verified Director plan or receipt is connected.')}</p>
      <button type="button" className="btn" disabled>{tr('Request Director approval')}</button>
    </section>
  </section>;
}
