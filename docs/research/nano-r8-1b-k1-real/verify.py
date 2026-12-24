from pathlib import Path
import json,hashlib,subprocess
r=Path(__file__).parent;d=r/'actual';s=r/'source'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
a=json.loads((d/'input-receipt.json').read_text());b=json.loads((d/'result.json').read_text());p=a['pins']
assert p==b['pins'] and b['code']==0 and b['signal'] is None and b['stopped'] is None and (d/'native.rc').read_text().strip()=='0'
for k,f in {'source':'k1-selected-fixture.mm','contract':'k1_contract.hpp','fragment':'k1_q8_row_blocking.metal.inc','combined':'nc_kernels_k0_k1.metal','parser':'parse-k1.mjs','parserControls':'parser-test.log'}.items():assert sha(s/f)==p[k],k
base=(s/'nc_kernels_k0_k1.metal').read_bytes();suffix=(s/'k1_q8_row_blocking.metal.inc').read_bytes()
assert base.endswith(suffix) and hashlib.sha256(base[:-len(suffix)]).hexdigest()==p['base']
for k in ('stdout','stderr'):assert sha(d/(k+'.log'))==b[k+'SHA']
assert not (d/'stderr.log').read_bytes()
ss=[json.loads(l) for l in (d/'samples.jsonl').read_text().splitlines()]
assert len(ss)>=2 and ss[0]['freeBytes']>=a['minAdmissionFreeBytes']
assert all(x['freeBytes']>=a['minRuntimeFreeBytes'] and x['pressure']==1 and x['running']==x['queued']==0 and x['swapout']==ss[0]['swapout'] and x['slots']==4 and x['kv']=='q4_0' and x['images']==1 and x['sharedRO'] for x in ss)
out=subprocess.check_output(['node',str(s/'parse-k1.mjs'),'--stdout',str(d/'stdout.log'),'--rc',str(d/'native.rc'),'--source-sha',p['combined']])
assert out==(r/'replay.json').read_bytes()
assert (r/'parser-independent-replay.log').read_bytes()==(s/'parser-test.log').read_bytes()
j=json.loads(out)
assert j['verdict']=='PASS_COMPLETE_SAMPLED_NUMERICAL_CONTROL' and len(j['results'])==128 and all(v['gpuMs']['n']==20 for v in j['results'].values())
assert len(j['k1M8RL4Threshold'])==4 and not any(v['reduce25'] for v in j['k1M8RL4Threshold'])
assert j['receiptSHA256']==sha(d/'stdout.log')
print(json.dumps(dict(numerical='PASS_SELECTED_PRIMITIVES_ONLY',rl4_performance_gate='FAIL_ALL_FOUR',samples=sum(v['gpuMs']['n'] for v in j['results'].values()),minFreeGiB=min(x['freeBytes'] for x in ss)/2**30,swapoutDelta=0,summarySHA=sha(r/'replay.json'),rawSHA=sha(d/'stdout.log'),scope='selected real Q8 weights, synthetic input, no full forward'),indent=2))
