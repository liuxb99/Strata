import hashlib,json,pathlib,subprocess,sys
r=pathlib.Path(__file__).resolve().parent
d=r/'actual'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
a=json.loads((d/'input-receipt.json').read_text());b=json.loads((d/'result.json').read_text())
assert b['code']==0 and b['stopped'] is None and b['elapsedSeconds']<=a['deadlineSeconds']==30
for k in ('sourceSHA','parserSHA','binarySHA','librarySHA'):assert a[k]==b[k]
assert sha(r/'source/real_gdp_bench.mm')==a['sourceSHA']
assert sha(r/'source/parse_real_gdp.py')==a['parserSHA']
for name in ('stdout','stderr','samples'):
 p=d/(name+('.jsonl' if name=='samples' else '.log'));assert sha(p)==b[name+'SHA']
assert not (d/'stderr.log').read_bytes()
ss=[a['baseline']]+[json.loads(l) for l in (d/'samples.jsonl').read_text().splitlines()]
assert len(ss)>=3
assert all(x['pressure']==1 and x['running']==x['queued']==0 and x['freeBytes']>=a['minFreeBytes']==16*2**30 and x['swapout']==ss[0]['swapout'] for x in ss)
actual=subprocess.check_output([sys.executable,str(r/'source/parse_real_gdp.py'),str(d/'stdout.log'),str(b['code'])])
assert actual==(r/'replay.json').read_bytes()
z=json.loads(actual)
assert z['samples']==256 and z['row_hashes']==144 and z['sampled_oracles']==32 and z['exact_same_M'] and z['sampled_oracle_historical_exact'] and z['full_model']=='NOT_RUN'
print(json.dumps(dict(verdict='PASS_SELECTED_GDP_DIAGNOSTIC_ONLY',minFreeGiB=min(x['freeBytes'] for x in ss)/2**30,pressure=1,swapoutDelta=0,rawSHA=sha(d/'stdout.log'),summarySHA=sha(r/'replay.json'),samples=z['samples'],rowHashes=z['row_hashes'],oracles=z['sampled_oracles'],scope=z['scope']),indent=2))
