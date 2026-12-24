from pathlib import Path
import hashlib,json,subprocess,sys,os
r=Path(__file__).parent;source=r/'source'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
for m,f in [('width','width_fixture.mm'),('real','real_gdp_bench.mm')]:
 d=r/m;x=json.loads((d/'result.json').read_text());assert x['sourceSHA']==sha(source/f) and x['librarySHA']==sha(source/'nc_kernels.metal')
 out=subprocess.check_output([sys.executable,str(source/'verify_guarded.py'),str(d)],env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1'})
 assert out==(r/(m+'-summary.json')).read_bytes()
 a=json.loads(out);assert a['receipt_verified'] and a['swapout_delta']==0
 if m=='width':assert a['result']['cases']==32 and a['result']['words']==33792
 else:assert a['result']['samples']==256 and a['result']['row_hashes']==144 and a['result']['sampled_oracles']==32 and a['result']['exact_same_M'] and a['result']['sampled_oracle_historical_exact']
 print(m,'PASS receipt/source/raw replay',sha(r/(m+'-summary.json')))
print('selected numerical only; no full model/production/speed extrapolation')
