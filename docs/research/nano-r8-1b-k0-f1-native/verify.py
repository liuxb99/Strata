from pathlib import Path
import hashlib,json,re
root=Path(__file__).parent
expected={
'K0/canonical':('ad2e94f4b9c11d4904fff6597b6dbb74fcd28a9504bdd33a0c5e34b582cc8f1b','14b91e0e2c9367b289ad47e430e42436ebc1a26e76b9a2185c8a29af4aa62f0d',r'CANON_SUMMARY cases=32 routecases=16 canonical_bitdiff=0 current_bitdiff=45260 legacy_R4_vs_R2_bitdiff=155020 canonical_max_abs=0 current_max_abs=8.58307e-06'),
'K0/dsa':('024ead0a11c1a3382019e8950d05b29c89037fb9947556b757c76d40541e8293','14b91e0e2c9367b289ad47e430e42436ebc1a26e76b9a2185c8a29af4aa62f0d',r'PASS K0_DSA cases=20 negative_bits=195360 split32_batch_exact=1 guards=1'),
'K0/width':('4177265aa0e0e580f726c76551ce6d344732010f96e03d974021342bcf49acf1','14b91e0e2c9367b289ad47e430e42436ebc1a26e76b9a2185c8a29af4aa62f0d',r'PASS K0 exact-width runtime diagnostic generic_cases=8 routed=20 shared=32 multi=8 scalar_samples=1280 batch_exact=1 guards=1'),
'F1/multi':('226ae4a9c89c196099cc4d2dede3b2e474ff7c452c10ecb6101b4d64a2ba01a9','796a665921b13a553dc06d196c8a9a6c592357706cc1ec810b4967d67603745e',r'PASS F1 native synthetic cases=32 words=33792 no_model=1 timing=NOT_MEASURED')}
summary={}
for p,(binary,shader,marker) in expected.items():
 d=root/p;result=json.loads((d/'result.json').read_text())
 assert result['code']==0 and result['stopped'] is None
 assert result['binarySHA']==binary and result['shaderSHA']==shader
 for k in ('stdout','stderr'):
  assert hashlib.sha256((d/(k+'.log')).read_bytes()).hexdigest()==result[k+'SHA']
 text=(d/'stdout.log').read_text()
 assert len(re.findall(marker,text))==1 and not (d/'stderr.log').read_bytes()
 samples=[json.loads(s) for s in (d/'samples.jsonl').read_text().splitlines()]
 assert len(samples)>=2 and all(s['pressure']==1 and s['running']==0 and s['queued']==0 and s['swapout']==samples[0]['swapout'] for s in samples)
 summary[p]={'verdict':'PASS_KERNEL_FIXTURE_ONLY','samples':len(samples),'minFreeGiB':min(s['freeBytes'] for s in samples)/2**30,'swapoutDelta':samples[-1]['swapout']-samples[0]['swapout']}
print(json.dumps({'scope':'native synthetic only; full model/C0-C7/speed/production NOT_VERIFIED','fixtures':summary},indent=2))
