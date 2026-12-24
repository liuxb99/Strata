// Strict offline gate. No model or service operations.
import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';
const a=process.argv.slice(2),arg=k=>a[a.indexOf('--'+k)+1],dir=arg('dir'),phase=arg('phase'),pairs=Number(arg('pairs'));
const fail=m=>{throw Error(m)},sha=f=>crypto.createHash('sha256').update(fs.readFileSync(f)).digest('hex'),read=f=>JSON.parse(fs.readFileSync(f,'utf8'));
if(!dir||!['compiler','nt8'].includes(phase)||!Number.isInteger(pairs)||pairs<1||pairs>3||(phase==='compiler'&&pairs!==1))fail('bad comparator args');
function arm(n,kind,mode){
 const key=n+'-'+kind+'-'+mode+'-timing',d=path.join(dir,key),s=read(d+'-summary.json'),receipt=read(path.join(d,'input-receipt.json')),result=read(path.join(d,'result.json'));
 if(result.code!==0||result.signal!==null||result.stopped!==null||receipt.mode!=='timing'||receipt.arm!==mode||receipt.libraryKind!==kind||s.kind!==kind||s.arm!==mode||s.mode!=='timing'||s.summary.length!==8||s.fingerprints.length!==16)fail('incomplete arm '+key);
 for(const f of ['stdout','stderr'])if(sha(path.join(d,f+'.log'))!==s.sourceLogSHA256[f]||result[f+'SHA']!==s.sourceLogSHA256[f])fail('raw hash mismatch '+key);
 const samples=fs.readFileSync(path.join(d,'samples.jsonl'),'utf8').trim().split('\n').map(JSON.parse);
 if(samples.length<2||samples[0].freeBytes<40*1024**3||samples.some(x=>x.pressure!==1||x.swapout!==samples[0].swapout||x.freeBytes<8*1024**3))fail('OS guard '+key);
 if(s.summary.some((x,i)=>x.T!==i+1||x.gpuMs.n!==200||!Number.isFinite(x.gpuMs.p50)||x.gpuMs.p50<=0))fail('GPU distribution missing');
 return {key,s,receipt,minimumFree:Math.min(...samples.map(x=>x.freeBytes)),swapout:samples[0].swapout};
}
const details=[],serialMaxAbsCeiling=5.24520874e-6;
for(let n=1;n<=pairs;n++){
 const left=arm(n,phase==='compiler'?'official':'runtime','off'),right=arm(n,'runtime',phase==='compiler'?'off':'on');
 for(const k of ['sourceSHA','binarySHA','modelSHA','ctx','maxT','kv'])if(left.receipt[k]!==right.receipt[k])fail('not same artifact/workload '+k);
 if(left.swapout!==right.swapout)fail('Swapout drift between arms');
 if(phase==='nt8'&&left.receipt.metallibSHA!==right.receipt.metallibSHA)fail('runtime library changed');
  const golden=(x)=>x.s.seq.map(y=>[y.row,y.logits_sha256,y.argmax_sha256]).sort((a,b)=>Number(a[0])-Number(b[0]));
 if(JSON.stringify(golden(left))!==JSON.stringify(golden(right)))fail('cross-arm sequential golden changed');
 const cells=[];

 for(let t=1;t<=8;t++){
 const p=left.s.fingerprints.filter(x=>Number(x.t)===t).sort((a,b)=>Number(a.rep)-Number(b.rep)),q=right.s.fingerprints.filter(x=>Number(x.t)===t).sort((a,b)=>Number(a.rep)-Number(b.rep));
 if(p.length!==2||q.length!==2)fail('fingerprint cells absent');
 const sameLogits=p.every((x,i)=>x.rep===q[i].rep&&x.logits_sha256===q[i].logits_sha256),sameArgmax=p.every((x,i)=>x.rep===q[i].rep&&x.argmax_sha256===q[i].argmax_sha256);
  const rowMap=x=>new Map(x.s.rowfp.filter(y=>Number(y.t)===t).map(y=>[y.rep+'/'+y.row,y]));
 const lrows=rowMap(left),rrows=rowMap(right);
 if(lrows.size!==2*t||rrows.size!==2*t)fail('missing row fingerprints');
 const rowDetails=[...lrows].map(([key,l])=>{const r=rrows.get(key);if(!r||l.ref_logits_sha256!==r.ref_logits_sha256||l.ref_argmax_sha256!==r.ref_argmax_sha256)fail('row identity or golden mismatch');return {key,sameLogits:l.logits_sha256===r.logits_sha256,sameArgmax:l.argmax_sha256===r.argmax_sha256,leftBitDiffs:Number(l.bit_diffs),rightBitDiffs:Number(r.bit_diffs),leftMaxAbs:Number(l.max_abs),rightMaxAbs:Number(r.max_abs)}});
 if(rowDetails.every(x=>x.sameLogits)!==sameLogits||rowDetails.every(x=>x.sameArgmax)!==sameArgmax)fail('row/full fingerprint contradiction');
  const maxLeft=Math.max(...rowDetails.map(x=>x.leftMaxAbs)),maxRight=Math.max(...rowDetails.map(x=>x.rightMaxAbs));
 if(!Number.isFinite(maxLeft)||!Number.isFinite(maxRight)||maxLeft<0||maxRight<0)fail('invalid residual');
 const sameT1Exact=t!==1||(sameLogits&&sameArgmax&&rowDetails.every(x=>x.rightBitDiffs===0&&x.rightMaxAbs===0));
 const serialAccuracy=t===1?sameT1Exact:(sameArgmax&&maxRight<=serialMaxAbsCeiling);
 cells.push({T:t,sameLogits,sameArgmax,rowDetails,maxLeftSerialAbs:maxLeft,maxRightSerialAbs:maxRight,sameT1Exact,serialAccuracy

,left:left.s.summary[t-1].gpuMs,right:right.s.summary[t-1].gpuMs,ratio:right.s.summary[t-1].gpuMs.p50/left.s.summary[t-1].gpuMs.p50});
 }
 details.push({pair:n,left:left.key,right:right.key,minimumFreeBytes:Math.min(left.minimumFree,right.minimumFree),cells});
}
const exact=details.every(x=>x.cells.every(c=>c.sameLogits&&c.sameArgmax)),t8=details.map(x=>x.cells[7].right.p50),threshold=phase==='compiler'||t8.every(x=>x<=30);
const t1Exact=details.every(x=>x.cells[0].sameT1Exact),serialAccuracy=details.every(x=>x.cells.every(c=>c.serialAccuracy)),numericalPass=phase==='compiler'?exact:t1Exact&&serialAccuracy;
const verdict=numericalPass&&threshold?'PASS_SCOPED_SAME_T_TARGET':'FAIL_STOP_RESTORE';
const action=phase==='compiler'?(exact?'PROCEED_TO_RUNTIME_NT8_ONLY':'STOP_COMPILER_EQUIVALENCE_UNPROVED'):!t1Exact?'STOP_T1_NOT_EXACT':!serialAccuracy?'STOP_SERIAL_ACCURACY_ENVELOPE_EXCEEDED':!threshold?'STOP_T8_GT30':t8.every(x=>x<=21)?'T8_LE21_R8_2_PREREQUISITE_ONLY':'T8_21_TO30_R8_2_PREREQUISITE_ONLY';
const originalP50=[11.65791659,13.43418751,15.16225014,16.85433357,27.06043748,31.55054152,36.09610454,34.27531256];
const historicalComparison=phase==='compiler'?details[0].cells.map((c,i)=>({T:c.T,originalR8_0GpuP50:originalP50[i],newOfficialGpuP50:c.left.p50,runtimeOffGpuP50:c.right.p50,runtimeOffVsOriginal:c.right.p50/originalP50[i]})):null;
console.log(JSON.stringify({phase,pairs,verdict,action,t8Ms:t8,historicalComparison
,exactSameTLogitsAtBoundedSamples:exact,serialMaxAbsCeiling,t1Exact,serialAccuracy,numericalPass,crossArmBitwise:exact?'IDENTICAL_AT_SAMPLED_POSITIONS':'NON_BITWISE',details,scope:'same-slot short prefix pos0..7, targets8..15, configured4096 not real 4K; fingerprints at rep0/199 only; serving/cross-slot/native state/DRAM NOT_VERIFIED',note:'Compiler OFF/OFF cross-arm bitwise required; NT8 ON T1 exact, T2–8 serial max-abs <= legacy T2–4 ceiling 5.24520874e-6, no tolerance to legacy T5–8 erroneous logits. historical R8-0 official T8 34.27531256ms lacked cross-process fingerprints; not same-binary equivalence'},null,2));
if(verdict.startsWith('FAIL'))process.exitCode=1;
