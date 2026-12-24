// Offline parser: stdout/stderr separate, no inference, no service.
// Inputs: node parse-x0.mjs --stdout FILE --stderr FILE --max-t 8 --iters 200 --mode timing
import fs from 'node:fs';import crypto from 'node:crypto';
const argv=process.argv.slice(2),arg=k=>argv[argv.indexOf('--'+k)+1], fail=m=>{throw Error(m)};
const a=arg('stdout'),b=arg('stderr'),T=Number(arg('max-t')),I=Number(arg('iters')),mode=arg('mode');
if(!a||!b||!['timing','stage-profile'].includes(mode)||!Number.isInteger(T)||T<1||T>8||!Number.isInteger(I)||I<1||I>2000)fail('usage/shape');
const h=x=>crypto.createHash('sha256').update(x).digest('hex'),so=fs.readFileSync(a),se=fs.readFileSync(b);
const rows=(buf,prefix)=>buf.toString().split('\n').filter(x=>x.startsWith(prefix+' ')).map(x=>Object.fromEntries(x.split(/\s+/).slice(1).filter(x=>x.includes('=')).map(x=>[x.slice(0,x.indexOf('=')),x.slice(x.indexOf('=')+1)])));
const finite=(x,k)=>{let v=Number(x[k]);if(x[k]===undefined||!Number.isFinite(v))fail('missing/nonfinite '+k);return v}, integer=(x,k)=>{let v=finite(x,k);if(!Number.isSafeInteger(v))fail('bad integer '+k);return v};
const m=rows(so,'X0_META'),arm=arg('arm');if(T>4&&(!['off','on'].includes(arm)||m.length!==1||integer(m[0],'max_t')!==T||integer(m[0],'xsv_nt8')!==(arm==='on'?1:0)))fail('R8 maxT/arm marker missing');if(m.length!==1||m[0].mode!==mode||integer(m[0],'ctx')!==4096||integer(m[0],'iters')!==I||integer(m[0],'prefix')!==8||integer(m[0],'warmup')!==4||integer(m[0],'head_q8_logical_bytes_per_forward')!==855638016)fail('meta mismatch');
const kind=arg('library-kind');if(!['official','runtime'].includes(kind)||kind==='official'&&arm==='on'||integer(m[0],'actual_pos0')!==8||integer(m[0],'runtime_msl')!==(kind==='runtime'?1:0))fail('library identity or position mismatch');
const runtime=rows(se,'R8_RUNTIME_MSL_LOADED');
if(kind==='runtime'){if(runtime.length!==1||runtime[0].source_sha256!=='d37995da31c82cb9596a7ea696655031288e3299018f1f911939cb1ae6eb5372'||integer(runtime[0],'symbols')!==184||runtime[0].language!=='4.0'||integer(runtime[0],'fast_math')!==0||integer(runtime[0],'default_macros')!==1||runtime[0].offline_equivalence!=='NOT_VERIFIED')fail('runtime compiler receipt mismatch');}else if(runtime.length)fail('unexpected runtime compile');
const complete=rows(se,'R8_X0_TARGET_FORWARD_COMPLETE');
if(complete.length!==1||integer(complete[0],'timing_only_for_T5_8')!==1||integer(complete[0],'same_slot_only')!==1||complete[0].batch_invariance!=='NOT_VERIFIED')fail('completion marker mismatch');
if(rows(se,'RID_GPU').some(x=>x.status!=='4'))fail('noncompleted native fence');
const fingerprints=rows
(so,'X0_FINGERPRINT');
if(fingerprints.length!==T*(I===1?1:2))fail('fingerprint count');
for(let t=1;t<=T;t++){
 const f=fingerprints.filter(x=>integer(x,'t')===t);
 if(f.length!==(I===1?1:2)||new Set(f.map(x=>integer(x,'rep'))).size!==f.length||f.some(x=>![0,I-1].includes(integer(x,'rep'))||!(/^[0-9a-f]{64}$/.test(x.logits_sha256??''))||!(/^[0-9a-f]{64}$/.test(x.argmax_sha256??'')))||f.some(x=>x.logits_sha256!==f[0].logits_sha256||x.argmax_sha256!==f[0].argmax_sha256))fail('fingerprint missing/mismatch T'+t);
}
const seq=rows(so,'X0_SEQ_FINGERPRINT'),rowfp=rows(so,'X0_ROW_FINGERPRINT');
const goodHash=x=>/^[0-9a-f]{64}$/.test(x??'');
if(seq.length!==T||new Set(seq.map(x=>integer(x,'row'))).size!==T||seq.some(x=>integer(x,'row')<0||integer(x,'row')>=T||!goodHash(x.logits_sha256)||!goodHash(x.argmax_sha256)))fail('sequential fingerprint invalid');
if(rowfp.length!==T*(T+1)/2*(I===1?1:2))fail('row fingerprint count');
const sf=new Map(seq.map(x=>[integer(x,'row'),x]));
const sample=rows

(so,'X0_SAMPLE'),gpu=rows(se,'RID_GPU').filter(x=>x.phase==='x0_forward'),parity=rows(so,'X0_PARITY'),kern=rows(so,'X0_KERNEL');
if(sample.length!==T*I||gpu.length!==T*I)fail('sample/native count');
if(rows(so,'RID_GPU').length||rows(se,'X0_SAMPLE').length)fail('streams mixed');
if(new Set(sample.map(x=>x.rid)).size!==sample.length||new Set(gpu.map(x=>x.rid)).size!==gpu.length)fail('duplicate RID');
const byRid=new Map(gpu.map(x=>[x.rid,x]));const byT=Array.from({length:T},()=>[]);
for(const s of sample){const t=integer(s,'t'),rep=integer(s,'rep'),v=byRid.get(s.rid);if(t<1||t>T||rep<0||rep>=I||!v||v.status!=='4'||integer(v,'seq')!==1||integer(v,'pos')!==8)fail('bad sample/phase/RID');const lo=finite(v,'gpu_start'),hi=finite(v,'gpu_end'),obs=finite(v,'observed'),host=finite(s,'host_total_ms'),wait=finite(s,'host_commit_wait_ms');if(!(hi>lo&&lo>0&&obs>=hi&&host>0&&wait>0&&host+0.25>=wait))fail('bad GPU/host timing');byT[t-1].push({rep,gpu:(hi-lo)*1000,host,wait,host_to_observed:(obs-hi)*1000});}
const dist=x=>{const s=[...x].sort((a,b)=>a-b),q=p=>{let i=(s.length-1)*p,j=Math.floor(i);return s[j]+(s[Math.ceil(i)]-s[j])*(i-j)};return {n:s.length,min:s[0],p50:q(.5),p95:q(.95),max:s.at(-1)}};
const summary=[];
for(let t=1;t<=T;t++){const s=byT[t-1],ps=parity.filter(x=>integer(x,'t')===t),ks=kern.filter(x=>integer(x,'t')===t);if(s.length!==I||new Set(s.map(x=>x.rep)).size!==I)fail('duplicate/missing repeat');const expected=I===1?1:2;if(ps.length!==expected||new Set(ps.map(x=>integer(x,'rep'))).size!==expected||!ps.every(x=>[0,I-1].includes(integer(x,'rep'))&&integer(x,'repeat_equal')===1&&integer(x,'nonfinite')===0&&integer(x,'argmax_diffs')===0&&finite(x,'max_abs')>=0&&integer(x,'bit_diffs')>=0&&integer(x,'bit_diffs')<=t*262144&&(t!==1||integer(x,'bit_diffs')===0)))fail('native repeat/finite/parity failure T'+t);
for(const p of ps){
 const r=integer(p,'rep'),f=rowfp.filter(x=>integer(x,'t')===t&&integer(x,'rep')===r);
 if(f.length!==t||new Set(f.map(x=>integer(x,'row'))).size!==t)fail('row fingerprint coverage');
 let b=0,ad=0,nf=0,ma=0;
 for(const x of f){const row=integer(x,'row'),g=sf.get(row),bits=integer(x,'bit_diffs'),n=integer(x,'nonfinite'),mx=finite(x,'max_abs');
 if(row<0||row>=t||!g||!goodHash(x.logits_sha256)||!goodHash(x.argmax_sha256)||x.ref_logits_sha256!==g.logits_sha256||x.ref_argmax_sha256!==g.argmax_sha256||bits<0||bits>262144||n!==0||mx<0||(x.logits_sha256===g.logits_sha256)!==(bits===0)||x.argmax_sha256!==g.argmax_sha256)fail('row/reference mismatch T'+t+' row'+row);
 b+=bits;nf+=n;ma=Math.max(ma,mx);ad+=x.argmax_sha256===g.argmax_sha256?0:1;
 }
 if(b!==integer(p,'bit_diffs')||nf!==integer(p,'nonfinite')||ad!==integer(p,'argmax_diffs')||Math.abs(ma-finite(p,'max_abs'))>1e-10)fail('row aggregate mismatch');
}
if(mode==='stage-profile'&&
(!ks.length||new Set(ks.map(x=>x.name)).size!==ks.length||ks.some(x=>integer(x,'calls')<1||finite(x,'total_ms')<=0)))fail('kernel profile missing/invalid T'+t);
if(mode==='timing'&&ks.length)fail('timing mode has profile overhead');
const perKernel=ks.map(x=>({name:x.name,calls:integer(x,'calls'),gpuTotalMs:finite(x,'total_ms'),readBytesObserved:'NOT_VERIFIED_NO_HARDWARE_COUNTER',logicalReadBytes:'NOT_ATTRIBUTABLE_BY_KERNEL_NAME_ALONE'}));let p50=dist(s.map(x=>x.gpu)).p50;
summary.push({T:t,gpuMs:dist(s.map(x=>x.gpu)),hostMs:dist(s.map(x=>x.host)),hostCommitWaitMs:dist(s.map(x=>x.wait)),observedAfterGpuMs:dist(s.map(x=>x.host_to_observed)),gpuMsPerRow:p50/t,parity:ps,kernelProfile:perKernel,kernelTotalMs:perKernel.reduce((n,k)=>n+k.gpuTotalMs,0),logicalHeadBytesPerForward:855638016,logicalHeadOnlyLowerBoundGBpsOverWholeForward:855638016/(p50/1000)/1e9});}
console.log(JSON.stringify({scope:'same-slot target forward; timing and stages separate; not serving throughput, DRAM bandwidth, or cross-slot state parity',sourceLogSHA256:{stdout:h(so),stderr:h(se)},meta:m[0],mode,arm,kind,fingerprints,seq,rowfp,actualContext:{capacity:4096,prefixPositions:'0..7',targetFirstPosition:8,targetLastPositionByT:summary.map(x=>({T:x.T,last:7+x.T})),note:'short prefix, not actual 4096-token workload'},summary,stopS8_0:T===8&&mode==='timing'?summary[7].gpuMs.p50>30:'NOT_APPLICABLE',counterBandwidth:'NOT_VERIFIED; no DRAM byte counter supplied',note:'X0 parity describes same-T repeats and T1 reference differences only. Cross-T exactness/production safety not implied.'},null,2));
