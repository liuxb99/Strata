// Isolated native DMTP service acceptance. No request unless --execute.
// All synthetic inputs, only loopback port18182 and existing stage profile.
import fs from 'node:fs';import path from 'node:path';import crypto from 'node:crypto';
const argv=process.argv.slice(2),sha=b=>crypto.createHash('sha256').update(b).digest('hex'),read=p=>fs.readFileSync(p),sleep=ms=>new Promise(r=>setTimeout(r,ms));
const fields=l=>Object.fromEntries(l.split(/\s+/).filter(x=>x.includes('=')).map(x=>{const i=x.indexOf('=');return [x.slice(0,i),x.slice(i+1)]}));
const prompts=[
 'Continue a catalog of fictional neutral item names, numbered consecutively. Give one short item description per line, at least 80 lines. Begin immediately at number 1; do not summarize or finish early.',
 'Write a plain text list of at least 100 different hypothetical museum inventory labels with number, object and color. Keep consistent numbering and no introduction. Continue until all 100 labels are written.',
 'Generate a long CSV-style synthetic list of distinct imaginary hiking trail labels: index, landscape, distance in kilometers, difficulty. At least 100 rows. No markdown, no explanation, and continue row by row.',
 'Provide a detailed neutral technical glossary of everyday computer and engineering concepts. Write numbered entries with term and one concise definition. At least 100 entries, no conclusion or introductory paragraph.'
];
const shaFile=p=>sha(read(p));
const fail=m=>{throw Error(m)};
function parseTrace(trace,rids){
 const lines=trace.split('\n'),all=lines.filter(x=>x.startsWith('RID_GPU ')).map(fields),dmtp=lines.filter(x=>x.startsWith('Q8_DMTP_RECEIPT ')).map(fields),
 members=lines.filter(x=>x.startsWith('Q8_COHORT_MEMBER ')).map(fields),groups=lines.filter(x=>x.startsWith('Q8_SERVICE_COHORT ')).map(fields);
 const result=rids.map(rid=>{const a=all.filter(x=>x.rid===rid),rounds=dmtp.filter(x=>x.rid===rid).sort((x,y)=>+x.round-+y.round);
  const dec=a.filter(x=>x.phase?.startsWith('decode')).sort((x,y)=>+x.gpu_start-+y.gpu_start);
  let gaps=[],end=0;for(const v of dec){if(end&&+v.gpu_start>end)gaps.push(+v.gpu_start-end);end=Math.max(end,+v.gpu_end);}
  gaps.sort((a,b)=>a-b);
  const seqOK=a.every((x,i)=>+x.seq===i+1&&x.status==='4'&&+x.gpu_end>+x.gpu_start);
  const roundOK=rounds.every((x,i)=>+x.round===i+1&&[1,2,3].includes(+x.depth)&&+x.accepted>=0&&+x.accepted<=+x.depth&&+x.emitted>=1&&+x.emitted<=+x.accepted+1&&
   (!i||+x.pos===+rounds[i-1].pos+ +rounds[i-1].emitted&&+x.Tc===+rounds[i-1].emitted&&+x.Lm===+rounds[i-1].pos)&&
   ['logits_sha256','hrows_sha256','drafted_sha256','verified_sha256','accepted_sha256','gdp_r_sha256','gdp_c_sha256'].every(k=>/^[0-9a-f]{64}$/.test(x[k]??'')));
  return {rid,seqOK,roundOK,rounds,decodeCB:dec.length,decodeStart:dec.length?+dec[0].gpu_start:null,decodeEnd:dec.length?end:null,
   gapP95ms:gaps.length?gaps[Math.ceil(gaps.length*.95)-1]*1000:0,gapMaxMs:gaps.length?gaps.at(-1)*1000:0,
   draftCount:rounds.reduce((s,x)=>s+ +x.depth,0),acceptedCount:rounds.reduce((s,x)=>s+ +x.accepted,0),
   emittedAfterFirst:rounds.reduce((s,x)=>s+ +x.emitted,0),depths:[...new Set(rounds.map(x=>+x.depth))].sort()};
 });
 const grp=Object.entries(Object.groupBy(members,x=>x.event+'/'+x.group)).map(([key,rows])=>({key,rows,distinct:[...new Set(rows.map(x=>x.rid))].length,
  allVerify:rows.every(x=>+x.verify_rows>=2&&+x.verify_rows<=3&&+x.local_row>=0&&+x.local_row<+x.verify_rows),
  matched:rows.every(x=>result.find(y=>y.rid===x.rid)?.rounds.some(y=>+y.pos===+x.pos&&+y.depth+1===+x.verify_rows))}));
 const eventProof={};let currentEvent=null;for(const line of lines){if(line.startsWith('Q8_COHORT_MEMBER '))currentEvent=fields(line).event;else if(line.startsWith('Q8_SERVICE_COHORT ')){if(currentEvent!==null)eventProof[currentEvent]=fields(line);currentEvent=null;}}
 const mixedVerifyGroups=grp.filter(x=>{const event=x.key.split('/')[0],v=eventProof[event];return x.distinct>=2&&x.allVerify&&x.matched&&x.rows.length<=4&&v&&+v.head_dispatches<+v.original_dispatches;});
 const mixedDepthGroups=mixedVerifyGroups.filter(x=>new Set(x.rows.map(r=>r.verify_rows)).size>=2);
 const memberKeys=new Set(grp.flatMap(g=>g.rows.map(x=>[x.event,x.rid,x.pos,x.local_row].join('/'))));
 const totalMemberRows=grp.reduce((s,x)=>s+x.rows.length,0);
 return {rids:result,members:grp,memberUnique:memberKeys.size===totalMemberRows,groups,
  mixedVerifyGroups:mixedVerifyGroups.length,mixedDepthGroups:mixedDepthGroups.length,actualHeadDispatches:groups.reduce((s,x)=>s+ +x.head_dispatches,0),originalHeadDispatches:groups.reduce((s,x)=>s+ +x.original_dispatches,0)};
}
function compare(a,b){
 const errors=[],check=(x,m)=>{if(!x)errors.push(m)};
 check(a.arm==='off'&&b.arm==='on','arm');check(a.binarySHA===b.binarySHA&&a.metallibSHA===b.metallibSHA&&a.configSHA===b.configSHA&&a.phase===b.phase&&a.load===b.load,'same binary/config/phase/load');
 check(a.safety&&b.safety&&!a.runError&&!b.runError,'pressure/drain/request setup');check(a.cohortEnabled===false&&b.cohortEnabled===true,'actual launch cohort flags');check(a.requests.length===b.requests.length&&a.requests.length===a.load+1,'request count');
 for(let i=0;i<a.requests.length;i++){const x=a.requests[i],y=b.requests[i];check(x.promptSHA===y.promptSHA&&x.http===200&&y.http===200&&!x.error&&!y.error&&x.usage&&y.usage&&x.finish===y.finish&&['stop','length'].includes(x.finish), 'request '+i+' finish/config');check(x.rawSHA===y.rawSHA&&x.usage?.completion_tokens===y.usage?.completion_tokens,'request '+i+' output/usage mismatch');}
 const per=[];let alignmentIncomplete=false;
 if(a.phase==='correctness'){
  check(a.native.rids.length===a.load+1&&b.native.rids.length===b.load+1,'native RID mapping completeness');check(a.native.groups.length===0,'off arm unexpectedly coalesced');
  for(let i=0;i<a.native.rids.length;i++){
   const x=a.native.rids[i],y=b.native.rids[i];if(!y){errors.push('missing native RID '+i);continue}
   check(x.seqOK&&y.seqOK&&x.roundOK&&y.roundOK,'native receipt sequence '+i);check(x.rounds.length>0&&y.rounds.length>0,'no DMTP round '+i);
   const keys=['round','pos','Tc','Lm','depth','accepted','emitted','logits_sha256','hrows_sha256','drafted_sha256','verified_sha256','accepted_sha256','gdp_r_sha256','gdp_c_sha256'];
   const deltas=[];let aligned=0;const alignKey=r=>[r.pos,r.depth,r.Tc,r.Lm].join('/');const byPos=new Map(y.rounds.map(r=>[alignKey(r),r]));
   for(const r of x.rounds){const z=byPos.get(alignKey(r));if(!z)continue;aligned++;for(const k of keys.filter(k=>k!=='round'))if(r[k]!==z[k])deltas.push({pos:r.pos,depth:r.depth,field:k});}
   const exactAlignment=aligned===x.rounds.length&&aligned===y.rounds.length&&x.rounds.length>0;
   if(!exactAlignment)alignmentIncomplete=true;check(!deltas.length,'aligned per-round state/logits/IDs mismatch '+i);
   const nx=a.requests[i].usage?.completion_tokens,ny=b.requests[i].usage?.completion_tokens;
   // If DMTP backoff produced a plain suffix, accepted hash coverage ends before full stream.
   per.push({index:i,dmptRounds:[x.rounds.length,y.rounds.length],drafted:[x.draftCount,y.draftCount],accepted:[x.acceptedCount,y.acceptedCount],depths:[x.depths,y.depths],alignedRounds:aligned,exactAlignment,receiptDeltas:deltas,
    fullDMTPReceiptCoverage:x.emittedAfterFirst+1===nx&&y.emittedAfterFirst+1===ny,initialAndPlainTokenIDS:'NOT_VERIFIED',activeKV_MTPRing:'NOT_VERIFIED'});
  }
 }
 check(b.native.memberUnique,'duplicate group row');
 const genuine=b.native.mixedVerifyGroups>0&&b.native.actualHeadDispatches<b.native.originalHeadDispatches;
 const correctness=a.phase==='correctness'?(errors.length?'FAIL':alignmentIncomplete?'PARTIAL_HTTP_PARITY_ROUND_ALIGNMENT_CHANGED':'HASH_AND_HTTP_PARITY_PASS_LIMITED'):(errors.length?'FAIL':'HTTP_PARITY_PERF_ONLY');
 return {verdict:correctness,errors,per,cohortProof:a.phase==='correctness'&&a.load>0?(genuine?'ACTUAL_CROSS_SLOT_VERIFY_GROUP_REDUCED':'NOT_PROVEN'):'NOT_REQUIRED_FOR_LOAD0_OR_PERF',mixedVerifyGroups:b.native.mixedVerifyGroups,mixedDepthProof:b.native.mixedDepthGroups>0?'ACTUAL_MIXED_DEPTH_HEAD_GROUP_REDUCED':'NOT_PROVEN',mixedDepthGroups:b.native.mixedDepthGroups,
  actualHeadDispatches:b.native.actualHeadDispatches,originalHeadDispatches:b.native.originalHeadDispatches,wall_ms:[a.wallMs,b.wallMs],aggregateTok_s:[a.aggregateTok_s,b.aggregateTok_s],
  fairness:a.requests.map((x,i)=>({index:i,ttftMs:[x.ttftMs,b.requests[i]?.ttftMs],wallMs:[x.wallMs,b.requests[i]?.wallMs],chunkGapP95Ms:[x.chunkGapP95Ms,b.requests[i]?.chunkGapP95Ms],rate:[(x.usage?.completion_tokens??0)/(x.wallMs/1000),(b.requests[i]?.usage?.completion_tokens??0)/(b.requests[i]?.wallMs/1000)],nativeGapP95Ms:[a.native.rids[i]?.gapP95ms??null,b.native.rids[i]?.gapP95ms??null]})),observedSpeedup:a.wallMs/b.wallMs,scope:'text DMTP serving; not all native token IDs/KV/ring, no long-context or Vision stage B claim'};
}
if(argv[0]==='compare'){const a=JSON.parse(read(argv[1])),b=JSON.parse(read(argv[2]));const c=compare(a,b);console.log(JSON.stringify(c,null,2));if(c.errors.length)process.exitCode=1;process.exit();}
if(!argv.includes('--execute'))fail('Use explicit --execute for isolated service, or compare A.json B.json');
const arg=k=>{const i=argv.indexOf('--'+k);return i>=0?argv[i+1]:undefined};
const arm=arg('arm'),dir=arg('dir'),out=arg('out'),phase=arg('phase'),load=Number(arg('load'));
if(!['off','on'].includes(arm)||!['correctness','perf'].includes(phase)||!Number.isInteger(load)||load<0||load>3||!dir||!out)fail('invalid args');
const base='http://127.0.0.1:18182',cfg=JSON.parse(read(path.join(dir,'profile.json'))),model=cfg.model_name,headers={'content-type':'application/json'};if(cfg.api_key)headers.authorization='Bearer '+cfg.api_key;
if(!model)fail('no explicit model name');
fs.mkdirSync(out,{recursive:false,mode:0o700});
const log=path.join(dir,'engine.stderr.log'),maxTokens=phase==='correctness'?65:256;
const gen={temperature:0,seed:43,reasoning_effort:'none',max_tokens:maxTokens,stream:true,stream_options:{include_usage:true}};
const configSHA=sha(JSON.stringify({model,slots:4,ctx:262144,kv:'q4_0',dmtp:5,gen,prompts:prompts.slice(0,load+1)}));
const binarySHA=shaFile(path.join(dir,'strata-nemochonk-metal')),metallibSHA=shaFile(path.join(dir,'nc_kernels.metallib'));
const metric=async()=>{const r=await fetch(base+'/metrics?memory_ledger=1',{headers,signal:AbortSignal.timeout(5000)});if(!r.ok)fail('metrics HTTP '+r.status);const j=await r.json(),m=j.memoryLedger;return {running:j.live?.running,queued:j.live?.queued,slots:j.live?.slots?.map(x=>({slot:x.slot,state:x.state})),pressure:m?.pressureLevel,swapout:m?.swapOutPages,free:m?.strictFreeBytes};};
const cohortEnabled=read(log).toString().includes('Q8_SERVICE_COHORT_ENABLED');if(cohortEnabled!==(arm==='on'))fail('actual cohort launch marker disagrees with arm');
const first=await metric();if(first.running!==0||first.queued!==0||first.pressure!==1||first.slots?.length!==4)fail('unsafe/incorrect 4-slot stage');
const traceStart=fs.statSync(log).size,segment=()=>read(log).subarray(traceStart).toString(),rids=[],requests=[],controllers=[],samples=[first];let monitoring=true,safety=true,monitorError=null;
const watch=(async()=>{while(monitoring){try{const s=await metric();samples.push(s);if(s.pressure!==1||s.swapout!==first.swapout){safety=false;controllers.forEach(c=>c.abort());break;}}catch(e){monitorError=e.message;safety=false;controllers.forEach(c=>c.abort());break;}await sleep(500);}})();
async function req(i){
 const c=new AbortController();controllers.push(c);const t=performance.now(),timeout=setTimeout(()=>c.abort(),120000);let raw='',usage=null,finish=null,http=null,error=null,chunkTimes=[],firstMs=null;
 try{
  const r=await fetch(base+'/v1/chat/completions',{method:'POST',headers,body:JSON.stringify({model,messages:[{role:'user',content:prompts[i]}],...gen}),signal:c.signal});http=r.status;if(!r.ok)fail('HTTP '+r.status);
  const reader=r.body.getReader(),dec=new TextDecoder();let buf='';
  while(true){const x=await reader.read();if(x.done)break;buf+=dec.decode(x.value,{stream:true});let ix;while((ix=buf.indexOf('\n'))>=0){const line=buf.slice(0,ix).trim();buf=buf.slice(ix+1);if(!line.startsWith('data:'))continue;const s=line.slice(5).trim();if(!s||s==='[DONE]')continue;const j=JSON.parse(s);if(j.usage)usage=j.usage;for(const ch of j.choices??[]){const text=ch.delta?.content??'';if(text){if(firstMs===null)firstMs=performance.now()-t;chunkTimes.push(performance.now()-t);raw+=text;}if(ch.finish_reason)finish=ch.finish_reason;}}}
 }catch(e){error=e.name+':'+e.message;}finally{clearTimeout(timeout);}
 const elapsed=performance.now()-t;const gaps=chunkTimes.slice(1).map((x,i)=>x-chunkTimes[i]).sort((a,b)=>a-b);const rawPath=path.join(out,'synthetic-'+i+'.txt');fs.writeFileSync(rawPath,raw,{mode:0o600,flag:'wx'});
 return {index:i,promptSHA:sha(prompts[i]),rawSHA:sha(raw),rawPath:path.basename(rawPath),http,finish,usage,error,wallMs:elapsed,ttftMs:firstMs,chunkGapP95Ms:gaps.length?gaps[Math.ceil(gaps.length*.95)-1]:0,chunkGapMaxMs:gaps.at(-1)??0};
}
const start=performance.now();let runError=null;
try{
 for(let i=0;i<=load;i++){
  requests.push(req(i));
  if(phase==='correctness'){
   // Distinct native RID mapping: only one new request launched until native
   // prefill seq1 observed. Never infer mapping from unordered HTTP response.
   const deadline=performance.now()+15000;let fresh;
   while(performance.now()<deadline&&!fresh&&safety){fresh=segment().split('\n').filter(l=>l.startsWith('RID_GPU ')).map(fields).find(x=>x.phase==='prefill'&&x.seq==='1'&&!rids.includes(x.rid));if(!fresh)await sleep(25);}
   if(!fresh)fail('native RID mapping timeout index '+i);
   rids.push(fresh.rid);
  }
 }
}catch(e){runError=e.message;controllers.forEach(c=>c.abort());}
const results=await Promise.all(requests);const wallMs=performance.now()-start;
for(let i=0;i<100;i++){const m=await metric();if(m.running===0&&m.queued===0)break;await sleep(200);}
monitoring=false;await watch;const after=await metric();samples.push(after);
safety=safety&&after.running===0&&after.queued===0&&after.pressure===1&&after.swapout===first.swapout&&!monitorError;
const trace=segment();fs.writeFileSync(path.join(out,'native.trace'),trace,{flag:'wx',mode:0o600});
const native=parseTrace(trace,rids),totalTokens=results.reduce((s,x)=>s+(x.usage?.completion_tokens??0),0);
const result={arm,phase,load,cohortEnabled,configSHA,binarySHA,metallibSHA,safety,monitorError,runError,requests:results,native,samples,wallMs,aggregateTok_s:totalTokens/(wallMs/1000),traceSHA:sha(trace)};
fs.writeFileSync(path.join(out,'result.json'),JSON.stringify(result,null,2),{flag:'wx',mode:0o600});
console.log(JSON.stringify({arm,phase,load,safety,runError,wallMs,aggregateTok_s:result.aggregateTok_s,nativeRids:rids,mixedVerifyGroups:native.mixedVerifyGroups,headDispatches:native.actualHeadDispatches,originalHeadDispatches:native.originalHeadDispatches,requests:results.map(x=>({index:x.index,http:x.http,finish:x.finish,tokens:x.usage?.completion_tokens,error:x.error}))},null,2));
if(runError||!safety||results.some(x=>x.http!==200||x.error||!x.usage||!['stop','length'].includes(x.finish)))process.exitCode=1;

