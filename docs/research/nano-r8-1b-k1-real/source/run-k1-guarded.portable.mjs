// Root-only, isolated selected-matrix benchmark. No service lifecycle actions.
// Source-only preparation: do not execute without fresh explicit root scheduling.
import fs from 'node:fs';import path from 'node:path';import os from 'node:os';import crypto from 'node:crypto';import {spawn,spawnSync,execFile} from 'node:child_process';
const a=process.argv.slice(2),arg=k=>{let i=a.indexOf('--'+k);return i<0?undefined:a[i+1];},fail=s=>{throw Error(s)};
if(!a.includes('--root-exclusive-approved')||!arg('out')||!arg('approval'))fail('BLOCKED fresh scoped root approval required');
const d=arg('out'),approval=JSON.parse(fs.readFileSync(arg('approval'),'utf8'));
const home=os.homedir(),k1=process.env.K1_REVIEWED_SOURCE_ROOT,combined=process.env.K1_REVIEWED_COMBINED_MSL,k0=process.env.K1_REVIEWED_K0_MSL;
const model=process.env.K1_EXISTING_MODEL,binary=path.join(k1,'build/k1-selected-fixture'),parser=path.join(k1,'parse-k1.mjs');
const pins={source:'aaa4cc9f78580a216a52bae1fe2fcd932d7ec28905aa97ca298830e8315ee989',contract:'3d1c91868ec17983abcef7f6e67ba9fcce13e12a8610316381e24548b1ddbdaa',fragment:'8ce6e9cac804f8faaaf461d1599db2fb6d351d548c2cde5daf444787bab4b521',base:'14b91e0e2c9367b289ad47e430e42436ebc1a26e76b9a2185c8a29af4aa62f0d',combined:'b91bca27c269f6637a3d049476f190354c7aaf3d6026aeeb6a0d1882c5932383',binary:'382f0ed5e75af8396209073ec9337eca6b0bbaa8676d154cac582d951f548534',parser:'0064c037898b7e5aea2192757ded79b00093b3bca9bc2c1b6b2c22560a366ed8',parserControls:'9b745bc0cdbd6afd40a55c51fe5e56a1f4fba5ecfd9f071e72c253c766b14a34',modelPrior:'2d9689e414ba2432a4ad4d19a48f0599faa0e9b75b02c0ffb6ec72afac5c1c3c'};
const sha=f=>crypto.createHash('sha256').update(fs.readFileSync(f)).digest('hex');
if(approval.verdict!=='PASS_K1_SELECTED_FIXTURE_SOURCE_AND_RESOURCE_SCOPE'||approval.rootApproved!==true||approval.reviewerReviewed!==true||approval.freshUserScopeVerified!==true||approval.noServiceChanges!==true||approval.modelPriorIndependentSHAConfirmed!==true||approval.binarySHA!==pins.binary||approval.combinedSHA!==pins.combined||!Number.isFinite(Date.parse(approval.expiresUTC))||Date.now()>=Date.parse(approval.expiresUTC))fail('BLOCKED exact scope or expiry');
for(const [p,s] of [[path.join(k1,'k1-selected-fixture.mm'),pins.source],[path.join(k1,'k1_contract.hpp'),pins.contract],[path.join(k1,'k1_q8_row_blocking.metal.inc'),pins.fragment],[k0,pins.base],[combined,pins.combined],[binary,pins.binary],[parser,pins.parser],[path.join(k1,'parser-test.log'),pins.parserControls]])if(sha(p)!==s)fail('artifact hash mismatch');
const modelStat=fs.statSync(model);if(!modelStat.isFile()||modelStat.size!==40598237632)fail('existing model file size/type mismatch (no payload hash/read)');
const base=fs.readFileSync(k0),fragment=fs.readFileSync(path.join(k1,'k1_q8_row_blocking.metal.inc')),all=fs.readFileSync(combined);
if(!all.subarray(0,base.length).equals(base)||!all.subarray(base.length).equals(fragment))fail('combined source not exact append');
function run(cmd,args){const r=spawnSync(cmd,args,{encoding:'utf8',timeout:3000,maxBuffer:1024*1024});if(r.error||r.status!==0||r.signal||r.stderr.trim())fail('required sensor unavailable '+cmd);return r.stdout;}
function interpret(p,v,m){
 p=p.trim();
 const pg=/page size of (\d+) bytes/.exec(v),free=/^Pages free:\s*(\d+)\.\s*$/m.exec(v),sw=/^Swapouts:\s*(\d+)\.\s*$/m.exec(v);
 if(!/^[124]$/.test(p)||!pg||pg[1]!=='16384'||!free||!sw)fail('OS sample malformed');
 const weights=m?.memoryLedger?.nativeWeightReceipt?.mappedWeights;
 if(m?.engine?.slots!==4||m.engine.kv!=='q4_0'||m.engine.images!==1||weights?.main?.mode!=='shared-ro'||weights?.dmtp5?.mode!=='shared-ro'||!Number.isSafeInteger(m?.live?.running)||!Number.isSafeInteger(m?.live?.queued)||m.live.running<0||m.live.queued<0||m?.memoryLedger?.pressureLevel!==1)fail('live service/ledger identity unavailable');
 return {utc:new Date().toISOString(),pressure:Number(p),freeBytes:Number(free[1])*16384,swapout:Number(sw[1]),running:m.live.running,queued:m.live.queued,slots:4,kv:'q4_0',images:1,sharedRO:true};
}
const pollArgs=['-fsS','--max-time','3','http://127.0.0.1:8080/metrics?memory_ledger=1'];
function sample(){return interpret(run('/usr/sbin/sysctl',['-n','kern.memorystatus_vm_pressure_level']),run('/usr/bin/vm_stat',[]),JSON.parse(run('/usr/bin/curl',pollArgs)));}
const runAsync=(cmd,args)=>new Promise((resolve,reject)=>execFile(cmd,args,{encoding:'utf8',timeout:3000,maxBuffer:1024*1024},(err,so,se)=>err||se.trim()?reject(Error('sensor unavailable')):resolve(so)));
async function sampleAsync(){const [p,v,m]=await Promise.all([runAsync('/usr/sbin/sysctl',['-n','kern.memorystatus_vm_pressure_level']),runAsync('/usr/bin/vm_stat',[]),runAsync('/usr/bin/curl',pollArgs)]);return interpret(p,v,JSON.parse(m));}
const admission=sample()
,safe=s=>s.pressure===1&&s.freeBytes>=16*1024**3&&s.swapout===admission.swapout&&s.running===0&&s.queued===0;
if(!safe(admission)||admission.freeBytes<18*1024**3)fail('BLOCKED idle admission (18GiB strict free; runtime floor16GiB)');
fs.mkdirSync(d,{mode:0o700,recursive:false});const f=n=>path.join(d,n),append=(n,x)=>fs.appendFileSync(f(n),JSON.stringify(x)+'\n',{mode:0o600});
append('samples.jsonl',admission);
const receipt={pins,expiry:approval.expiresUTC,approvalSHA:sha(arg('approval')),modelSize:modelStat.size,selectedLogicalBytes:969590784,largestWeightBufferBytes:855638016,largestInputBytes:98304,largestOutputBytes:8388672,scope:'selected real Q8 matrices one family at a time, synthetic input, no whole model read',maxRunSeconds:60,minAdmissionFreeBytes:18*1024**3,minRuntimeFreeBytes:16*1024**3,startedUTC:new Date().toISOString()};
fs.writeFileSync(f('input-receipt.json'),JSON.stringify(receipt,null,2)+'\n',{flag:'wx',mode:0o600});
const stdout=fs.openSync(f('stdout.log'),'wx',0o600),stderr=fs.openSync(f('stderr.log'),'wx',0o600);
let reason=null,done=false,closeResult=null,drainTimeout=false;
const child=spawn(binary,['--root-exclusive-reviewed',model,combined,pins.combined],{env:{PATH:'/usr/bin:/bin:/usr/sbin:/sbin',HOME:home,TMPDIR:process.env.TMPDIR??'/tmp'},stdio:['ignore',stdout,stderr]});
fs.closeSync(stdout);fs.closeSync(stderr);
const stop=r=>{if(reason)return;reason=r;append('events.jsonl',{utc:new Date().toISOString(),reason,action:'SIGTERM_OWN_SELECTED_FIXTURE_ONLY_NO_SIGKILL_NO_SERVICE'});if(!done)child.kill('SIGTERM');};
child.once('error',e=>{reason??='spawn-error:'+e.code;});
const pending=new Promise(resolve=>child.once('close',(code,signal)=>{done=true;closeResult={code,signal};resolve(closeResult);}));
let deadline=setTimeout(()=>stop('deadline_60s'),60000);
let sampling=false;
let monitor=setInterval(async()=>{if(done||reason)return;if(sampling){stop('one_second_sensor_window_not_completed');return;}sampling=true;try{const s=await sampleAsync();if(!done&&!reason){append('samples.jsonl',s);if(!safe(s))stop('resource_or_live_work_gate');}}catch{if(!done)stop('sensor_or_identity_unavailable');}finally{sampling=false;}},1000);
process.on('SIGTERM',()=>stop('root_operator_term'));process.on('SIGINT',()=>stop('root_operator_interruption'));
// No forced termination. If own child does not drain after TERM, preserve
// site, do not launch parser or another operation; root must inspect.
const drain=new Promise(resolve=>{const watch=setInterval(()=>{if(reason&&!done){clearInterval(watch);setTimeout(()=>{if(!done){drainTimeout=true;resolve(null);}},15000).unref();}else if(done){clearInterval(watch);}},100);});
await Promise.race([pending,drain]);clearInterval(monitor);clearTimeout(deadline);
if(drainTimeout&&!done){append('events.jsonl',{utc:new Date().toISOString(),reason:'own_child_not_drained',action:'NO_MORE_OPERATIONS_CONTACT_ROOT'});fs.writeFileSync(f('result.json'),JSON.stringify({code:null,signal:null,stopped:reason,drainTimeout:true,pins,scope:receipt.scope},null,2)+'\n',{flag:'wx',mode:0o600});child.unref();process.exit(98);}
try{const s=sample();append('samples.jsonl',s);if(!safe(s))reason??='post_run_resource_gate';}catch{reason??='post_run_sensor_unavailable';}
const result={...closeResult,stopped:reason,pins,stdoutSHA:sha(f('stdout.log')),stderrSHA:sha(f('stderr.log')),scope:receipt.scope,endedUTC:new Date().toISOString()};
fs.writeFileSync(f('result.json'),JSON.stringify(result,null,2)+'\n',{flag:'wx',mode:0o600});
fs.writeFileSync(f('native.rc'),String(closeResult?.code??98)+'\n',{flag:'wx',mode:0o600});
if(reason||closeResult?.code!==0||closeResult.signal!==null)process.exitCode=1;
