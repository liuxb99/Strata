// Root-only, exact synthetic K2 fixture. No model read, no service lifecycle.
import fs from 'node:fs';import path from 'node:path';import os from 'node:os';import crypto from 'node:crypto';
import {spawn,spawnSync,execFile} from 'node:child_process';import {validateK2} from './validate-k2-fixture.mjs';
const a=process.argv.slice(2),fail=s=>{throw Error(s)};
if(a.length!==5||a[0]!=='--root-exclusive-approved'||a[1]!=='--out'||a[3]!=='--approval'||!a[2]||!a[4])fail('BLOCKED fresh scoped root approval required');
const d=a[2],approvalFile=a[4],home=os.homedir(),wt=process.env.K2_REVIEWED_SOURCE_ROOT,build=process.env.K2_REVIEWED_BUILD_ROOT;
const metal=path.join(wt,'engine/src/nemochonk/pack/metal'),docs=path.join(wt,'docs/research/nano-r81-k2-split'),binary=path.join(build,'k2-fixture'),shader=path.join(metal,'nc_kernels.metal');
const pins={commit:'49ceb4779bb962d1ee230eca0b60e2ae7b195ad0',binary:'d9cb16b50804ee51bc759cb9e996b2b624f3aab710d1e63e47860f809f099ede',shader:'b5a33aca59cac045fc7251b9641f7fdb78e70499728dcf15f00ef571c8662baf',host:'9820a5b231da33918e291ac079918a4dcc27c9acbe40d9547355cea8429192f9',contract:'c44e4572e9d1bae2d4f09ab155fe655a7182ff70dffc478d331adf282b113a45',fixture:'796f0f5320bd1b108267b5afbbe7d6a59ccfdf3ad9c98a5355786ffe527ef582',outputContract:'483bbd9f079c1c3b6b2c0d817dd0d049d9d0c332560b614ecf7d4118668219c0',outputTest:'e8b478287cb704b897a98370c299ade9e8469f9cb11e48a02d46a824305b2283',outputTestLog:'0f5bd63f61a830ada008d10415471b675bba99c45e64f70b124560bd26fdfd30',pattern:'68081d6b3aaee59b04352b008a3477f4996c6ccf730a145c6bd629389f92b494'};
const sha=f=>crypto.createHash('sha256').update(fs.readFileSync(f)).digest('hex');
const approval=JSON.parse(fs.readFileSync(approvalFile,'utf8')),expiry=Date.parse(approval.expiresUTC);
if(approval.verdict!=='PASS_K2_SYNTHETIC_FIXTURE_SOURCE_AND_RESOURCE_SCOPE'||approval.rootApproved!==true||approval.reviewerReviewed!==true||approval.freshUserScopeVerified!==true||approval.noServiceChanges!==true||approval.noModelRead!==true||approval.binarySHA!==pins.binary||approval.shaderSHA!==pins.shader||approval.fixtureSHA!==pins.fixture||approval.outputContractSHA!==pins.outputContract||!Number.isFinite(expiry)||Date.now()>=expiry||expiry-Date.now()>300000)fail('BLOCKED approval scope/expiry');
for(const [p,s] of [[binary,pins.binary],[shader,pins.shader],[path.join(metal,'nc_engine.mm'),pins.host],[path.join(metal,'nc_k2_split_contract.hpp'),pins.contract],[path.join(docs,'k2-fixture.mm'),pins.fixture],[path.join(docs,'k2-output-contract.hpp'),pins.outputContract],[path.join(docs,'test-output-contract.cpp'),pins.outputTest],[path.join(docs,'output-contract-p0.txt'),pins.outputTestLog],[path.join(docs,'e3-patterns.hpp'),pins.pattern]]){if(!fs.lstatSync(p).isFile()||sha(p)!==s)fail('artifact hash mismatch');}
function run(cmd,args){const r=spawnSync(cmd,args,{encoding:'utf8',timeout:3000,maxBuffer:1024*1024});if(r.error||r.status!==0||r.signal||r.stderr.trim())fail('required sensor unavailable '+cmd);return r.stdout;}
if(run('/usr/bin/git',['-C',wt,'rev-parse','HEAD']).trim()!==pins.commit)fail('candidate commit mismatch');
const compilers=run('/bin/ps',['-axo','comm=']).split(/\r?\n/).map(s=>path.basename(s.trim())).filter(s=>/^(clang(?:\+\+)?(?:-[0-9]+)?|cc1(?:plus)?|gcc(?:-[0-9]+)?|g\+\+|ld|ninja|cmake|make|swiftc|swift-frontend|rustc|cargo|metal|metallib)$/i.test(s));
if(compilers.length)fail('BLOCKED competing compiler/build '+compilers.join(','));
function interpret(p,v,m){
 p=p.trim();const pg=/page size of (\d+) bytes/.exec(v),free=/^Pages free:\s*(\d+)\.\s*$/m.exec(v),sw=/^Swapouts:\s*(\d+)\.\s*$/m.exec(v);
 if(!/^[124]$/.test(p)||!pg||pg[1]!=='16384'||!free||!sw||!Number.isSafeInteger(Number(free[1]))||!Number.isSafeInteger(Number(sw[1])))fail('OS sample malformed');
 const weights=m?.memoryLedger?.nativeWeightReceipt?.mappedWeights;
 if(m?.engine?.slots!==4||m.engine.kv!=='q4_0'||m.engine.images!==1||weights?.main?.mode!=='shared-ro'||weights?.dmtp5?.mode!=='shared-ro'||!Number.isSafeInteger(m?.live?.running)||!Number.isSafeInteger(m?.live?.queued)||m.live.running<0||m.live.queued<0||m?.memoryLedger?.pressureLevel!==1)fail('live service/ledger identity unavailable');
 return {utc:new Date().toISOString(),pressure:Number(p),freeBytes:Number(free[1])*16384,swapout:Number(sw[1]),running:m.live.running,queued:m.live.queued,slots:4,kv:'q4_0',images:1,sharedRO:true};
}
const pollArgs=['-fsS','--max-time','3','http://127.0.0.1:8080/metrics?memory_ledger=1'];
function sample(){return interpret(run('/usr/sbin/sysctl',['-n','kern.memorystatus_vm_pressure_level']),run('/usr/bin/vm_stat',[]),JSON.parse(run('/usr/bin/curl',pollArgs)));}
const runAsync=(cmd,args)=>new Promise((resolve,reject)=>execFile(cmd,args,{encoding:'utf8',timeout:900,maxBuffer:1024*1024},(err,so,se)=>err||se.trim()?reject(Error('sensor unavailable')):resolve(so)));
async function sampleAsync(){const [p,v,m]=await Promise.all([runAsync('/usr/sbin/sysctl',['-n','kern.memorystatus_vm_pressure_level']),runAsync('/usr/bin/vm_stat',[]),runAsync('/usr/bin/curl',pollArgs)]);return interpret(p,v,JSON.parse(m));}
const admission=sample(),safe=s=>s.pressure===1&&s.freeBytes>=16*1024**3&&s.swapout===admission.swapout&&s.running===0&&s.queued===0;
if(!safe(admission)||admission.freeBytes<18*1024**3||Date.now()>=expiry)fail('BLOCKED idle admission (18GiB strict free; runtime floor16GiB)');
fs.mkdirSync(d,{mode:0o700,recursive:false});const f=n=>path.join(d,n),append=(n,x)=>fs.appendFileSync(f(n),JSON.stringify(x)+'\n',{mode:0o600});
append('samples.jsonl',admission);
const receipt={pins,expiry:approval.expiresUTC,approvalSHA:sha(approvalFile),scope:'44 synthetic full-shape K2 A/B cases, no original model read, no GPU benchmark/serve changes',maxRunSeconds:60,minAdmissionFreeBytes:18*1024**3,minRuntimeFreeBytes:16*1024**3,startedUTC:new Date().toISOString()};
fs.writeFileSync(f('input-receipt.json'),JSON.stringify(receipt,null,2)+'\n',{flag:'wx',mode:0o600});
const stdout=fs.openSync(f('stdout.log'),'wx',0o600),stderr=fs.openSync(f('stderr.log'),'wx',0o600);
let reason=null,done=false,closeResult=null;
const child=spawn(binary,['--run-k2-fixture',shader,pins.shader],{env:{PATH:'/usr/bin:/bin:/usr/sbin:/sbin',HOME:home,TMPDIR:process.env.TMPDIR??'/tmp'},stdio:['ignore',stdout,stderr]});
fs.closeSync(stdout);fs.closeSync(stderr);
const end=new Promise(resolve=>child.once('close',(code,signal)=>{done=true;closeResult={code,signal};resolve(closeResult);}));
let drainTimeout=false,drainResolve;const drain=new Promise(resolve=>{drainResolve=resolve;});
const stop=r=>{if(reason)return;reason=r;append('events.jsonl',{utc:new Date().toISOString(),reason,action:'SIGTERM_OWN_K2_FIXTURE_ONLY_NO_SIGKILL_NO_SERVICE'});if(!done){child.kill('SIGTERM');setTimeout(()=>{if(!done){drainTimeout=true;drainResolve(null);}},15000).unref();}};
child.once('error',e=>stop('spawn-error:'+e.code));
const deadline=setTimeout(()=>stop('deadline_or_approval_expiry'),Math.min(60000,Math.max(0,expiry-Date.now())));
let sampling=false;
const monitor=setInterval(async()=>{if(done||reason)return;if(sampling){stop('one_second_sensor_window_not_completed');return;}sampling=true;try{const s=await sampleAsync();if(!done&&!reason){append('samples.jsonl',s);if(!safe(s))stop('resource_or_live_work_gate');}}catch{if(!done)stop('sensor_or_identity_unavailable');}finally{sampling=false;}},1000);
process.on('SIGTERM',()=>stop('root_operator_term'));process.on('SIGINT',()=>stop('root_operator_interruption'));
await Promise.race([end,drain]);clearInterval(monitor);clearTimeout(deadline);
if(drainTimeout&&!done){append('events.jsonl',{utc:new Date().toISOString(),reason:'own_child_not_drained',action:'NO_MORE_OPERATIONS_CONTACT_ROOT'});fs.writeFileSync(f('result.json'),JSON.stringify({code:null,signal:null,stopped:reason,drainTimeout:true,pins,scope:receipt.scope},null,2)+'\n',{flag:'wx',mode:0o600});child.unref();process.exit(98);}
try{const s=sample();append('samples.jsonl',s);if(!safe(s))reason??='post_run_resource_gate';}catch{reason??='post_run_sensor_unavailable';}
let completeness=null;
if(!reason&&closeResult?.code===0&&closeResult.signal===null){try{completeness=validateK2(fs.readFileSync(f('stdout.log'),'utf8'));if(fs.statSync(f('stderr.log')).size!==0)throw Error('unexpected stderr');}catch(e){reason='independent_receipt_reject:'+e.message;}}
const result={...closeResult,stopped:reason,pins,stdoutSHA:sha(f('stdout.log')),stderrSHA:sha(f('stderr.log')),completeness,scope:receipt.scope,endedUTC:new Date().toISOString()};
fs.writeFileSync(f('result.json'),JSON.stringify(result,null,2)+'\n',{flag:'wx',mode:0o600});fs.writeFileSync(f('native.rc'),String(closeResult?.code??98)+'\n',{flag:'wx',mode:0o600});
if(reason||closeResult?.code!==0||closeResult.signal!==null||!completeness)process.exitCode=1;
