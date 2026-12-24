// Read-only E1 offline parser. Does not initiate model/GPU/service activity.
import fs from 'node:fs';
import crypto from 'node:crypto';
const argv=process.argv.slice(2),arg=k=>{let i=argv.indexOf('--'+k);return i>=0?argv[i+1]:undefined;},fail=s=>{throw Error(s)};
const cases={gdp_layer0_split:[18528,60475392],lm_head:[262144,855638016],shared_w1_layer3_branch_only:[4096,13369344],dense_w1_layer0:[12288,40108032]};
const weights={'blk.0.attn_q.weight':[10027008,0],'blk.0.attn_k.weight':[30081024,128],'blk.0.attn_v.weight':[15040512,64],'blk.0.attn_gate.weight':[5013504,0],'blk.0.ssm_alpha.weight':[78336,0],'blk.0.ssm_beta.weight':[235008,1],'output.weight':[855638016,0],'blk.3.ffn_up_shexp.weight':[13369344,0],'blk.0.ffn_up.weight':[40108032,0]};
const libsha={official:'3a4485636e7ccb75fa73bc87d41f6deb9c02f4157fd644c1d60ac93bab1393ba',runtime:'d37995da31c82cb9596a7ea696655031288e3299018f1f911939cb1ae6eb5372'};
const sha=b=>crypto.createHash('sha256').update(b).digest('hex'),hex=x=>/^[a-f0-9]{64}$/.test(x??'');
const num=(x,k)=>{if(x[k]===undefined||x[k]===''||!Number.isFinite(Number(x[k])))fail('invalid numeric '+k);return Number(x[k]);},int=(x,k)=>{let v=num(x,k);if(!Number.isSafeInteger(v))fail('noninteger '+k);return v;};
const q=(x,p)=>{x=[...x].sort((a,b)=>a-b);let i=(x.length-1)*p,j=Math.floor(i);return x[j]+(x[Math.ceil(i)]-x[j])*(i-j);},dist=a=>({n:a.length,min:Math.min(...a),p50:q(a,.5),p95:q(a,.95),max:Math.max(...a)});
const synthetic=argv.includes('--synthetic');
function parse(kind){
 let input=arg(kind),rc=arg(kind+'-rc');
 if(!input||!rc||fs.readFileSync(rc,'utf8').trim()!=='0')fail('missing/nonzero native exit '+kind);
 const data=fs.readFileSync(input),lines=data.toString().trim().split('\n');
 const map={};const prefixes=new Set(['E1_META','E1_SCOPE','E1_WEIGHT','E1_SAMPLE','E1_ROW','E1_CPU_ORACLE','E1_COMPLETE']);
 for(const line of lines){let [p,...items]=line.trim().split(/\s+/);if(!prefixes.has(p))fail('unrecognized stdout '+p);let x={};for(const part of items){let j=part.indexOf('=');if(j<1||j===part.length-1||part.slice(0,j) in x)fail('malformed or duplicate field '+part);x[part.slice(0,j)]=part.slice(j+1);} (map[p]??=[]).push(x);}
 for(const p of prefixes)if(!map[p])fail('missing '+p);
 const m=map.E1_META[0],runtime=kind==='runtime';
 if(map.E1_META.length!==1||int(m,'runtime')!==(runtime?1:0)||m.library_sha256!==libsha[kind]||int(m,'symbols')<1||runtime&&int(m,'symbols')!==184||int(m,'actual_weight')!==1||int(m,'synthetic_input')!==1||int(m,'full_precision_accum')!==1||int(m,'warmup')!==3||int(m,'iters')!==20||m.scope!=='selected_matrix_only')fail('bad E1 metadata');
 const done=map.E1_COMPLETE[0];if(map.E1_COMPLETE.length!==1||lines.at(-1).split(' ')[0]!=='E1_COMPLETE'||int(done,'selected_matrices_only')!==1||done.routed_experts!=='NOT_RUN'||done.full_model!=='NOT_RUN')fail('bad completion marker');
 const w={};for(const x of map.E1_WEIGHT){const expect=weights[x.name];if(!expect||x.name in w||int(x,'bytes')!==expect[0]||int(x,'permD')!==expect[1]||!hex(x.sha256))fail('weight identity '+x.name);w[x.name]=x;}
 if(Object.keys(w).length!==9)fail('weight count');
 const scopes={};for(const x of map.E1_SCOPE){const spec=cases[x.case];if(!spec||x.case in scopes||int(x,'weight_bytes')!==spec[1]||int(x,'actual_weight_buffer')<spec[1]||int(x,'actual_weight_buffer')>855638016||int(x,'x_bytes')<8*3072*4||int(x,'y_bytes')<(8*spec[0]+16)*4||!hex(x.input_sha256)||int(x,'device_before')<0||int(x,'device_after_buffers')<int(x,'device_before'))fail('scope size/identity '+x.case);scopes[x.case]=x;}
 if(Object.keys(scopes).length!==4)fail('scope count');
 const armCount=runtime?2:1, cells=new Map();
 for(const c of Object.keys(cases))for(let on=0;on<armCount;on++)for(let M=1;M<=8;M++)cells.set([c,on,M].join('/'),{samples:new Map(),rows:new Map(),oracles:new Map()});
 const cellOf=x=>{let key=[x.case,int(x,'on'),int(x,'M')].join('/');let cell=cells.get(key);if(!cell)fail('bad cell '+key);return cell;};
 let lastGpuEnd=0;
 for(const x of map.E1_SAMPLE){const c=cellOf(x),M=int(x,'M'),rep=int(x,'rep');const start=num(x,'gpu_start'),end=num(x,'gpu_end'),gpu=num(x,'gpu_ms'),host=num(x,'host_ms');if(rep<0||rep>=20||c.samples.has(rep)||int(x,'status')!==4||start<=0||!(end>start)||start<lastGpuEnd||gpu<=0||host<=0||Math.abs(gpu-(end-start)*1000)>1e-6||int(x,'logical_bytes')!==cases[x.case][1]||M<1||M>8)fail('invalid GPU timing/receipt');lastGpuEnd=end;c.samples.set(rep,{gpu,host});}
 for(const x of map.E1_ROW){let c=cellOf(x),rep=int(x,'rep'),row=int(x,'row'),M=int(x,'M'),key=rep+'/'+row;if(![0,19].includes(rep)||row<0||row>=M||c.rows.has(key)||!hex(x.logits_sha256))fail('fingerprint identity/coverage');c.rows.set(key,x.logits_sha256);}
 for(const x of map.E1_CPU_ORACLE){let c=cellOf(x),rep=int(x,'rep'),M=int(x,'M');if(![0,19].includes(rep)||c.oracles.has(rep)||int(x,'sample_count')!==32*M||x.oracle_scope!=='sampled_rows_only'||['max_abs','relative_l2','max_ref_abs','max_output_abs'].some(k=>num(x,k)<0))fail('invalid oracle sample');
 if(['dense_w1_layer0','shared_w1_layer3_branch_only'].includes(x.case)&&num(x,'max_ref_abs')>256)fail('saturating activation oracle bound');c.oracles.set(rep,Object.fromEntries(['max_abs','relative_l2','max_ref_abs','max_output_abs'].map(k=>[k,num(x,k)])));}
 if(map.E1_SAMPLE.length!==4*8*20*armCount||map.E1_ROW.length!==4*72*armCount||map.E1_CPU_ORACLE.length!==4*8*2*armCount)fail('global count');
 const result={};
 for(const [k,c] of cells){
  let [name,on,M]=k.split('/');M=Number(M);if(c.samples.size!==20||c.rows.size!==2*M||c.oracles.size!==2)fail('incomplete cell '+k);
  const rows=[];for(let r=0;r<M;r++){const a=c.rows.get('0/'+r),b=c.rows.get('19/'+r);if(!a||a!==b)fail('same-arm repeat differs '+k+'/'+r);rows.push(a);}
  const first=c.oracles.get(0),last=c.oracles.get(19);if(JSON.stringify(first)!==JSON.stringify(last))fail('same-arm oracle repeat differs '+k);
  const time=dist([...c.samples.values()].map(x=>x.gpu)),host=dist([...c.samples.values()].map(x=>x.host));
  result[k]={case:name,M,on:Number(on),gpuMs:time,hostMs:host,rowSHA:rows,cpuSampleOracle:first,logicalPackedBytes:cases[name][1],modeledLogicalReadGBps:cases[name][1]/(time.p50/1000)/1e9};
 }
 return {meta:m,logSHA256:sha(data),weights:w,scopes,result,counts:{samples:map.E1_SAMPLE.length,rows:map.E1_ROW.length,oracles:map.E1_CPU_ORACLE.length}};
}
const off=parse('official'),rt=parse('runtime');for(const n of Object.keys(weights))if(off.weights[n].sha256!==rt.weights[n].sha256)fail('selected packed weight hash changed '+n);
for(const n of Object.keys(cases))if(off.scopes[n].input_sha256!==rt.scopes[n].input_sha256)fail('input changed '+n);
const compare=[],invariance={};for(const n of Object.keys(cases)){
 for(const [kind,parsed,on] of [['official-off',off,0],['runtime-off',rt,0],['runtime-on',rt,1]]){
  let by=[];for(let r=0;r<8;r++){const f=[];for(let M=r+1;M<=8;M++)f.push(parsed.result[[n,on,M].join('/')].rowSHA[r]);by.push({row:r,widths:f.length,same:new Set(f).size===1});}invariance[n+'/'+kind]=by;
 }
 for(let M=1;M<=8;M++){
  const a=off.result[[n,0,M].join('/')],b=rt.result[[n,0,M].join('/')],c=rt.result[[n,1,M].join('/')];
  const exactAB=a.rowSHA.every((x,i)=>x===b.rowSHA[i]),exactBC=b.rowSHA.every((x,i)=>x===c.rowSHA[i]);
  compare.push({case:n,M,compilerOffBitwise:exactAB,nt8VsRuntimeOffBitwise:exactBC,officialMs:a.gpuMs,runtimeOffMs:b.gpuMs,runtimeOnMs:c.gpuMs,runtimeOffVsOfficial:b.gpuMs.p50/a.gpuMs.p50,nt8VsRuntimeOff:c.gpuMs.p50/b.gpuMs.p50,oracle:[a.cpuSampleOracle,b.cpuSampleOracle,c.cpuSampleOracle]});
 }
}
const compilerExact=compare.every(x=>x.compilerOffBitwise);
const output={scope:synthetic?'SYNTHETIC_PARSER_TEST_ONLY':'REAL_PACKED_WEIGHTS_WITH_SYNTHETIC_INPUT_SELECTED_MATRICES_ONLY',timingReceiptVerdict:'PASS_COMPLETE_3_ARMS',compilerOffBitwise:compilerExact,compilerVerdict:compilerExact?'PASS_SCOPED_SAMPLED_ROW_BITS':'FAIL_COMPILER_SAMPLED_ROW_BITS',nt8CrossWidthSampled:invariance,comparisons:compare,official:off,runtime:rt,numericalScope:'Only actual sampled matrix rows vs FP64 oracle. No universal numerical tolerance or full-engine parity claim; cross-width differences reported separately.',bandwidthScope:'Modeled logical packed bytes divided by elapsed GPU span, not actual DRAM counters or full-forward bandwidth.',systemSafety:'NOT_VERIFIED_BY_THIS_OFFLINE_PARSER; require independent root direct OS receipts and exclusive admission.'};
console.log(JSON.stringify(output,null,2));if(!compilerExact)process.exitCode=1;
