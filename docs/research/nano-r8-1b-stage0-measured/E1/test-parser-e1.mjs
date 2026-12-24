import fs from 'node:fs';import path from 'node:path';import crypto from 'node:crypto';import {spawnSync} from 'node:child_process';import {fileURLToPath} from 'node:url';
const dir=path.join(path.dirname(fileURLToPath(import.meta.url)),'parser-fixtures');fs.mkdirSync(dir,{recursive:true});
const parser=path.join(path.dirname(fileURLToPath(import.meta.url)),'parse-e1.mjs');
const h=x=>crypto.createHash('sha256').update(x).digest('hex');
const cs={gdp_layer0_split:[18528,60475392],lm_head:[262144,855638016],shared_w1_layer3_branch_only:[4096,13369344],dense_w1_layer0:[12288,40108032]};
const ws={'blk.0.attn_q.weight':[10027008,0],'blk.0.attn_k.weight':[30081024,128],'blk.0.attn_v.weight':[15040512,64],'blk.0.attn_gate.weight':[5013504,0],'blk.0.ssm_alpha.weight':[78336,0],'blk.0.ssm_beta.weight':[235008,1],'output.weight':[855638016,0],'blk.3.ffn_up_shexp.weight':[13369344,0],'blk.0.ffn_up.weight':[40108032,0]};
function make(runtime){
 const a=['E1_META runtime='+Number(runtime)+' library_sha256='+(runtime?'d37995da31c82cb9596a7ea696655031288e3299018f1f911939cb1ae6eb5372':'3a4485636e7ccb75fa73bc87d41f6deb9c02f4157fd644c1d60ac93bab1393ba')+' symbols='+ (runtime?184:179)+' actual_weight=1 synthetic_input=1 full_precision_accum=1 scope=selected_matrix_only warmup=3 iters=20'];
 for(const [name,[bytes,permD]] of Object.entries(ws))a.push('E1_WEIGHT name='+name+' bytes='+bytes+' permD='+permD+' sha256='+h(name));
 let time=100;
 for(const [name,[rows,bytes]] of Object.entries(cs)){
  a.push('E1_SCOPE case='+name+' weight_bytes='+bytes+' actual_weight_buffer='+bytes+' x_bytes=98304 y_bytes='+(8*rows+16)*4+' device_before=0 device_after_buffers='+bytes+' input_sha256='+h('synthetic'));
  for(let on=0;on<(runtime?2:1);on++)for(let M=1;M<=8;M++){
   for(let rep=0;rep<20;rep++){const duration=on?0.003:0.004,start=time,end=time+duration;time=end+.001;
   a.push('E1_SAMPLE case='+name+' M='+M+' on='+on+' rep='+rep+' status=4 gpu_start='+start+' gpu_end='+end+' gpu_ms='+duration*1000+' host_ms=5 logical_bytes='+bytes);
   if([0,19].includes(rep)){a.push('E1_CPU_ORACLE case='+name+' M='+M+' on='+on+' rep='+rep+' sample_count='+32*M+' max_abs=0.000001 relative_l2=0.0000001 max_ref_abs=5 max_output_abs=5 oracle_scope=sampled_rows_only');for(let row=0;row<M;row++)a.push('E1_ROW case='+name+' M='+M+' on='+on+' rep='+rep+' row='+row+' logits_sha256='+h(name+row));}
   }
  }
 }
 a.push('E1_COMPLETE selected_matrices_only=1 routed_experts=NOT_RUN full_model=NOT_RUN');return a.join('\n')+'\n';
}
const a=make(false),b=make(true),rc=path.join(dir,'exit.rc');fs.writeFileSync(rc,'0\n');
const cases=[
 ['valid',a,b,0],
 ['bad_fence',a,b.replace('status=4','status=5'),1],
 ['missing_sample',a,b.replace(/^E1_SAMPLE.*$/m,''),1],
 ['duplicate_sample',a,b.replace(/^E1_SAMPLE.*$/m,x=>x+'\n'+x),1],
 ['bad_weight',a,b.replace(h('output.weight'),'a'.repeat(64)),1],
 ['bad_library',a,b.replace('symbols=184','symbols=183'),1],
 ['bad_repeat',a,b.replace(/^E1_ROW.*$/m,x=>x.replace(/logits_sha256=[a-f0-9]{64}/,'logits_sha256='+'a'.repeat(64))),1],
 ['compiler_mismatch',a,b.replaceAll(h('gdp_layer0_split0'),'b'.repeat(64)),1],
 ['bad_oracle',a,b.replace('sample_count=32','sample_count=31'),1],
 ['missing_terminal',a,b.replace(/^E1_COMPLETE.*$/m,''),1],
 ['bad_gpu_time',a,b.replace('gpu_ms=4 host_ms=5','gpu_ms=5 host_ms=5'),1],
];
for(const [name,x,y,expect] of cases){const af=path.join(dir,name+'.official'),bf=path.join(dir,name+'.runtime');fs.writeFileSync(af,x);fs.writeFileSync(bf,y);const r=spawnSync(process.execPath,[parser,'--official',af,'--runtime',bf,'--official-rc',rc,'--runtime-rc',rc,'--synthetic'],{encoding:'utf8',maxBuffer:4*1024**2});if(r.status!==expect)throw Error(name+' status='+r.status+' '+r.stderr);console.log('OFFLINE_SYNTHETIC '+name+' EXPECTED_RC='+expect+' ACTUAL_RC='+r.status);}
