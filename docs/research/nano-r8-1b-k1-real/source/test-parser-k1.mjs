import fs from 'node:fs';import path from 'node:path';import crypto from 'node:crypto';import {spawnSync} from 'node:child_process';
import {fileURLToPath} from 'node:url';const here=path.dirname(fileURLToPath(import.meta.url)),d=path.join(here,'parser-fixtures');fs.mkdirSync(d,{recursive:true});
const h=x=>crypto.createHash('sha256').update(x).digest('hex'),pin=h('synthetic-reviewed-source');
const W={'blk.0.attn_q.weight':[10027008,0],'blk.0.attn_k.weight':[30081024,128],'blk.0.attn_v.weight':[15040512,64],'blk.0.attn_gate.weight':[5013504,0],'blk.0.ssm_alpha.weight':[78336,0],'blk.0.ssm_beta.weight':[235008,1],'output.weight':[855638016,0],'blk.3.ffn_up_shexp.weight':[13369344,0],'blk.0.ffn_up.weight':[40108032,0]};
const C={gdp_layer0_split:[18528,60475392],lm_head:[262144,855638016],shared_w1_layer3_standalone_q8:[4096,13369344],dense_w1_layer0:[12288,40108032]};
const a=['K1_META source_sha256='+pin+' symbols=240 matrix_payload=real_q8 synthetic_input=1 baseline=k0_exact_width widths=1..8 row_blocks=2,4,8 warmup=3 iters=20 shared_scope=standalone_q8_primitive'];
for(const [n,[b,p]] of Object.entries(W))a.push('K1_WEIGHT name='+n+' bytes='+b+' permD='+p+' sha256='+h(n));
let time=100;
for(const [n,[rows,bytes]] of Object.entries(C)){
 a.push('K1_SCOPE case='+n+' weight_bytes='+bytes+' weight_buffer='+bytes+' x_bytes=98304 y_bytes='+((8*rows+16)*4)+' device_before=0 device_after_buffers='+bytes+' input_sha256='+h('synthetic deterministic')+' shared_branch=standalone_no_routed');
 for(const rl of [0,2,4,8])for(let M=1;M<=8;M++)for(let rep=0;rep<20;rep++){let start=time,dur=rl===4?.002:rl===8?.0025:.003,end=start+dur;time=end+.001;
 a.push('K1_SAMPLE case='+n+' M='+M+' rl='+rl+' rep='+rep+' status=4 gpu_start='+start+' gpu_end='+end+' gpu_ms='+dur*1000+' host_ms=5 logical_bytes='+bytes);
 if([0,19].includes(rep)){for(let r=0;r<M;r++)a.push('K1_ROW case='+n+' M='+M+' rl='+rl+' rep='+rep+' row='+r+' output_sha256='+h(n+r));
 a.push('K1_CPU_ORACLE case='+n+' M='+M+' rl='+rl+' rep='+rep+' sample_count='+M*32+' max_abs=0.000001 relative_l2=0.0000001 max_ref_abs=3 max_output_abs=3 oracle_scope=sampled_rows_only');}
 }
 for(let M=1;M<=8;M++)for(const rl of [2,4,8])a.push('K1_PARITY case='+n+' M='+M+' rl='+rl+' exact_rows='+M+' total_rows='+M+' matches_k0=1');
 for(const rl of [0,2,4,8])for(let row=0;row<8;row++)a.push('K1_WIDTH_PARITY case='+n+' rl='+rl+' row='+row+' widths='+(8-row)+' exact=1');
}
a.push('K1_COMPLETE exact_sampled_rows=1 full_forward=NOT_RUN routed_experts=NOT_RUN');
const good=a.join('\n')+'\n',rc=path.join(d,'exit.rc');fs.writeFileSync(rc,'0\n');
const cases=[
 ['valid',good,0],['bad_fence',good.replace('status=4','status=5'),1],
 ['missing_sample',good.replace(/^K1_SAMPLE.*$/m,''),1],
 ['bad_source',good.replace(pin,'a'.repeat(64)),1],
 ['bad_weight',good.replace('permD=128','permD=64'),1],
 ['bad_repeat',good.replace(/^K1_ROW.*$/m,x=>x.replace(/output_sha256=[0-9a-f]{64}/,'output_sha256='+'a'.repeat(64))),1],
 ['wrong_k0_report',good.replace('matches_k0=1','matches_k0=0'),1],
 ['bad_width_parity',good.replace('widths=8 exact=1','widths=8 exact=0'),1],
 ['bad_oracle',good.replace('sample_count=32','sample_count=31'),1],
 ['bad_completion',good.replace(/^K1_COMPLETE.*$/m,''),1],
 ['bad_gpu_time',good.replace('gpu_ms=3 host_ms=5','gpu_ms=4 host_ms=5'),1],
];
for(const [n,s,expect] of cases){const f=path.join(d,n+'.log');fs.writeFileSync(f,s);const r=spawnSync(process.execPath,[path.join(here,'parse-k1.mjs'),'--stdout',f,'--rc',rc,'--source-sha',pin,'--synthetic'],{encoding:'utf8',maxBuffer:4*1024**2});if(r.status!==expect)throw Error(n+' '+r.status+' '+r.stderr);console.log('OFFLINE_SYNTHETIC '+n+' EXPECTED_RC='+expect+' ACTUAL_RC='+r.status);}
