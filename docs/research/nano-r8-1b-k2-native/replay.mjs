import fs from 'node:fs';import path from 'node:path';import crypto from 'node:crypto';
import {fileURLToPath} from 'node:url';import {validateK2} from './source/validate-k2-fixture.mjs';
const root=path.dirname(fileURLToPath(import.meta.url)),d=path.join(root,'actual'),s=path.join(root,'source'),read=f=>fs.readFileSync(f),sha=f=>crypto.createHash('sha256').update(read(f)).digest('hex'),req=(b,m)=>{if(!b)throw Error(m)};
const i=JSON.parse(read(path.join(d,'input-receipt.json'))),r=JSON.parse(read(path.join(d,'result.json')));
req(r.code===0&&r.signal===null&&r.stopped===null&&read(path.join(d,'native.rc')).toString().trim()==='0','native status');
req(JSON.stringify(i.pins)===JSON.stringify(r.pins),'receipt pins disagree');
for(const [k,f] of Object.entries({shader:'nc_kernels.metal',host:'nc_engine.mm',contract:'nc_k2_split_contract.hpp',fixture:'k2-fixture.mm',outputContract:'k2-output-contract.hpp',outputTest:'test-output-contract.cpp',outputTestLog:'output-contract-p0.txt',pattern:'e3-patterns.hpp'}))req(sha(path.join(s,f))===r.pins[k],'source pin '+k);
req(r.pins.commit==='49ceb4779bb962d1ee230eca0b60e2ae7b195ad0','candidate commit');
const so=path.join(d,'stdout.log'),se=path.join(d,'stderr.log');
req(sha(so)===r.stdoutSHA&&sha(se)===r.stderrSHA&&read(se).length===0,'raw SHA');
const v=validateK2(read(so).toString());req(JSON.stringify(v)===JSON.stringify(r.completeness),'actual parse replay');
const samples=read(path.join(d,'samples.jsonl')).toString().trim().split('\n').map(JSON.parse);
req(samples.length>=2&&samples[0].freeBytes>=i.minAdmissionFreeBytes,'admission');
req(samples.every(x=>x.pressure===1&&x.freeBytes>=i.minRuntimeFreeBytes&&x.swapout===samples[0].swapout&&x.running===0&&x.queued===0&&x.slots===4&&x.kv==='q4_0'&&x.images===1&&x.sharedRO===true),'safety');
const elapsed=(Date.parse(r.endedUTC)-Date.parse(i.startedUTC))/1000;req(Number.isFinite(elapsed)&&elapsed>0&&elapsed<=i.maxRunSeconds,'elapsed');
req(read(path.join(s,'output-contract-p0.txt')).toString().trim()==='K2_OUTPUT_CONTRACT PASS positive=2 negative=4 both_arms_same_unwritten=REJECTED','host P0 test');
const original=read(so).toString(),bad=[original.replace('bitdiff=0','bitdiff=1'),original.replace(/^K2_CASE.*\n/,''),original.replace('groups=10','groups=11'),original+original.split('\n')[0]+'\n'];for(const x of bad){let failed=false;try{validateK2(x)}catch{failed=true}req(failed,'negative parser discriminant')}
console.log(JSON.stringify({verdict:'PASS_SYNTHETIC_SPLIT_ONLY',cases:v.cases,minFreeGiB:Math.min(...samples.map(x=>x.freeBytes))/2**30,swapoutDelta:samples.at(-1).swapout-samples[0].swapout,elapsedSeconds:elapsed,offlineNegativeParserCases:bad.length,hostP0:'historical actual 2 positive/4 negative, no new CPU compile',scope:v.scope,rawSHA:r.stdoutSHA},null,2));
