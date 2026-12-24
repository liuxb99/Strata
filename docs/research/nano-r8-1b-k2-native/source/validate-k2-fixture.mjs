// Offline completeness validator: no model, service or GPU.
export function validateK2(text){
 const patterns={36:{20:29,13:43,8:54},37:{7:57,4:69,5:69}};
 const seen=new Set();let end=0;
 for(const line of text.trim().split(/\r?\n/)){
  if(line==='K2_FIXTURE_COMPLETE cases=44 exact_fused_split=1 canonical_reference_inherited_K0=NOT_RETESTED'){if(end++)throw Error('duplicate complete');continue;}
  if(end)throw Error('case after complete');
  const m=/^K2_CASE code=(36|37) stage=(1|2) T=([1-8]) groups=(\d+) trace_lid=(-1|\d+) bitdiff=0 dispatchA=1 dispatchB=2$/.exec(line);
  if(!m)throw Error('malformed or failed K2 case');
  const [,code,stage,t,gs,trace]=m;
  const expect=trace==='-1'?10*Math.ceil(Number(t)/4):Number(t)===8?patterns[code][trace]:undefined;
  if(!Number.isSafeInteger(expect)||Number(gs)!==expect)throw Error('unexpected group count or pattern');
  const key=[code,stage,t,trace].join(':');if(seen.has(key))throw Error('duplicate case '+key);seen.add(key);
 }
 if(seen.size!==44||end!==1)throw Error('incomplete fixture');
 return {cases:seen.size,scope:'synthetic exact fused/split output only, K0 canonical reference and actual model NOT_RETESTED'};
}
