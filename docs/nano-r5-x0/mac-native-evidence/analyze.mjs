import fs from "node:fs";
const path=process.argv[2]??new URL("dispatch-x0.raw.txt",import.meta.url);
const s=fs.readFileSync(path,"utf8");
if(!s.includes("PASS X0 standalone dependent work and timestamps only; actual model delta NOT_VERIFIED"))throw Error("missing fixture PASS marker");
const parse=l=>Object.fromEntries(l.split(/ +/).slice(1).map(x=>x.split("=")));
const rows=s.split("\n").filter(l=>l.startsWith("X0 mode=")).map(parse);
const fields=["encode_us","commit_us","wait_us","wall_us","gpu_span_us"];
if(rows.length!==156||rows.some(x=>x.valid!=="1"||fields.some(k=>!Number.isFinite(+x[k])||+x[k]<0)))throw Error("invalid trial receipt");
const med=v=>v.sort((a,b)=>a-b)[Math.floor(v.length/2)];
function stat(xs,expected){
 if(xs.length!==expected||new Set(xs.map(x=>x.rep)).size!==expected)throw Error("missing/duplicate repetition");
 let p50={};for(const k of fields)p50[k]=med(xs.map(x=>+x[k]));return p50;
}
const serial=[],fits=[];
for(const lanes of [1,32,3072]){
 const rr=rows.filter(x=>x.mode==="serial_one_cb"&&+x.lanes===lanes),pts=[];
 for(const n of [1,16,64,256,396,425,1024]){
  const p50=stat(rr.filter(x=>+x.n===n),7);serial.push({lanes,n,p50});pts.push([n,p50.gpu_span_us]);
 }
 const mx=pts.reduce((a,x)=>a+x[0],0)/pts.length,my=pts.reduce((a,x)=>a+x[1],0)/pts.length;
 const xx=pts.reduce((a,x)=>a+(x[0]-mx)**2,0),yy=pts.reduce((a,x)=>a+(x[1]-my)**2,0),xy=pts.reduce((a,x)=>a+(x[0]-mx)*(x[1]-my),0);
 fits.push({lanes,slope_us:xy/xx,intercept_us:my-xy/xx*mx,r2:xy**2/(xx*yy)});
}
const reported=s.split("\n").filter(x=>x.startsWith("X0_FIT ")).map(parse);
for(const f of fits){
 const r=reported.find(x=>+x.lanes===f.lanes);
 if(!r||Math.abs(+r.slope_us-f.slope_us)>2e-6||Math.abs(+r.intercept_us-f.intercept_us)>1e-3||Math.abs(+r.r2-f.r2)>2e-6)throw Error("fixture fit differs from independent re-fit");
}
const split=[];
for(const n of [1,16,64]){
 const p50=stat(rows.filter(x=>x.mode==="split_cb_per_dispatch"&&+x.n===n&&+x.lanes===1),3);
 split.push({n,p50,per_dispatch_us:Object.fromEntries(Object.entries(p50).map(([k,v])=>[k,v/n]))});
}
console.log(JSON.stringify({verification:"156/156 actual standalone GPU receipts valid, independent re-fit matches",serial,fits,split,actual_model_delta:"NOT_VERIFIED"},null,2));
