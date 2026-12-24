import fs from 'node:fs';import crypto from 'node:crypto';
const [a,b]=process.argv.slice(2).map(p=>fs.readFileSync(p));if(a.length!==b.length||a.length%2)throw Error('shape mismatch');
const temp=new ArrayBuffer(4),u=new Uint32Array(temp),f=new Float32Array(temp),bf=v=>{u[0]=v<<16;return f[0]};
let mismatches=0,ma=0,ss=0,aa=0,bb=0,ab=0;
for(let i=0;i<a.length;i+=2){let x=a.readUInt16LE(i),y=b.readUInt16LE(i);if(x!==y)mismatches++;let X=bf(x),Y=bf(y);if(!Number.isFinite(X)||!Number.isFinite(Y))throw Error('nonfinite');let delta=X-Y;ma=Math.max(ma,Math.abs(delta));ss+=delta*delta;aa+=X*X;bb+=Y*Y;ab+=X*Y;}
console.log(JSON.stringify({elements:a.length/2,mismatches,exact:mismatches===0,maxAbs:ma,relativeL2:Math.sqrt(ss/aa),cosine:ab/Math.sqrt(aa*bb),shaA:crypto.createHash('sha256').update(a).digest('hex'),shaB:crypto.createHash('sha256').update(b).digest('hex')}));
