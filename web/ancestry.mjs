// MVH1 stores a path through each vertex fan to an overview representative.
// The indexed child stays intact throughout decoding, reversal and cancellation.
import {gzipStream} from './multiview-refinement-codec.mjs';
import {decoderClock,decodeFan} from './valence.mjs';

function check(ok,reason){ if(!ok)throw new Error('MVH1: '+reason); }
const hash=s=>typeof s==='string' && /^[a-f0-9]{64}$/.test(s);
const hex=bytes=>Array.from(bytes,x=>x.toString(16).padStart(2,'0')).join('');
async function digest(bytes){return hex(new Uint8Array(await crypto.subtle.digest('SHA-256',bytes)));}

async function inflate(bytes,size,signal,pause) {
  if(bytes[0]===0x46)return decodeFan(bytes,size,pause);
  const reader=gzipStream(bytes,size).getReader(), output=new Uint8Array(size);
  let offset=0;
  try{
    for(;;){
      signal?.throwIfAborted();
      const {done,value}=await reader.read();
      if(done)break;
      check(value.length<=size-offset,'too many fan codes');
      output.set(value,offset);
      offset+=value.length;
    }
    check(offset===size,'missing fan codes');
    return output;
  }finally{
    reader.cancel().catch(()=>{});
    reader.releaseLock();
  }
}

async function restore(raw,child,n,f,pause) {
  const codes=new Uint32Array(n),roots=new Int32Array(n).fill(-1);
  const words=new DataView(raw.buffer,raw.byteOffset,raw.length);
  let next=n;
  for(let i=0;i<n;i++){
    if(pause && (i&32767)===0)await pause();
    let d=raw[i];
    if(d===255){
      check(next+4<=raw.length,'truncated fan escape');
      d=words.getUint32(next,true);
      next+=4;
      check(d>=255 && d<=2*f,'invalid fan escape');
    }
    codes[i]=d;
    if(!d)roots[i]=i;
  }
  check(next===raw.length,'unused fan escapes');
  for(let p=6*n;p<child.byteLength;p+=12){
    if(pause && ((p-6*n)&65535)===0)await pause();
    for(let j=0;j<3;j++){
      const v=child.getUint32(p+4*j,true);
      if(v>=n)throw new Error('MVH1: invalid child vertex');
      const d=codes[v];
      if(!d)continue;
      if(d<=2){
        roots[v]=child.getUint32(p+4*((j+d)%3),true);
        codes[v]=0;
      }else codes[v]=d-2;
    }
  }
  for(let v=0;v<n;v++){
    if(pause && (v&16383)===0)await pause();
    let u=v,depth=0;
    while(roots[u]!==u){
      const prev=roots[u];
      if(prev<0)throw new Error('MVH1: cycle or unknown fan edge');
      codes[depth++]=u;
      roots[u]=-2;
      u=prev;
    }
    for(let i=0;i<depth;i++)roots[codes[i]]=u;
  }
  return roots;
}

async function parentBytes(child,roots,p,t,pause) {
  const n=roots.length, ids=new Uint32Array(n);
  const raw=new Uint8Array(p*6+t*12),out=new DataView(raw.buffer);
  let count=0;
  for(let i=0;i<n;i++){
    if(pause && (i&32767)===0)await pause();
    if(roots[i]!==i)continue;
    check(count<p,'too many representatives');
    ids[i]=count;
    for(let j=0;j<6;j+=2)out.setUint16(6*count+j,child.getUint16(6*i+j,true),true);
    count++;
  }
  check(count===p,'representative count');
  let offset=6*p;
  for(let i=6*n;i<child.byteLength;i+=12){
    if(pause && ((i-6*n)&65535)===0)await pause();
    const a=ids[roots[child.getUint32(i,true)]], b=ids[roots[child.getUint32(i+4,true)]];
    const c=ids[roots[child.getUint32(i+8,true)]];
    if(a===b || b===c || c===a)continue;
    if(offset+12>raw.length)throw new Error('MVH1: excess parent faces');
    out.setUint32(offset,a,true);
    out.setUint32(offset+4,b,true);
    out.setUint32(offset+8,c,true);
    offset+=12;
  }
  check(offset===raw.length,'parent face count');
  return raw;
}

async function readLinks(bytes,descriptor,child,parent,signal,pause) {
  signal?.throwIfAborted();
  const n=child.vertices, f=child.triangles, p=parent.vertices, t=parent.triangles;
  check(bytes instanceof Uint8Array && bytes.length===descriptor?.bytes && bytes.length>=74 &&
    descriptor.format==='MVH1' && hash(descriptor.sha256) && hash(child.sha256) &&
    hash(parent.sha256) && descriptor.childSha256===child.sha256 &&
    descriptor.parentSha256===parent.sha256,'unbound hierarchy');
  check([n,f,p,t].every(x=>Number.isSafeInteger(x)&&x>0) && p<=n && t<=f &&
    6*n+12*f<=512*1024**2 && bytes.length<=6*n+65536,'invalid hierarchy size');
  const data=new DataView(bytes.buffer,bytes.byteOffset,bytes.byteLength);
  check(data.getUint32(0)===0x4d564831 &&
    [n,f,p,t].every((x,i)=>data.getUint32(4+i*4,true)===x),'incompatible counts');
  const size=data.getUint32(20,true);
  check(size>=n && size<=5*n && await digest(bytes)===descriptor.sha256,'corrupt hierarchy');
  const raw=await inflate(bytes.subarray(56),size,signal,pause);
  signal?.throwIfAborted();
  const parentHash=hex(bytes.subarray(24,56));
  check(parentHash===descriptor.parentGeometrySha256,'unbound parent geometry');
  return {raw,n,f,p,t,parentHash,childSha256:child.sha256,parentSha256:parent.sha256,
    linksSha256:descriptor.sha256};
}

/** Bind a received parent to the independently authenticated MVH1 forest.
 * Only the vertices with zero fan ordinal already exist in the parent. */
export async function prepareBasis(bytes,descriptor,child,parent,parentSource,parentHeader,{signal,timeSliceMs}={}) {
  const pause=decoderClock(timeSliceMs,signal);
  const basis=await readLinks(bytes,descriptor,child,parent,signal,pause);
  const {n,p,t,raw,parentHash}=basis;
  check(parentSource instanceof ArrayBuffer && parentSource.byteLength===6*p+12*t &&
    parentHeader?.min?.length===3 && parentHeader.extent?.length===3 &&
    (await digest(parentSource))===parentHash,'incorrect parent source');
  signal?.throwIfAborted();
  const inherited=new Uint32Array(n);
  let index=0;
  for(let i=0;i<n;i++){
    if(pause && (i&32767)===0)await pause();
    if(raw[i]===0)inherited[i]=++index;
  }
  check(index===p,'incorrect root count');
  return {...basis, inherited, points:new DataView(parentSource,0,6*p),
    min:Array.from(parentHeader.min),extent:Array.from(parentHeader.extent)};
}

/** Check the complete fine mesh against the coarse endpoint before display. */
export async function verifyBasis(basis,source,{signal,timeSliceMs}={}) {
  signal?.throwIfAborted();
  const {n,f,p,t,raw,parentHash}=basis;
  check(source instanceof ArrayBuffer && source.byteLength===6*n+12*f,'invalid child source');
  const indexed=new DataView(source);
  const pause=decoderClock(timeSliceMs,signal);
  const roots=await restore(raw,indexed,n,f,pause);
  const sha=await digest(await parentBytes(indexed,roots,p,t,pause));
  signal?.throwIfAborted();
  check(sha===parentHash,'incorrect parent geometry');
  return roots;
}

/** Existing standalone keyframes can also use links just for morphing. */
export async function decodeAncestry(bytes,descriptor,child,source,parent,{signal,timeSliceMs}={}) {
  const basis=await readLinks(bytes,descriptor,child,parent,signal,decoderClock(timeSliceMs,signal));
  return verifyBasis(basis,source,{signal,timeSliceMs});
}

/** Expand only the requested draw page. At amount zero the additional
 * faces have zero area. At one all child samples are reproduced exactly. */
export function expandParent(source,roots,first,count) {
  const n=roots.length, indexed=new DataView(source);
  check(Number.isSafeInteger(first) && first>=0 && Number.isSafeInteger(count) && count>0 &&
    6*n+12*(first+count)<=source.byteLength,'invalid draw range');
  const out=new Uint16Array(count*9);
  for(let i=0;i<3*count;i++){
    const id=indexed.getUint32(6*n+12*first+4*i,true),root=roots[id];
    if(!(root>=0 && root<n))throw new Error('MVH1: invalid representative');
    for(let k=0;k<3;k++)out[3*i+k]=indexed.getUint16(root*6+2*k,true);
  }
  return out;
}

/** Wire into a Three.js opaque base material after its host styling hook. */
export function installParentMorph(material,amount) {
  const old=material.onBeforeCompile, key=material.customProgramCacheKey?.()??'';
  material.customProgramCacheKey=()=>key+'|mvh-1';
  material.onBeforeCompile=function(shader,renderer){
    old?.call(this,shader,renderer);
    const mark='#include <begin_vertex>';
    check(shader.vertexShader.includes(mark),'missing position hook');
    shader.uniforms.mvhAmount=amount;
    shader.vertexShader='attribute vec3 mvhParent;\nuniform float mvhAmount;\n'+
      shader.vertexShader.replace(mark,mark+`
        if(mvhAmount<1.) transformed=mix(mvhParent,transformed,mvhAmount);
      `);
  };
}
