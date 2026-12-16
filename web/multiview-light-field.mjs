// Optional MVL1. The binding for an authenticated base mesh supplies the
// digest of the compressed file. No photo/color data are stored here.
const hex=bytes=>Array.from(bytes,x=>x.toString(16).padStart(2,'0')).join('');
const check=(condition,msg)=>{if(!condition)throw Error('MVL1: '+msg);};
const digest=s=>typeof s==='string'&&/^[0-9a-f]{64}$/.test(s);
const MAX_VERTICES=32*1024*1024;

function checked(spec,base){
  const n=base?.vertices;
  check(spec?.format==='MVL1'&&digest(base?.sha256)&&digest(spec.sha256)&&
    spec.baseSha256===base.sha256&&spec.vertices===n,'incorrect base binding');
  check(Number.isSafeInteger(n)&&n>0&&n<=MAX_VERTICES&&Number.isSafeInteger(spec.bytes)&&
    spec.bytes>=64&&spec.bytes<=4*n+Math.ceil(n/32)+4096,'invalid size');
  return {n,bytes:spec.bytes,sha256:spec.sha256,base:base.sha256};
}

async function readExact(stream,size,signal){
  signal?.throwIfAborted();
  const reader=stream.getReader(),data=new Uint8Array(size);
  let cursor=0,complete=false;
  const stop=()=>{void reader.cancel().catch(()=>{});};
  signal?.addEventListener('abort',stop,{once:true});
  try{
    for(;;){
      const {value,done}=await reader.read();
      signal?.throwIfAborted();
      if(done)break;
      check(value instanceof Uint8Array && value.length<=size-cursor,'oversized field');
      data.set(value,cursor);cursor+=value.length;
    }
    check(cursor===size,'truncated field');
    complete=true;
    return data;
  }finally{
    signal?.removeEventListener('abort',stop);
    if(!complete)stop();
    reader.releaseLock();
  }
}

async function decode(bytes,plan,signal){
  signal?.throwIfAborted();
  check(bytes instanceof Uint8Array&&bytes.length===plan.bytes,'incorrect file size');
  const view=new DataView(bytes.buffer,bytes.byteOffset,bytes.byteLength);
  const flags=bytes[8],n=plan.n;
  check(view.getUint32(0)===0x4d564c31&&view.getUint32(4,true)===n&&flags<=15&&
    !bytes[9]&&!bytes[10]&&!bytes[11]&&hex(bytes.subarray(12,44))===plan.base,'wrong header');
  check(view.getUint16(44)===0x1f8b&&bytes[46]===8&&view.getUint32(plan.bytes-4,true)===4*n,
    'invalid gzip header or payload length');
  check(hex(new Uint8Array(await crypto.subtle.digest('SHA-256',bytes)))===plan.sha256,'hash mismatch');
  signal?.throwIfAborted();
  const stream=new Blob([bytes.subarray(44)]).stream().pipeThrough(new DecompressionStream('gzip'));
  const raw=await readExact(stream,4*n,signal);
  const result=new Uint8Array(4*n);
  for(let c=0;c<4;c++){
    let previous=0;
    const delta=(flags & (1<<c))!==0;
    for(let i=0;i<n;i++){
      const b=raw[c*n+i];
      const code=delta?previous=(previous+b)&255:b;
      if(c===2)check(code>=16&&code<=216,'gain out of range');
      result[4*i+c]=code;
    }
    if(n>500000&&globalThis.scheduler?.yield)await globalThis.scheduler.yield();
    signal?.throwIfAborted();
  }
  return result;
}

export async function decodeLightField(bytes,spec,base,{signal}={}){
  const plan=checked(spec,base);
  check(bytes instanceof Uint8Array&&bytes.length===plan.bytes,'incorrect file size');
  // Own the storage while WebCrypto authenticates and the stream inflates.
  return decode(new Uint8Array(bytes),plan,signal);
}

export async function fetchLightField(url,spec,base,{signal,fetcher=fetch,retry=false}={}){
  const plan=checked(spec,base);
  signal?.throwIfAborted();
  const response=await fetcher(url,{signal,cache:retry?'reload':'default',redirect:'error'});
  const length=response.headers?.get('content-length');
  if(response.status!==200||!response.body||response.redirected||
     (length!=null&&!response.headers.get('content-encoding')&&Number(length)!==plan.bytes)){
    void response.body?.cancel().catch(()=>{});
    throw Error('MVL1: incomplete light field response');
  }
  return decode(await readExact(response.body,plan.bytes,signal),plan,signal);
}

// Pages are already chart-expanded. Keep a single field per page, shared
// by both GPU refinement levels. Coverage reorders triples, never vertices.
export function lightPage(THREE,fields,decoded,vertices,first,count){
  check(fields instanceof Uint8Array&&fields.byteLength===vertices*4&&
    Number.isSafeInteger(first)&&first>=0&&Number.isSafeInteger(count)&&count>0&&
    decoded instanceof DataView&&6*vertices+12*(first+count)<=decoded.byteLength,'invalid page');
  const width=Math.min(8192,2**Math.ceil(Math.log2(Math.sqrt(count*3))));
  const height=Math.ceil(count*3/width);
  check(height<=8192,'lighting page too large');
  const dst=new Uint32Array(width*height);
  const aligned=fields.byteOffset%4===0?fields:new Uint8Array(fields);
  const words=new Uint32Array(aligned.buffer,aligned.byteOffset,vertices);
  let cursor=6*vertices+12*first;
  for(let j=0;j<count*3;j++,cursor+=4){
    const id=decoded.getUint32(cursor,true);
    if(id>=vertices)throw Error('MVL1: invalid vertex index');
    dst[j]=words[id];
  }
  const tex=new THREE.DataTexture(new Uint8Array(dst.buffer),width,height,THREE.RGBAFormat,THREE.UnsignedByteType);
  tex.magFilter=tex.minFilter=THREE.NearestFilter;
  tex.generateMipmaps=tex.flipY=false;
  tex.needsUpdate=true;
  return tex;
}
