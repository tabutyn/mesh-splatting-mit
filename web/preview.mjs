// An MVP1 palette adds a first-color pass to an existing MVM3 stream.
// Geometry is decoded once. Later atlas pages replace only pixel data.
import {readBase} from './stream.mjs';
import {overviewPage} from './progressive-overview.mjs';
import {gzipStream} from './multiview-refinement-codec.mjs';

const check=(ok,reason)=>{ if(!ok)throw Error('MVP1: '+reason); };
const hash=s=>typeof s==='string' && /^[0-9a-f]{64}$/.test(s);
const vector=v=>Array.isArray(v) && v.length===3 && v.every(Number.isFinite);

export function validatePreview(desc,lod) {
  const colors=desc?.colors, parts=lod?.stream?.segments;
  check(desc?.format==='MVP1' && lod?.stream?.format==='MVS1' && hash(lod.sha256) &&
    desc.sourceSha256===lod.sha256 && lod.stream.sha256===lod.sha256 &&
    desc.vertices===lod.vertices && desc.triangles===lod.triangles &&
    Number.isSafeInteger(lod.vertices) && lod.vertices>0 && lod.vertices<=2**23 &&
    Number.isSafeInteger(lod.triangles) && lod.triangles>0 && lod.triangles<=2**23 &&
    Array.isArray(parts) && parts.length>=3 && hash(colors?.sha256) &&
    Number.isSafeInteger(colors.bytes) && colors.bytes>=15 && colors.bytes<=780+lod.vertices &&
    vector(desc.min) && vector(desc.extent) && desc.extent.every(x=>x>0) &&
    desc.bytes===lod.bytes+colors.bytes && desc.bytes<=128*1024**2 &&
    desc.baseBytes===parts[0].bytes+parts[1].bytes+colors.bytes,'invalid overview binding');
}

async function exact(stream,n,signal) {
  const reader=stream.getReader(),bytes=new Uint8Array(n);
  let pos=0;
  try {
    while(true) {
      signal?.throwIfAborted();
      const {value,done}=await reader.read();
      if(done)break;
      check(value instanceof Uint8Array && value.length<=n-pos,'too many palette bytes');
      bytes.set(value,pos);
      pos+=value.length;
    }
    check(pos===n,'truncated palette');
    return bytes;
  }finally{
    reader.cancel().catch(()=>{});
    reader.releaseLock();
  }
}

export async function readPalette(stream,desc,signal) {
  const n=desc.vertices;
  check(Number.isSafeInteger(n) && n>0 && n<=2**23 && Number.isSafeInteger(desc.colors.bytes) &&
    desc.colors.bytes>=15 && desc.colors.bytes<=n+780,'invalid palette size');
  const data=await exact(stream,desc.colors.bytes,signal);
  const digest=new Uint8Array(await crypto.subtle.digest('SHA-256',data));
  check(Array.from(digest,b=>b.toString(16).padStart(2,'0')).join('')===desc.colors.sha256,
    'palette digest mismatch');
  const view=new DataView(data.buffer), colors=view.getUint16(8,true), width=data[10], mode=data[11];
  check(view.getUint32(0)===0x4d565031 && view.getUint32(4,true)===n &&
    colors>=1 && colors<=256 && width===32-Math.clz32(colors-1) &&
    12+3*colors<=data.length && mode<=1,'invalid palette header');
  const body=data.subarray(12+colors*3);
  if(!mode)check(body.length===Math.ceil(n*width/8) &&
    (!(n*width%8) || !(body.at(-1) >>> (n*width%8))),'invalid palette bits');
  const indices=mode?await exact(gzipStream(body,n),n,signal):null;
  const coefficients=new Float32Array(n*3);
  for(let i=0;i<n;i++){
    const p=(i*width)>>>3, shift=(i*width)&7;
    const id=indices?indices[i]:((body[p] | body[p+1]<<8)>>>shift)&((1<<width)-1);
    if(id>=colors)throw Error('MVP1: invalid color index');
    for(let j=0;j<3;j++)coefficients[3*i+j]=data[12+3*id+j]/255;
  }
  return coefficients;
}

function* retile(rgba,spec,first) {
  const cols=spec.width/4;
  for(let begin=0;begin<spec.triangles;begin+=8192) {
    const faces=Math.min(8192,spec.triangles-begin),width=512,height=Math.ceil(faces/128)*4;
    const pixels=new Uint8Array(4*width*height);
    let i=0;
    while(i<faces) {
      const col=(begin+i)%cols, row=Math.floor((begin+i)/cols);
      const n=Math.min(cols-col,128-i%128,faces-i);
      for(let y=0;y<4;y++){
        const src=((4*row+y)*spec.width+4*col)*4;
        const dst=((4*Math.floor(i/128)+y)*width+4*(i%128))*4;
        pixels.set(rgba.subarray(src,src+n*16),dst);
      }
      i+=n;
    }
    yield {group:(first+begin)/8192,faces,width,height,pixels};
  }
}

async function atlas(bytes,spec) {
  const bitmap=await createImageBitmap(new Blob([bytes],{type:'image/avif'}),
    {imageOrientation:'none',premultiplyAlpha:'none',colorSpaceConversion:'none'});
  try {
    check(bitmap.width===spec.width && bitmap.height===spec.height,'atlas dimensions');
    const ctx=new OffscreenCanvas(bitmap.width,bitmap.height).getContext('2d',{willReadFrequently:true});
    ctx.drawImage(bitmap,0,0);
    return ctx.getImageData(0,0,bitmap.width,bitmap.height).data;
  } finally {bitmap.close();}
}

/** Both streams must belong to the trusted descriptor. The consumer
 * controls backpressure by awaiting each page before requesting the next. */
export async function* previewPages(body,palette,desc,lod,{signal,decodeImage=atlas,retainBasis=false}={}) {
  validatePreview(desc,lod);
  const coefficients=await readPalette(palette,desc,signal);
  let header,first=0,bytes=desc.baseBytes;
  for await(const part of readBase(body,lod.stream,{signal,maxPagePixels:2048**2})) {
    if(part.type==='header') {
      header=part.header;
      check(header.geometryCoding==='valence-v1' && header.vertices===lod.vertices &&
        header.triangles===lod.triangles && header.pages.every((p,i)=>p.compactCharts &&
        (i===header.pages.length-1 || !(p.triangles%8192))) &&
        header.min.every((x,i)=>x===desc.min[i] && header.extent[i]===desc.extent[i]),'wrong model');
    } else if(part.type==='geometry') {
      const n=header.vertices;
      const start=6*n;
      const positions=new Uint16Array(part.source,0,n*3);
      const indices=start%4?new Uint32Array(part.source.slice(start)):new Uint32Array(part.source,start);
      const model={positions,indices,coefficients,
        header:{faces:header.triangles,resolution:4,block:8192,terms:1,step:1}};
      for(let g=0;g<Math.ceil(header.triangles/8192);g++){
        signal?.throwIfAborted();
        yield {type:'page',pass:'base',bytes,page:overviewPage(model,g,true)};
      }
      const item={type:'base',bytes};
      if(retainBasis){
        item.source=part.source;
        item.grid={min:header.min,extent:header.extent};
      }
      yield item;
    } else {
      const spec=header.pages[part.page],rgba=await decodeImage(part.bytes,spec);
      check(rgba?.length===spec.width*spec.height*4,'wrong atlas size');
      bytes+=part.bytes.length;
      for(const page of retile(rgba,spec,first)) {
        signal?.throwIfAborted();
        yield {type:'page',pass:'fine',bytes,page};
      }
      first+=spec.triangles;
    }
  }
  check(first===desc.triangles && bytes===desc.bytes,'incomplete preview');
  yield {type:'done',bytes};
}
