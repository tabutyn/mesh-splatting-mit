// Stream one already range-checked HTTP body. A complete segment can enter
// the decoder while subsequent segments in the same request are in flight.
const check=(ok,reason)=>{if(!ok)throw Error('MVD1: '+reason);};
const isHash=s=>typeof s==='string'&&/^[0-9a-f]{64}$/.test(s);
const uint=n=>Number.isSafeInteger(n)&&n>=0;
export const photoCodec='avif-rows-v1';

export function validateBands(spec){
  const {prefixBytes:n,prefixSha256,bytes,width:w,height:h,resolution:r}=spec;
  check(spec.codec===photoCodec&&uint(n)&&n>0&&uint(bytes)&&n<bytes&&bytes<=8*1024*1024&&
    isHash(prefixSha256)&&uint(r)&&r>=4&&r<=32&&uint(w)&&w<=4096&&w>=r+2&&
    uint(h)&&h<=4096&&h>=2*(r+2)&&!(w%(r+2))&&!(h%(r+2)),'invalid photo bands');
}

async function verify(bytes,hash,signal){
  const digest=new Uint8Array(await crypto.subtle.digest('SHA-256',bytes));
  signal?.throwIfAborted();
  check(Array.from(digest,n=>n.toString(16).padStart(2,'0')).join('')===hash,'SHA-256 mismatch');
}

export async function readDetailRange(body,{start,end,requests},{
  signal,onBytes,onInvalid,onPrefix,onSegment,
}={}){
  check(uint(start)&&uint(end)&&end>start&&end-start<=8*1024*1024&&
    Array.isArray(requests)&&requests.length&&requests.length<=8192,'invalid group');
  let cursor=start;
  for(const {segment:s} of requests){
    check(uint(s.offset)&&s.offset>=cursor&&uint(s.bytes)&&s.bytes&&s.bytes<=end-s.offset&&
      isHash(s.sha256),'invalid segment order or size');
    if(s.codec===photoCodec)validateBands(s);
    cursor=s.offset+s.bytes;
  }
  check(cursor===end,'unclaimed range tail');
  signal?.throwIfAborted();
  const reader=body.getReader(),results=[];
  const abort=()=>{reader.cancel(signal?.reason).catch(()=>{});};
  let pending=new Uint8Array(),done=false,firstError;
  signal?.addEventListener('abort',abort,{once:true});
  async function take(n,out){
    for(let at=0;at<n;){
      signal?.throwIfAborted();
      if(!pending.length){
        const chunk=await reader.read();
        signal?.throwIfAborted();
        check(!chunk.done&&chunk.value instanceof Uint8Array,'length mismatch');
        pending=chunk.value;
        onBytes?.(pending.length);
        if(!pending.length)continue;
      }
      const count=Math.min(n-at,pending.length);
      out?.set(pending.subarray(0,count),at);
      pending=pending.subarray(count);at+=count;
    }
  }
  try{
    cursor=start;
    for(const request of requests){
      const s=request.segment;
      await take(s.offset-cursor);
      const data=new Uint8Array(s.bytes);
      const cut=s.codec===photoCodec?s.prefixBytes:0;
      let invalid;
      if(cut){
        const first=data.subarray(0,cut);
        await take(cut,first);
        try{await verify(first,s.prefixSha256,signal);}
        catch(e){if(signal?.aborted)throw e;invalid=e;}
        if(!invalid&&onPrefix)await onPrefix({request,bytes:first.slice().buffer});
      }
      await take(s.bytes-cut,data.subarray(cut));
      cursor=s.offset+s.bytes;
      if(cursor===end){
        check(!pending.length&&(await reader.read()).done,'length mismatch');
        signal?.throwIfAborted();done=true;
      }
      if(!invalid)try{await verify(data,s.sha256,signal);}
      catch(e){if(signal?.aborted)throw e;invalid=e;}
      if(invalid){
        if(onInvalid)onInvalid(request,invalid);
        else if(onPrefix||onSegment)throw invalid;
        else firstError??=invalid;
        continue;
      }
      const result={request,bytes:data.buffer};
      results.push(result);
      if(onSegment)await onSegment(result,cursor<end);
      signal?.throwIfAborted();
    }
    if(firstError)throw firstError;
    return results;
  }finally{
    signal?.removeEventListener('abort',abort);
    if(!done)abort();
    reader.releaseLock();
  }
}

// A band contains whole charts. Recreate the repeated filter gutter locally.
// Unreceived charts have zero alpha so the shader can use the parent there.
export function expandBand(target,compact,layout,row,count){
  const {width,height,resolution:r}=layout,pitch=r+2,cols=width/pitch;
  check(uint(row)&&uint(count)&&count&&uint(cols)&&uint(height/pitch)&&row+count<=height/pitch&&
    target.length===width*height*4&&compact.length===count*cols*r*r*4,'invalid chart band');
  const src=new Uint32Array(compact.buffer,compact.byteOffset,compact.length/4);
  const dst=new Uint32Array(target.buffer,target.byteOffset,target.length/4);
  for(let y=0;y<count*pitch;y++){
    const sy=Math.floor(y/pitch)*r+Math.min(r-1,Math.max(0,y%pitch-1));
    let input=sy*cols*r,output=(row*pitch+y)*width;
    for(let x=0;x<cols;x++){
      dst[output++]=src[input];
      for(let i=0;i<r;i++)dst[output++]=src[input++];
      dst[output++]=src[input-1];
    }
  }
}

// Called in a dedicated worker with a verified prefix or a verified full
// record. The optional cache belongs to that worker and is keyed by digest.
export async function decodeBands(data,spec,{prefix=false,cache}={}){
  validateBands(spec);
  const {width,height,resolution:r,prefixBytes:n}=spec;
  check(data.byteLength===(prefix?n:spec.bytes),'wrong photo payload length');
  const rows=height/(r+2),mid=Math.floor(rows/2),w=width/(r+2)*r;
  const pixels=new ImageData(width,height);
  const options={imageOrientation:'none',premultiplyAlpha:'none',colorSpaceConversion:'none'};
  async function band(bytes,row,count){
    const bitmap=await createImageBitmap(new Blob([bytes],{type:'image/avif'}),options);
    let surface;
    try{
      check(bitmap.width===w&&bitmap.height===count*r,'unexpected AVIF dimensions');
      surface=new OffscreenCanvas(w,count*r);
      const ctx=surface.getContext('2d',{willReadFrequently:true,colorSpace:'srgb'});
      ctx.drawImage(bitmap,0,0);
      const compact=ctx.getImageData(0,0,w,count*r).data;
      expandBand(pixels.data,compact,spec,row,count);
    }finally{
      bitmap.close();
      if(surface)surface.width=surface.height=1;
    }
  }
  const key=[spec.prefixSha256,width,height,r].join(':');
  if(!prefix&&cache?.has(key)){
    pixels.data.set(cache.get(key));cache.delete(key);
  }else await band(data.slice(0,n),0,mid);
  if(!prefix)await band(data.slice(n),mid,rows-mid);
  else if(cache){
    const used=mid*(r+2)*width*4;
    if(used<=4*1024*1024){
      if(cache.size>=2)cache.delete(cache.keys().next().value);
      cache.set(key,pixels.data.slice(0,used));
    }
  }
  return {pixels,charts:(prefix?mid:rows)*w/r};
}
