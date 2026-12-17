// Adaptive edge residuals. All counts reset for every verified MVD1 range.
function check(ok,reason){if(!ok)throw Error('MVR1: '+reason);}

export function decodeEdgeRange(bytes,size){
  check(bytes instanceof Uint8Array && bytes.length>=28 && bytes.length<=4*1024**2 &&
    Number.isSafeInteger(size) && size>=24 && size<=4*1024**2,'range size');
  const header=new DataView(bytes.buffer,bytes.byteOffset,bytes.byteLength);
  const edges=header.getUint32(16,true),start=24+header.getUint32(20,true);
  check(header.getUint32(0)===0x4d565231 && edges>0 && start+edges===size,'range header');
  const raw=new Uint8Array(size);
  raw.set(bytes.subarray(0,24));
  raw[2]=68; // MVR1 -> MVD1

  let lo=0,hi=0xffffffff,code=header.getUint32(24),pos=28;
  const counts=new Uint16Array(2*(96+1024)).fill(1);
  for(let k=0;k<32;k+=2)counts[k]=3;
  function read(context){
    const i=2*context,zero=counts[i],total=zero+counts[i+1];
    // The product stays below 2^42. Avoid 32-bit coercion until shifting.
    const pivot=lo+Math.floor((hi-lo)*zero/total);
    const bit=code>pivot?1:0;
    if(bit)lo=pivot+1;else hi=pivot;
    counts[i+bit]++;
    if(total>=512){
      counts[i]=(counts[i]+1)>>>1;counts[i+1]=(counts[i+1]+1)>>>1;
    }
    while((lo>>>24)===(hi>>>24)){
      if(pos>=bytes.length)throw Error('MVR1: truncated range');
      lo=(lo<<8)>>>0;hi=((hi<<8)|255)>>>0;
      code=((code<<8)|bytes[pos++])>>>0;
    }
    return bit;
  }
  let previous=0;
  for(let i=24;i<start;i++){
    const base=96+256*(previous===0?0:previous<8?1:previous<128?2:3);
    let node=1;
    while(node<256)node=2*node+read(base+node);
    raw[i]=previous=node-256;
  }
  let history=0,age=0,sign=0;
  for(let i=start;i<size;i++){
    const active=read(history+4*Math.min(3,Math.floor(age/5)));
    history=(2*history+active)&3;
    if(!active){age++;continue;}
    age=0;
    sign=read(16+sign);
    let width=0;
    while(width<6 && read(18+width))width++;
    let magnitude=1<<width;
    for(let k=0;k<width;k++)magnitude|=read(32+8*width+k)<<k;
    raw[i]=sign?-magnitude:magnitude;
  }
  check(pos===bytes.length && code===lo,'invalid range termination');
  return raw;
}
