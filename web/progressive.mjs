// MSP1 browser decoder. The transport supplies a complete base prefix and
// subsequent packet-aligned ranges. No rendering framework is required.
const check=(ok,reason)=>{if(!ok)throw new Error('MSP1: '+reason);};
const bytes=x=>x instanceof Uint8Array?x:new Uint8Array(x);
const view=x=>new DataView(x.buffer,x.byteOffset,x.byteLength);
const crcTable=Uint32Array.from({length:256},(_,i)=>{
  for(let n=0;n<8;n++)i=(i>>>1)^((i&1)?0xedb88320:0);
  return i;
});
function crc(data){
  let c=-1;
  for(let i=0;i<data.length;i++){
    if(i===72)i=76;
    c=crcTable[(c^data[i])&255]^(c>>>8);
  }
  return (c^-1)>>>0;
}
async function inflate(data,size){
  const out=new Uint8Array(size);
  const stream=new Blob([data]).stream().pipeThrough(new DecompressionStream('deflate'));
  const reader=stream.getReader();
  let cursor=0;
  try{
    for(;;){
      const {value,done}=await reader.read();
      if(done)break;
      check(cursor+value.length<=size,'inflated section too large');
      out.set(value,cursor);cursor+=value.length;
    }
    check(cursor===size,'short inflated section');
    return out;
  }finally{await reader.cancel().catch(()=>{});reader.releaseLock();}
}
async function unshuffle(data,Type,n){
  const stride=Type.BYTES_PER_ELEMENT,raw=await inflate(data,n*stride);
  const out=new Type(n),dst=new Uint8Array(out.buffer);
  const little=new Uint8Array(new Uint16Array([1]).buffer)[0];
  for(let k=0;k<stride;k++){
    const off=little?k:stride-1-k;
    for(let i=0;i<n;i++)dst[i*stride+off]=raw[k*n+i];
  }
  return out;
}

export function mspHeader(input,total,{maxDecodedBytes=512*1024*1024}={}){
  const data=bytes(input);
  check(data.length>=76&&Number.isSafeInteger(total)&&total>=76,'header or file size');
  const dv=view(data),u=i=>dv.getUint32(i,true);
  check(dv.getUint32(0)===0x4d535031,'bad magic');
  const vertices=u(4),faces=u(8),terms=u(12),resolution=u(16),block=u(20),bits=u(24);
  const coarse=u(28),fine=u(32),payload=u(36),step=dv.getFloat64(40,true);
  const background=[48,56,64].map(i=>dv.getFloat64(i,true));
  check(vertices&&faces&&(terms===1||terms===4)&&resolution!==1&&resolution<=64&&
    block>0&&block<=65536&&block*resolution**2<=1048576&&bits>=1&&bits<=8&&
    step>0&&step<=1&&background.every(Number.isFinite),'invalid dimensions or calibration');
  const groups=resolution?Math.ceil(faces/block):0;
  const baseBytes=76+8*(coarse+fine)+payload;
  const memory=24*(vertices*(1+terms)+faces*(1+resolution**2)+1);
  check(Number.isSafeInteger(maxDecodedBytes)&&memory<=maxDecodedBytes&&
    Math.max(coarse,fine)<=groups&&payload>=8&&payload<=memory+1024&&baseBytes<=total,'allocation limit');
  return {vertices,faces,terms,resolution,block,bits,coarse,fine,payload,step,background,baseBytes,total};
}

async function unpackFine(data,count,bits){
  const stride=Math.ceil(count/8),raw=await inflate(data,bits*stride);
  const q=new Int16Array(count);
  for(let k=0;k<bits;k++){
    const start=k*stride;
    if(count%8)check(!(raw[start+stride-1]&((1<<(8-count%8))-1)),'nonzero bit padding');
    for(let i=0;i<count;i++)q[i]|=((raw[start+(i>>>3)]>>>(7-(i&7)))&1)<<k;
  }
  for(let i=0;i<count;i++)q[i]=(q[i]>>>1)^-(q[i]&1);
  return q;
}

// Positions and vertex terms have the same precision as the Python reader.
// Residuals use compact row-major triangular support including the bilinear
// apron. Multiply a residual code by step to obtain the additive RGB value.
export async function openMSP(input,total,options={}){
  const data=bytes(input),h=mspHeader(data,total,options),dv=view(data);
  const {vertices,faces,terms,resolution:r,block,bits,coarse,fine,payload,step,baseBytes}=h;
  check(data.length===baseBytes&&dv.getUint32(72,true)===crc(data),'base length or checksum');
  const support=[];
  for(let y=0;y<r;y++)for(let x=0;x<r&&x+y<=r;x++)support.push(y*r+x);
  const stride=support.length*3;
  let end=baseBytes,coarseBytes=baseBytes;
  const seen=new Uint8Array(r?Math.ceil(faces/block):0);
  const directory=data.slice(76,baseBytes-payload),dir=view(directory);
  for(let i=0;i<coarse+fine;i++){
    const group=dir.getUint32(i*8,true),length=dir.getUint32(i*8+4,true),flag=i<coarse?1:2;
    check(group<seen.length&&!(seen[group]&flag)&&length&&
      length<=3*stride*Math.min(block,faces-group*block)+64,'invalid or duplicate packet');
    seen[group]|=flag;end+=length;
    if(i<coarse)coarseBytes=end;
  }
  check(end===total,'wrong total size');
  const start=baseBytes-payload,a=dv.getUint32(start,true),b=dv.getUint32(start+4,true);
  const pos=start+8,idx=pos+a,col=idx+b;
  check(a&&b>=2&&col<baseBytes&&data[idx]<=1,'invalid base sections');
  const [positions,indices,colors]=await Promise.all([
    unshuffle(data.subarray(pos,idx),Float64Array,vertices*3),
    unshuffle(data.subarray(idx+1,col),Uint32Array,faces*3),
    unshuffle(data.subarray(col),Int16Array,vertices*terms*3),
  ]);
  for(let i=0;i<positions.length;i++)check(Number.isFinite(positions[i]),'nonfinite position');
  for(let i=0;i<indices.length;i++){
    if(data[idx]&&i)indices[i]+=indices[i-1];
    check(indices[i]<vertices,'invalid vertex index');
  }
  const coefficients=Float64Array.from(colors,x=>x*step);
  // Use int32 for the +32768 coarse endpoint before adding signed fine bits.
  const residual=new Int32Array(faces*stride);
  let packet=0,offset=baseBytes,busy=false;
  return {
    header:{...h,coarseBytes},positions,indices,coefficients,residual,support,
    get bytesRead(){return offset;},get packet(){return packet;},
    get complete(){return offset===total;},
    get nextBytes(){return packet<coarse+fine?dir.getUint32(8*packet+4,true):0;},
    async append(chunk,{start=offset,onPacket,signal}={}){
      const src=bytes(chunk);
      check(!busy&&start===offset&&offset+src.length<=total,'out-of-order range');
      let planned=0;
      for(let i=packet;planned<src.length;i++){
        planned+=dir.getUint32(8*i+4,true);
        check(planned<=src.length,'range ends inside a packet');
      }
      busy=true;
      try{
        let p=0;
        while(p<src.length){
          signal?.throwIfAborted();
          const group=dir.getUint32(8*packet,true),length=dir.getUint32(8*packet+4,true);
          const first=group*block,count=Math.min(block,faces-first),samples=count*stride;
          const payload=src.subarray(p,p+length),isFine=packet>=coarse;
          const q=isFine?await unpackFine(payload,samples,bits):await unshuffle(payload,Int16Array,samples);
          signal?.throwIfAborted();
          if(!isFine)for(let j=0;j<samples;j++)check(Math.abs(q[j])<=(32768>>bits),'coarse overflow');
          const dst=first*stride,scale=isFine?1:1<<bits;
          for(let j=0;j<samples;j++)residual[dst+j]+=scale*q[j];
          p+=length;offset+=length;packet++;
          if(onPacket)await onPacket({group,first,count,isFine,bytesRead:offset});
        }
      }finally{busy=false;}
      return offset;
    },
  };
}
