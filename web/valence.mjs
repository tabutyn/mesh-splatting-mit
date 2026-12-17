// Reversible MVM3 decoder. Each geometry block uses the same immutable
// model, with fresh predictor state and a checksum of its decoded bytes.
const BLOCK=65536, LOW=1<<23, TOTAL=4096, FIRST=200, CONTEXTS=FIRST+288;
const check=(ok,why)=>{ if(!ok) throw new Error('Valence geometry: '+why); };
const view=bytes=>new DataView(bytes.buffer,bytes.byteOffset,bytes.byteLength);
const crcTable=Uint32Array.from({length:256},(_,x)=>{
  for(let i=0;i<8;i++)x=(x>>>1)^((x&1)?0xedb88320:0);
  return x;
});
function crc32(bytes){
  let x=-1;
  for(let i=0;i<bytes.length;i++)x=(x>>>8)^crcTable[(x^bytes[i])&255];
  return (~x)>>>0;
}

function modelSize(data) {
  check(data.byteLength>=8 && data.getUint32(0)===0x564c4231,'invalid model');
  const n=data.getUint32(4,true);
  check(n>=6 && n<=1048576,'invalid model length');
  return n+8;
}

function parseModel(bytes) {
  const data=view(bytes);
  check(modelSize(data)===bytes.length && bytes[8]<8 && bytes[9]<3 &&
    bytes[10]<2 && bytes[11]<3,'invalid predictor flags');
  let pos=12;
  function byte(){check(pos<bytes.length,'truncated model');return bytes[pos++];}
  function word(){return byte()+256*byte();}
  const axes=[];
  if(bytes[8]&1)for(let j=0;j<3;j++){
    const n=word();
    check(n<=65534 && bytes.length-pos>=n*2,'invalid dictionary size');
    const values=new Uint16Array(n+2);
    for(let i=1;i<=n;i++){
      values[i]=word();
      check(values[i]>values[i-1] && values[i]!==65535,'unsorted dictionary');
    }
    values[n+1]=65535;
    axes.push(values);
  }
  return {axes,dependent:!!(bytes[8]&2),order:bytes[9],history:bytes[10],valence:bytes[11],
    ...readTables(bytes.subarray(pos),CONTEXTS+((bytes[8]&4)?224:0))};
}

function readTables(bytes,contexts) {
  let pos=0;
  function byte(){check(pos<bytes.length,'truncated model');return bytes[pos++];}
  function word(){return byte()+256*byte();}
  const freq=new Uint16Array(contexts*256), base=new Uint16Array(freq.length);
  const lookup=new Uint8Array(contexts*TOTAL);
  const present=new Uint8Array(contexts);
  let previous=-1;
  for(let rows=word();rows>0;rows--){
    const c=word(),n=byte();
    check(c>previous && c<contexts,'invalid model context');
    present[c]=1;
    previous=c;
    let offset=0,last=-1;
    for(let i=0;i<=n;i++){
      const s=byte();
      check(s>last,'invalid symbol order');
      last=s;
      let weight=TOTAL-offset;
      if(i<n){
        weight=byte();
        if(weight>=128){
          const high=byte();
          check(high,'invalid weight');
          weight=(weight&127)+high*128;
        }
        check(weight>0 && weight+offset<TOTAL,'invalid distribution');
      }
      const k=c*256+s;
      freq[k]=weight;
      base[k]=offset;
      lookup.fill(s,c*TOTAL+offset,c*TOTAL+offset+weight);
      offset+=weight;
    }
  }
  check(pos===bytes.length,'trailing model data');
  return {freq,base,lookup,present};
}

class Reader {
  constructor(model,record,length,start=12) {
    this.model=model;
    this.raw=record;
    this.state=view(record).getUint32(start,true);
    check(this.state>=LOW && this.state<LOW*256,'invalid entropy state');
    this.pos=start+4;
    this.end=start+length;
    this.next=this.end;
    this.count=0;
    this.tail=0;
  }
  symbol(c) {
    const {freq,base,lookup}=this.model;
    const slot=this.state&4095;
    const s=lookup[c*TOTAL+slot], k=c*256+s;
    if(!freq[k])throw new Error('Missing entropy context');
    let x=freq[k]*(this.state>>>12)+slot-base[k];
    while(x<LOW) {
      if(this.pos>=this.end)throw new Error('Truncated entropy block');
      x=x*256+this.raw[this.pos++];
    }
    this.state=x;
    return s;
  }
  bits(n) {
    if(n>24)return this.bits(16)+65536*this.bits(n-16);
    while(this.count<n){
      if(this.next>=this.raw.length)throw new Error('Truncated residual bits');
      this.tail|=this.raw[this.next++]<<this.count;
      this.count+=8;
    }
    const v=this.tail&((1<<n)-1);
    this.tail>>>=n;
    this.count-=n;
    return v;
  }
  finish(nbits) {
    check(this.state===LOW && this.pos===this.end && this.next===this.raw.length &&
      (this.next-this.end)*8-this.count===nbits && !this.tail,'unused bits or symbols');
  }
}

/** A cooperative decoder may need to yield even within one large block.
 * Give the browser a paint opportunity on a visible window. */
export function decoderClock(timeSliceMs,signal) {
  if(timeSliceMs===undefined)return null;
  check(Number.isFinite(timeSliceMs)&&timeSliceMs>0,'invalid time slice');
  let since=performance.now();
  return function pause(){
    signal?.throwIfAborted();
    if(performance.now()-since<timeSliceMs)return;
    return new Promise((resolve,reject)=>{
      const paint=globalThis.document?.visibilityState==='visible'&&globalThis.requestAnimationFrame;
      const abort=()=>{
        if(paint)cancelAnimationFrame(handle);else clearTimeout(handle);
        reject(signal.reason);
      };
      const resume=()=>{
        signal?.removeEventListener('abort',abort);
        since=performance.now();
        resolve();
      };
      const handle=paint?requestAnimationFrame(resume):setTimeout(resume,0);
      signal?.addEventListener('abort',abort,{once:true});
    });
  };
}

/** MVH1 reuses the byte model with a short history of local fan ordinals. */
export async function decodeFan(bytes,size,pause) {
  const data=view(bytes);
  check(bytes.length>=15 && data.getUint32(0)===0x46414e31 &&
    Number.isSafeInteger(size) && size>=1 && size<=512*1024**2,'invalid fan header');
  const mask=bytes[4],start=11+data.getUint16(5,true);
  check((mask===0 || mask===15) && start+4<=bytes.length,'invalid fan payload');
  const model=readTables(bytes.subarray(11,start),mask+1);
  const reader=new Reader(model,bytes,bytes.length-start,start);
  const result=new Uint8Array(size);
  let ctx=0;
  for(let i=0;i<size;i++){
    if(pause && (i&16383)===0)await pause();
    const value=reader.symbol(ctx);
    result[i]=value;
    ctx=Math.min(value,mask);
  }
  reader.finish(0);
  check(crc32(result)===data.getUint32(7,true),'incorrect fan checksum');
  return result;
}

function positions(out,start,n,reader,basis,begin,cursor) {
  const {axes}=reader.model, {prev,activity}=cursor;
  let mask=cursor.mask;
  for(let i=start;i<n;i++) {
    const before=mask;
    const parent=basis?.inherited[begin+i];
    if(parent){
      mask=0;
      for(let j=0;j<3;j++){
        const v=basis.points.getUint16((parent-1)*6+2*j,true);
        let rank=v;
        if(axes.length){
          const axis=axes[j];
          let lo=0,hi=axis.length;
          while(hi-lo>1){
            const mid=(lo+hi)>>>1;
            if(axis[mid]<=v)lo=mid;else hi=mid;
          }
          rank=lo;
          if(axis[rank]!==v)mask|=1<<j;
        }
        const d=((rank-prev[j]+32768)&65535)-32768;
        prev[j]=rank;
        activity[j]=Math.min(3,Math.abs(d));
        out.setUint16(i*6+j*2,v,true);
      }
      continue;
    }
    if(axes.length){
      mask=reader.symbol(before);
      if(mask>7)throw new Error('Invalid coordinate mask');
    }
    for(let j=0;j<3;j++) {
      const token=reader.symbol(8+64*j+(axes.length?before*8+mask:activity[j]));
      const b=token>>>4;
      const code=((16+(token&15))<<b)+reader.bits(b)-16;
      if(code>65535)throw new Error('Invalid coordinate residual');
      const d=(code>>>1)^-(code&1), rank=(prev[j]+d)&65535;
      prev[j]=rank;
      activity[j]=Math.min(3,Math.abs(d));
      let v=rank;
      if(axes.length){
        const axis=axes[j];
        if(rank>=axis.length)throw new Error('Invalid coordinate rank');
        v=axis[rank];
        if(mask&(1<<j)){
          const gap=axis[rank+1]-v-1;
          if(!(gap>0))throw new Error('Invalid coordinate gap');
          const width=31-Math.clz32(gap),cut=(2<<width)-gap;
          const r=reader.bits(width);
          v+=1+(r<cut?r:2*r+reader.bits(1)-cut);
        }
      }
      out.setUint16(i*6+j*2,v,true);
    }
  }
  cursor.mask=mask;
}

// The extra slot represents a cache miss. Stale entries are never used
// after a reset or a collision, even for large, disconnected meshes.
const EMPTY=65536;
function halfEdge(edges,side,opposite,neighbor){
  if(edges[opposite]===neighbor){
    edges[opposite]=edges[opposite+1];edges[opposite+1]=-1;
  }else if(edges[opposite+1]===neighbor)edges[opposite+1]=-1;
  else{
    edges[side+1]=edges[side];edges[side]=neighbor;
  }
}

class Fan {
  constructor() {
    this.tags=new Int32Array(EMPTY);
    this.degree=new Uint8Array(EMPTY+1);
    this.next=new Int32Array(EMPTY+1);
    this.back=new Int32Array(EMPTY+1);
    this.prior=new Int32Array(EMPTY+1);
    this.next[EMPTY]=this.back[EMPTY]=this.prior[EMPTY]=-1;
  }
  decode(out,start,n,reader,vertices,cursor) {
    const {order,history,valence}=reader.model;
    const {tags,degree,next,back,prior}=this;
    const open=valence===2;
    if(open && !this.edges)this.edges=new Int32Array(4*(EMPTY+1)).fill(-1);
    const edges=this.edges;
    if(!start)tags.fill(-1);
    const {recent,prev}=cursor,face=[0,0,0];
    let {front,tip,head,older}=cursor;
    for(let i=start;i<n;i++){
      const lo=Math.min(prev[0],prev[1],prev[2])+1,hi=Math.max(prev[0],prev[1],prev[2])+1;
      let group=0;
      for(let j=0;j<3;j++){
        const last=j?face[j-1]:prev[2],a=j?face[0]:prev[0];
        const key=last>=0 && tags[last&65535]===last?last&65535:EMPTY;
        const first=a>=0 && tags[a&65535]===a?a&65535:EMPTY;
        let ctx=8*j+group;
        if(valence){
          if(!j){
            const v=prev[1],mid=v>=0 && tags[v&65535]===v?v&65535:EMPTY;
            ctx=16*Math.min(3,degree[first])+4*Math.min(3,degree[mid])+Math.min(3,degree[key]);
          }else{
            let contextKey=key;
            if(open && j===1){
              const v=prev[2];
              contextKey=v>=0 && tags[v&65535]===v?v&65535:EMPTY;
            }
            ctx=96*j+24*Math.min(3,degree[first])+8*(degree[contextKey]>>1)+group;
          }
        }
        const s=reader.symbol(FIRST+ctx);
        let v;
        if(s<32){
          if(s<3)v=prev[s];
          else if(open && s<5)v=edges[key*4+s-3];
          else if(open && s<7)v=edges[first*4+s-3];
          else if(open && s===7)v=edges[key*4+2];
          else if(s===3)v=back[key];
          else if(s===4 && j===2)v=next[first];
          else if(s===5)v=next[key];
          else if(s===6 && j===2)v=back[first];
          else if(s===7)v=prior[key];
          else if(s>=8 && s<24 && history)v=recent[(head-1-(s-8))&15];
          else if(open && history && s>=24){
            if(s===24)v=back[key];
            else if(s===25)v=next[key];
            else if(s===26)v=next[first];
            else if(s===27)v=prior[key];
            else if(s===28)v=edges[key*4+3];
            else if(s===29)v=edges[first*4];
            else{
              const x=prev[1],mid=x>=0 && tags[x&65535]===x?x&65535:EMPTY;
              v=edges[mid*4+(s===30?0:2)];
            }
          }
          else throw new Error('Reserved connectivity reference');
          group=s<3?5:s<8?6:7;
        }else{
          const p=(s>>>5)-1,b=s&31;
          if((p>5 && !open) || b>30)throw new Error('Invalid connectivity predictor');
          const prediction=p===0?front:p===1?last+1:p===2?lo:p===3?hi:p===4?prev[j]+1:p===5?tip+1:older+1;
          // If this predictor/width has a model, decode the low parity
          // bit and up to six leading bits together. Only the middle is raw.
          const row=CONTEXTS+s-32;
          let suffix;
          if(b && reader.model.present[row]){
            const category=reader.symbol(row);
            if(category>=2**Math.min(7,b))throw new Error('Invalid residual prefix');
            const remain=Math.max(0,b-7);
            suffix=(category&1)+2*reader.bits(remain)+(category>>>1)*2**(remain+1);
          }else suffix=reader.bits(b);
          const z=2**b+suffix-1;
          v=prediction+((z>>>1)^-(z&1));
          if(p)tip=v;
          group=s===32?0:s<=34?1:s<64?2:s<96?3:4;
        }
        if(v<0 || v>=vertices)throw new Error('Invalid triangle vertex');
        out.setUint32(i*12+((j+order)%3)*4,v,true);
        face[j]=v;
        if(v+64<front)older=Math.max(older,v);
        front=Math.max(front,v+1);
      }
      if(face[0]===face[1] || face[1]===face[2] || face[0]===face[2])
        throw new Error('Repeated triangle vertex');
      for(let j=0;j<3;j++){
        const v=face[j],key=v&65535;
        if(open){
          const k=key*4;
          if(tags[key]!==v)edges[k]=edges[k+1]=edges[k+2]=edges[k+3]=-1;
          halfEdge(edges,k,k+2,face[(j+2)%3]);
          halfEdge(edges,k+2,k,face[(j+1)%3]);
        }
        degree[key]=tags[key]===v?Math.min(4,degree[key]+1):1;
        tags[key]=v;
        next[key]=face[(j+1)%3];
        back[key]=face[(j+2)%3];
        prior[key]=prev[j];
        prev[j]=v;
        recent[head]=v;
        head=(head+1)&15;
      }
    }
    Object.assign(cursor,{front,tip,head,older});
  }
}

function blockSize(data,expected){
  check(data.byteLength>=12,'missing block header');
  const len=data.getUint32(0,true), nbits=data.getUint32(4,true);
  const size=len?len+Math.ceil(nbits/8):expected;
  check((len?len>=4 && size<expected:!nbits) && 12+size<=data.byteLength,'invalid block length');
  return 12+size;
}

/** Consume one authenticated model followed by independently framed blocks.
 * The returned buffer retains the original MVM1 little-endian layout. */
export class ValenceDecoder {
  constructor(header,model,maxGeometryBytes=128*1024**2,basis) {
    const {vertices,triangles}=header, size=vertices*6+triangles*12;
    check([vertices,triangles].every(v=>Number.isSafeInteger(v) && v>0 && v<2**29) &&
      Number.isSafeInteger(maxGeometryBytes) && size<=maxGeometryBytes &&
      maxGeometryBytes<=512*1024**2,'invalid counts');
    this.model=parseModel(model);
    const info=header.inheritance;
    check(this.model.dependent===!!basis && !!basis===(info!==undefined),'missing or unexpected parent');
    if(basis){
      check(info?.parentSha256===basis.parentSha256 && info.linksSha256===basis.linksSha256 &&
        basis.n===vertices && basis.f===triangles && basis.inherited?.length===vertices &&
        basis.min.every((v,i)=>v===header.min[i] && basis.extent[i]===header.extent[i]),
        'incorrect parent binding');
      this.basis=basis;
    }
    this.vertices=vertices;
    this.output=new Uint8Array(size);
    this.offset=0;
    this.fan=new Fan();
  }
  get nextBytes(){
    const boundary=this.vertices*6;
    return this.offset<boundary?Math.min(BLOCK*6,boundary-this.offset)
      :Math.min(BLOCK*12,this.output.length-this.offset);
  }
  *#steps(record,step) {
    const size=this.nextBytes, data=view(record);
    check(size && blockSize(data,size)===record.length,'unexpected block');
    const target=this.output.subarray(this.offset,this.offset+size);
    const xyz=this.offset<this.vertices*6;
    const out=view(target), len=data.getUint32(0,true);
    if(len) {
      const reader=new Reader(this.model,record,len);
      const count=size/(xyz?6:12);
      const cursor=xyz?{prev:[0,0,0],activity:[0,0,0],mask:0}:
        {prev:[-1,-1,-1],recent:new Int32Array(16).fill(-1),front:0,tip:0,head:0,older:0};
      for(let i=0;i<count;i+=step){
        const end=Math.min(count,i+step);
        if(xyz)positions(out,i,end,reader,this.basis,this.offset/6,cursor);
        else this.fan.decode(out,i,end,reader,this.vertices,cursor);
        if(end<count)yield;
      }
      reader.finish(data.getUint32(4,true));
    }else{
      target.set(record.subarray(12));
      if(!xyz)for(let i=0;i<size;i+=12){
        const a=out.getUint32(i,true),b=out.getUint32(i+4,true),c=out.getUint32(i+8,true);
        check(Math.max(a,b,c)<this.vertices && a!==b && b!==c && a!==c,'invalid triangle');
      }
    }
    check(crc32(target)===data.getUint32(8,true),'decoded checksum mismatch');
    this.offset+=size;
  }
  push(record) {
    check(!this.busy,'concurrent block decode');
    this.#steps(record,BLOCK).next();
  }
  /** Cooperative fallback for hosts unable to start a decoder worker.
   * No block is committed or reported until entropy and CRC checks pass. */
  async pushAsync(record,{signal,timeSliceMs=3}={}) {
    check(!this.busy,'concurrent block decode');
    const pause=decoderClock(timeSliceMs,signal);
    signal?.throwIfAborted();
    this.busy=true;
    try{
      for(const _ of this.#steps(record,1024)){
        const wait=pause();
        if(wait)await wait;
        signal?.throwIfAborted();
      }
    }finally{this.busy=false;}
  }
  finish(){
    check(!this.busy&&!this.nextBytes,'incomplete geometry');
    return this.output.buffer;
  }
}

export function decodeValence(bytes,header,maxGeometryBytes,basis) {
  let offset=modelSize(view(bytes));
  check(offset<=bytes.length,'truncated model');
  const decoder=new ValenceDecoder(header,bytes.subarray(0,offset),maxGeometryBytes,basis);
  while(decoder.nextBytes) {
    const n=blockSize(view(bytes.subarray(offset)),decoder.nextBytes);
    decoder.push(bytes.subarray(offset,offset+n));
    offset+=n;
  }
  check(offset===bytes.length,'trailing data');
  return decoder.finish();
}
