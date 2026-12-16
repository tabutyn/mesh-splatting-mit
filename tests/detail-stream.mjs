import assert from 'node:assert/strict';
import {createHash, webcrypto} from 'node:crypto';
import {readDetailRange, expandBand, photoCodec} from '../web/detail-stream.mjs';

globalThis.crypto ??= webcrypto;
const hash=b=>createHash('sha256').update(b).digest('hex');
const data=Uint8Array.of(8,9,3,4,0,5,6,7,8,9);
const photo={width:6,height:12,resolution:4,codec:photoCodec,offset:105,bytes:5,
  sha256:hash(data.slice(5)),prefixBytes:2,prefixSha256:hash(data.slice(5,7))};
const requests=[{segment:{offset:100,bytes:4,sha256:hash(data.slice(0,4))}},{segment:photo}];
const group={start:100,end:110,requests};
function body(bytes){
  return new ReadableStream({start(c){c.enqueue(bytes);c.close();}});
}

// Deliberately withhold the remaining bytes until publication. Waiting for
// the entire range before either event would deadlock this test.
let transport;
const input=new ReadableStream({start(c){transport=c;}});
const events=[];
const job=readDetailRange(input,group,{
  onSegment:({bytes})=>{
    events.push([...new Uint8Array(bytes)]);
    if(events.length===1)transport.enqueue(data.slice(4,7));
  },
  onPrefix:({bytes})=>{
    events.push([...new Uint8Array(bytes)]);
    transport.enqueue(data.slice(7));transport.close();
  }
});
transport.enqueue(data.slice(0,4));
await job;
assert.deepEqual(events,[[8,9,3,4],[5,6],[5,6,7,8,9]]);
assert(!input.locked);
for(const broken of [data.slice(0,8),Uint8Array.of(...data,0)]){
  await assert.rejects(readDetailRange(body(broken),group),/length/);
}
const damaged=data.slice();
damaged[5]^=1;
const good=[],bad=[];
await readDetailRange(body(damaged),group,{
  onSegment:item=>good.push(item.request.segment.offset),
  onInvalid:req=>bad.push(req.segment.offset),
  onPrefix:()=>assert.fail('unverified photo')
});
assert.deepEqual([good,bad],[[100],[105]]);
const stop=new AbortController();
let cancelled=false;
const blocked=new ReadableStream({cancel(){cancelled=true;}});
const pending=readDetailRange(blocked,group,{signal:stop.signal});
stop.abort();
await assert.rejects(pending,{name:'AbortError'});
assert(cancelled&&!blocked.locked);

const expanded=new Uint8Array(6*12*4);
const compact=new Uint8Array(4*4*4);
for(let i=0;i<16;i++)compact.set([i,2,3,255],4*i);
expandBand(expanded,compact,photo,0,1);
assert.deepEqual([...expanded.slice(0,4)],[0,2,3,255]);
assert.deepEqual([...expanded.slice(140,144)],[15,2,3,255]);
assert(expanded.slice(144).every(x=>x===0));
