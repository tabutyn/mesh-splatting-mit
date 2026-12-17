import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {createHash} from 'node:crypto';
import {fetchGeometryPrefix,openDetail,readBase} from '../web/stream.mjs';
import {decodeValence,ValenceDecoder} from '../web/valence.mjs';
import {checkChartImage} from '../web/base-charts.mjs';

const [file,index,digest]=process.argv.slice(2);
const input=readFileSync(file), transfer=JSON.parse(readFileSync(index));
const sha=bytes=>createHash('sha256').update(new Uint8Array(bytes)).digest('hex');
const geometry=transfer.segments[1];
const offset=transfer.segments[0].bytes;
const packed=input.subarray(offset,offset+geometry.bytes);
const info=JSON.parse(input.subarray(8,offset));
const raw=decodeValence(packed,info);
assert.equal(sha(raw),digest);
const bad=Uint8Array.from(packed);
bad[bad.length-1]^=1;
assert.throws(()=>decodeValence(bad,info));
assert.throws(()=>decodeValence(packed.subarray(0,-1),info));
assert.throws(()=>decodeValence(Buffer.concat([packed,Buffer.alloc(1)]),info));
assert.throws(()=>decodeValence(packed,info,1));
const model=packed.subarray(0,geometry.blocks[0].bytes);
const sliced=new ValenceDecoder(info,model);
let byteOffset=model.length;
const denied=AbortSignal.abort();
for(const block of geometry.blocks.slice(1)){
  const bytes=packed.subarray(byteOffset,byteOffset+block.bytes);
  const before=sliced.offset;
  await assert.rejects(sliced.pushAsync(bytes,{signal:denied}),{name:'AbortError'});
  await assert.rejects(sliced.pushAsync(bytes,{timeSliceMs:0}),/time slice/);
  assert.equal(sliced.offset,before);
  await sliced.pushAsync(bytes,{timeSliceMs:.1});
  byteOffset+=block.bytes;
}
assert.equal(sha(sliced.finish()),digest);
assert.throws(()=>new ValenceDecoder(info,model).finish());
const first=packed.subarray(model.length,model.length+geometry.blocks[1].bytes);
const invalid=Uint8Array.from(first);
invalid[8]^=1;
assert.throws(()=>new ValenceDecoder(info,model).push(invalid),/checksum/);

function serve() {
  let pos=0,cancelled=false;
  return {
    stream:new ReadableStream({
      pull(controller) {
        if(pos===input.length){controller.close();return;}
        const part=input.subarray(pos,pos+Math.min(1021,1+pos%2039));
        pos+=part.length;
        controller.enqueue(part);
      },
      cancel(){cancelled=true;},
    },{highWaterMark:0}),
    read:()=>pos, cancelled:()=>cancelled,
  };
}
async function consume(meta,onGeometryBlock) {
  const got=[], server=serve();
  for await (const item of readBase(server.stream,meta,{onGeometryBlock})) {
    got.push(item.type);
    if(item.type==='header')assert.equal(item.header.vertices,info.vertices);
    if(item.type==='geometry')assert.equal(sha(item.source),digest);
    if(item.type==='page' && info.pages[item.page].codec) {
      const page=info.pages[item.page];
      assert.throws(()=>checkChartImage(item.bytes,{...page,width:page.width+4}));
    }
  }
  assert.deepEqual(got,['header','geometry',...info.pages.map(()=>'page')]);
}
const parts=[];
await consume(transfer,({kind,first,count,bytes})=>{
  assert.equal(bytes.length,count*(kind==='vertices'?6:12));
  assert.equal(first,parts.filter(x=>x.kind===kind).reduce((s,x)=>s+x.count,0));
  parts.push({kind,count,bytes});
});
assert.equal(sha(Buffer.concat(parts.map(x=>x.bytes))),digest);
const noBlocks=structuredClone(transfer);
delete noBlocks.segments[1].blocks;
await consume(noBlocks);
for(const mutate of [
  g=>g.blocks.reverse(),
  g=>g.blocks[1].sha256='0'.repeat(64),
  g=>g.blocks[1].bytes++,
  g=>g.sha256='1'.repeat(64),
]){
  const meta=structuredClone(transfer);
  mutate(meta.segments[1]);
  await assert.rejects(consume(meta));
}
const server=serve(), abort=new AbortController();
let seen=0;
await assert.rejects(async()=>{
  for await (const part of readBase(server.stream,transfer,{
    signal:abort.signal,onGeometryBlock(){seen++;abort.abort();}
  })) assert.equal(part.type,'header');
},e=>e.name==='AbortError');
assert.equal(seen,1);
assert.ok(server.cancelled());
assert.ok(server.read()<input.length);

// Direct upgrades must never request the parent atlases as a side effect.
const originalFetch=globalThis.fetch;
const end=offset+geometry.bytes;
const url='https://example.invalid/parent.mvm';
const prefix=input.subarray(0,end);
const range='bytes 0-'+(end-1)+'/'+input.length;
const reply=(data=prefix,headers={})=>new Response(data,{
  status:206,headers:{'Content-Range':range,...headers},
});
try {
  let calls=0;
  globalThis.fetch=async (path,init)=>{
    calls++;
    assert.equal(path,url);
    assert.equal(init.headers.Range,'bytes=0-'+(end-1));
    assert.equal(init.redirect,'error');
    return reply();
  };
  await assert.rejects(fetchGeometryPrefix(url,transfer,{signal:AbortSignal.abort()}),{name:'AbortError'});
  await assert.rejects(fetchGeometryPrefix(url,{...transfer,segments:[]}));
  assert.equal(calls,0);
  const {source,header}=await fetchGeometryPrefix(url,transfer);
  assert.equal(calls,1);
  assert.equal(sha(source),digest);
  assert.equal(header.triangles,info.triangles);
  const index={format:'MVD1',baseSha256:transfer.sha256,baseTriangles:header.triangles,tiles:[],bundles:[]};
  assert.throws(()=>openDetail(header,source,transfer,index,()=>{}),/does not match the base/);
  for (const invalid of [
    reply(prefix,{'Content-Range':range+'0'}),
    reply(prefix,{'Content-Encoding':'gzip'}),
    reply(prefix,{'Content-Length':String(end+1)}),
    reply(input.subarray(0,end-1)),reply(input.subarray(0,end+1)),
    new Response(null,{status:416}),
  ]) {
    globalThis.fetch=async()=>invalid;
    await assert.rejects(fetchGeometryPrefix(url,transfer));
  }
  const damaged=Uint8Array.from(prefix);
  damaged[end-1]^=1;
  globalThis.fetch=async()=>reply(damaged);
  await assert.rejects(fetchGeometryPrefix(url,transfer),/Corrupt segment/);
  const ignored=serve();
  globalThis.fetch=async()=>new Response(ignored.stream);
  assert.equal(sha((await fetchGeometryPrefix(url,transfer)).source),digest);
  assert.ok(ignored.cancelled() && ignored.read()<input.length);
} finally {
  globalThis.fetch=originalFetch;
}
