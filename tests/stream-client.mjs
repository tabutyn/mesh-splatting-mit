// Cross-check the browser library with data produced by Python, without a server.
import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import {createHash} from 'node:crypto';
import {join} from 'node:path';
import {readBase, readIndex, openDetail, httpsRanges} from '../web/stream.mjs';
import {parsePatch,refinePatch} from '../web/multiview-refinement-codec.mjs';
import {gpuPatchInfo,gpuTransfers,pullCorner} from '../web/multiview-gpu.mjs';

const dir = process.argv[2];
const expected = JSON.parse(await readFile(join(dir,'expected.json'),'utf8'));
const bytes = await readFile(join(dir,'scene.mvm'));
const sha = buffer => createHash('sha256').update(new Uint8Array(buffer)).digest('hex');

async function bounded(task) {
  let timer;
  const timeout=new Promise((_,reject)=>{
    timer=setTimeout(()=>reject(new Error('Operation stalled')),1500);
  });
  try {return await Promise.race([task,timeout]);}
  finally {clearTimeout(timer);}
}

function split(bytes, chunk=67) {
  let offset=0;
  return new ReadableStream({
    pull(controller) {
      if(offset>=bytes.length) return controller.close();
      controller.enqueue(bytes.subarray(offset,offset+chunk));
      offset+=chunk;
    },
  });
}
async function base(input, chunk) {
  const pages=[];
  let source,header;
  for await(const item of readBase(split(input,chunk),expected.transfer)) {
    if(item.type==='header') header=item.header;
    if(item.type==='geometry') source=item.source;
    if(item.type==='page') pages.push(sha(item.bytes));
  }
  assert.deepEqual(pages,expected.transfer.segments.slice(2).map(p=>p.sha256));
  assert.equal(sha(source),expected.indexed);
  return {header,source};
}
async function consume(body,meta,options) {
  for await (const item of readBase(body,meta,options)) assert(item.type);
}
const {header,source}=await base(bytes,expected.chunk);
await assert.rejects(base(bytes.subarray(0,-1),8192),/Truncated/);
await assert.rejects(base(Buffer.concat([bytes,Buffer.from([0])]),8192),/Trailing/);
const broken=Buffer.from(bytes);
broken[broken.length-1]^=1;
await assert.rejects(base(broken,8192),/Corrupt/);
// Empty chunks can occur at the beginning or end of a valid byte stream.
await consume(new ReadableStream({start(c) {
  c.enqueue(new Uint8Array()); c.enqueue(bytes); c.enqueue(new Uint8Array()); c.close();
}}),expected.transfer);
await assert.rejects(consume(split(bytes),expected.transfer,{maxPagePixels:1}),/page layout/);
await assert.rejects(consume(split(bytes),expected.transfer,{maxGeometryBytes:16}),/segment|geometry/);
// Even an authenticated but incorrectly indexed image is not safe to upload.
const damaged=Buffer.from(bytes), meta=structuredClone(expected.transfer);
const pageAt=meta.segments[0].bytes+meta.segments[1].bytes;
damaged.fill(0,pageAt,pageAt+12);
meta.segments[2].sha256=sha(damaged.subarray(pageAt,pageAt+meta.segments[2].bytes));
meta.sha256=sha(damaged);
await assert.rejects(consume(split(damaged),meta),/WebP/);
const badGzip=Buffer.from(bytes), gzipMeta=structuredClone(expected.transfer);
badGzip[pageAt-1]^=1;
gzipMeta.segments[1].sha256=sha(badGzip.subarray(gzipMeta.segments[0].bytes,pageAt));
gzipMeta.sha256=sha(badGzip);
await assert.rejects(consume(split(badGzip),gzipMeta),/gzip/);

// An abort must work during a body read or a pause after a yield, even if
// the source's cancel method never resolves.
for(const phase of ['early','abort','paused','index','invalid']) {
  const stop=new AbortController();
  let cancelled=0;
  const body=new ReadableStream({
    start(c){if(phase==='early'||phase==='paused')c.enqueue(bytes);},
    cancel(){cancelled++;return new Promise(()=>{});},
  });
  const options={signal:stop.signal};
  if(phase==='early'||phase==='paused') {
    const it=readBase(body,expected.transfer,options);
    assert.equal((await it.next()).value.type,'header');
    if(phase==='early')await bounded(it.return());
    else {
      stop.abort();
      assert.equal(body.locked,false);
      await assert.rejects(bounded(it.next()),{name:'AbortError'});
    }
  } else if(phase==='invalid'){
    await assert.rejects(bounded(consume(body,null)),/descriptor/);
  } else {
    const job=phase==='index'?readIndex(body,expected.manifest,options):
      readBase(body,expected.transfer,options).next();
    await Promise.resolve();
    stop.abort();
    await assert.rejects(bounded(job),{name:'AbortError'});
  }
  assert.equal(body.locked,false);
  assert.equal(cancelled,1);
}

const raw=await readFile(join(dir,'manifest.json'));
const index=await readIndex(split(raw),expected.manifest);
assert.equal(index.baseSha256,sha(bytes));
await assert.rejects(readIndex(split(raw),{...expected.manifest,sha256:'0'.repeat(64)}),/Corrupt/);
const calls=[];
let corrupt=false;
const read=async(name,start,count,total)=>{
  calls.push([name,start,count]);
  const file=await readFile(join(dir,name));
  assert.equal(file.length,total);
  const part=file.subarray(start,start+count);
  if(corrupt) part[0]^=1;
  return part;
};
const open=idx=>openDetail(header,source,expected.transfer,idx,read);
assert.throws(()=>open({...index,baseSha256:'0'.repeat(64)}),/does not match/);
assert.throws(()=>openDetail(header,source.slice(0),expected.transfer,index,read),/does not match/);
const partial=readBase(split(bytes,4096),expected.transfer);
const earlyHeader=(await partial.next()).value.header;
const earlyGeometry=(await partial.next()).value.source;
assert.throws(()=>openDetail(earlyHeader,earlyGeometry,expected.transfer,index,read),/does not match/);
await partial.return();
for(const change of [
  m=>m.tiles.pop(),
  m=>m.tiles[expected.id].levels[0].guardedEdges=1e8,
  m=>m.tiles[expected.id].levels[0].texture.width=0,
  m=>m.tiles[expected.id].levels[0].texture.bundle=0,
  m=>m.tiles[expected.id].levels[0].offset++,
  m=>m.bundles[0].url='../geometry.bin',
  m=>m.bundles[0].bytes++,
]) {
  const other=structuredClone(index);
  change(other);
  assert.throws(()=>open(other));
}
assert.equal(calls.length,0);
const client=open(index);
const progress=client.refinements(expected.id);
assert.equal(calls.length,0);
for(const item of expected.levels) {
  const {value:patch,done}=await progress.next();
  assert(!done);
  assert.equal(calls.length,patch.level);
  assert.equal(sha(patch.position.buffer),item.normalized);
  assert(!('parentDelta' in patch));
  assert.equal(sha(patch.parents.buffer),item.parents);
  assert.equal(sha(patch.uv.buffer),item.uv);
  assert.equal(sha(patch.detailUv.buffer),item.detail);
  assert.equal(patch.fallbackUv ? sha(patch.fallbackUv.buffer) : null,item.fallback);
}
assert((await progress.next()).done);
const beforeMorph=calls.length;
for await(const patch of client.refinements(expected.id,{morph:true})) {
  const bytes=await readFile(join(dir,'parent-'+patch.level+'.f32'));
  const coarse=new DataView(bytes.buffer,bytes.byteOffset,bytes.byteLength);
  assert.equal(sha(patch.position.buffer),expected.levels[patch.level-1].normalized);
  assert(patch.parentDelta instanceof Int16Array);
  assert.equal(patch.parentDelta.length,patch.position.length);
  assert.equal(patch.parentScale.length,3);
  const moved=index.tiles[expected.id].levels[patch.level-1].movedEdges;
  assert.equal(patch.parentDelta.some(Boolean),moved>0);
  for(let i=0;i<patch.position.length;i++){
    const scale=patch.parentScale[i%3];
    const parent=patch.position[i]+scale*patch.parentDelta[i]/32767;
    assert(Math.abs(parent-coarse.getFloat32(4*i,true))<=scale/65534+2e-7);
  }
}
assert.equal(calls.length-beforeMorph,2);
// In the worker path only compact topology, parent coordinates and nonzero
// offsets cross the message boundary. Verify every emitted corner against
// the independent Python surface and both of its UV layouts.
const pulled=client.refinements(expected.id,{gpu:true});
const expanded=client.refinements(expected.id);
let previous=null;
for (const item of expected.levels) {
  const next=(await pulled.next()).value;
  const data=structuredClone(next,{transfer:gpuTransfers(next)});
  assert.equal(next.pull.byteLength,0);
  assert.equal(next.parents.byteLength,0);
  const reference=(await expanded.next()).value;
  assert(!('position' in data) && !('parentDelta' in data) && !('uv' in data));
  const info=gpuPatchInfo(data);
  const spec=index.tiles[expected.id].levels[data.level-1];
  assert.equal(info.triangles,spec.triangles);
  assert.equal(info.moved,spec.movedEdges);
  assert.equal(sha(data.parents.buffer),item.parents);
  assert(info.bytes<reference.position.byteLength+reference.uv.byteLength);
  const bytes=await readFile(join(dir,'parent-'+data.level+'.f32'));
  const coarse=new DataView(bytes.buffer,bytes.byteOffset,bytes.byteLength);
  const current=new Map();
  for (let k=0;k<3*info.triangles;k++) {
    const a=pullCorner(data,k,0), b=pullCorner(data,k,1), mid=pullCorner(data,k,.5);
    assert.equal(data.parents[b.chart],b.parent);
    assert.equal(b.bary.reduce((x,y)=>x+y),1);
    assert(b.bary.every(x=>x>=0 && x<=1));
    if (previous?.has(a.id)) assert.deepEqual(previous.get(a.id),a.position);
    if (a.id<info.vertices) assert.deepEqual(a.position,b.position);
    if (current.has(b.id)) assert.deepEqual(current.get(b.id),b.position);
    current.set(b.id,b.position);
    for (let d=0;d<3;d++) {
      const q=3*k+d;
      assert(Math.abs(a.position[d]-coarse.getFloat32(4*q,true))<=2e-7);
      assert(Math.abs(b.position[d]-reference.position[q])<=2e-7);
      assert(Math.abs(mid.position[d]-(a.position[d]+b.position[d])*.5)<=2e-7);
    }
    for (const [layout,uv,chart,base] of [
      [header.pages[data.page],reference.uv,b.parent,true],
      [spec.texture,reference.detailUv,b.chart,false],
    ]) {
      const pitch=layout.resolution+2,columns=layout.width/pitch;
      const origin=[chart%columns, Math.floor(chart/columns)];
      for (let d=0;d<2;d++) {
        const texel=origin[d]*pitch+1.5+b.bary[d+1]*(layout.resolution-1);
        const scale=base?65535/(d?layout.height:layout.width):4;
        assert.equal(Math.round(texel*scale),uv[2*k+d]);
      }
    }
  }
  previous=current;
}
assert((await pulled.next()).done && (await expanded.next()).done);
// L1 must remain canonical even when a worker closes over the compact
// preference. L2 is free to elide strictly linear interior edges only.
const captured=client.refinements(expected.id,{gpu:true,gpuCompact:true});
const marked=new Set();
for(const item of expected.levels) {
  const part=(await captured.next()).value;
  const data=structuredClone(part,{transfer:gpuTransfers(part)});
  assert.equal(part.info.byteLength,0);
  const info=gpuPatchInfo(data),spec=index.tiles[expected.id].levels[data.level-1];
  assert.equal(info.sourceTriangles,spec.triangles);
  assert.equal(info.sourceEdges,spec.edges);
  assert.equal(info.moved,spec.movedEdges);
  assert.equal(sha(data.parents.buffer),item.parents);
  assert.equal(info.compact,info.level===2);
  assert.equal(info.triangles+2*info.omittedEdges,spec.triangles);
  const current=new Set();
  for(let k=0;k<3*info.triangles;k++) {
    const c=pullCorner(data,k);
    assert.equal(c.parent,data.parents[c.chart]);
    if(c.id<info.vertices)assert.equal(c.displaced,marked.has(c.id));
    else if(c.displaced)current.add(c.id);
  }
  assert.equal(current.size,spec.movedEdges);
  for(const id of current)marked.add(id);
}
assert((await captured.next()).done);
const published=[];
await client.streamTile(expected.id,{
  open:async (...args)=>split(await read(...args),37),
  onLevel:({level})=>published.push(level),
  onPhoto:({bytes,layout,level,prefix})=>{
    assert.equal(prefix,false);
    assert.equal(sha(new Uint8Array(bytes)),layout.sha256);
    published.push('photo'+level);
  }
});
assert.deepEqual(published,[1,2,'photo2']);
assert.equal(await client.photo(expected.id,0),null);
for(const level of [1,2]) {
  const atlas=await client.photo(expected.id,level);
  const spec=index.tiles[expected.id].levels[level-1].texture;
  assert.equal(sha(atlas.bytes),spec.sha256);
  for(const field of ['width','height','resolution'])assert.equal(atlas[field],spec[field]);
}
const wrongImage=structuredClone(index);
for(const level of wrongImage.tiles[expected.id].levels) {
  level.texture.width+=level.texture.resolution+2;
}
await assert.rejects(open(wrongImage).photo(expected.id,1),/WebP/);
const wrongBounds=structuredClone(index);
wrongBounds.tiles[expected.id].bounds=[0,0,0,0,0,0];
await assert.rejects(open(wrongBounds).refinements(expected.id).next(),/bounds/);
const wrongCount=structuredClone(index);
const firstRecord=wrongCount.tiles[expected.id].levels[0];
firstRecord.movedEdges=firstRecord.movedEdges ? firstRecord.movedEdges-1 : 1;
await assert.rejects(open(wrongCount).refinements(expected.id).next(),/count|residual/);
const stalled=openDetail(header,source,expected.transfer,index,()=>new Promise(()=>{}));
const interrupted=new AbortController();
const stalledTile=stalled.streamTile(expected.id,{
  signal:interrupted.signal, open:()=>new Promise(()=>{}), onLevel:()=>assert.fail('aborted')
});
interrupted.abort();
await assert.rejects(bounded(stalledTile),{name:'AbortError'});
const cancelRange=new AbortController();
const range=stalled.refinements(expected.id,{signal:cancelRange.signal}).next();
cancelRange.abort();
await assert.rejects(bounded(range),{name:'AbortError'});

const thin=expected.unsafe;
let thinHeader,thinSource;
for await (const item of readBase(split(await readFile(join(dir,'thin.mvm'))),thin.transfer)) {
  if(item.type==='header')thinHeader=item.header;
  if(item.type==='geometry')thinSource=item.source;
}
const unsafe=openDetail(thinHeader,thinSource,thin.transfer,thin.index,read);
await assert.rejects(unsafe.refinements(0).next(),/inverted child/);
await assert.rejects(unsafe.refinements(0,{gpu:true}).next(),/inverted child/);
await assert.rejects(unsafe.refinements(0,{gpu:true,gpuCompact:true}).next(),/inverted child/);
assert.throws(()=>refinePatch({
  xyz:new Float64Array([0,0,0,1,0,0,.5,0,0,0,1,0]),
  corners:new Uint32Array([0,1,2,1,0,3]), charts:new Uint32Array([0,1]),
  bary:new Uint8Array([0,4,32,0,4,32]),
},new Int8Array([1]),.001,4),/unusable/);

// Cover the two optional integer codings independently of the encoder's
// choice of the smallest compressed representation on a particular host.
const sparseTile={id:1,baseTriangles:8,levels:[
  {triangles:28,edges:10,movedEdges:1,indices:'runs',coding:'gaps'},
]};
const sparse=Buffer.alloc(32);
sparse.write('MVD1');
[1,1,8,10,2].forEach((n,i)=>sparse.writeUInt32LE(n,4+4*i));
sparse.set([2,7,1,0,0,0,4,255],24);
const sparseResult=parsePatch(sparse,sparseTile,1,10);
assert.deepEqual([...sparseResult.faces],[2,3,4,5,6,7,8,9]);
assert.deepEqual([...sparseResult.residuals],[0,0,0,0,-1,0,0,0,0,0]);
sparse[30]=10;
assert.throws(()=>parsePatch(sparse,sparseTile,1,10),/ordinal/);
const stop=new AbortController();
const pending=client.refinements(expected.id,{signal:stop.signal});
await pending.next();
const before=calls.length;
stop.abort();
await assert.rejects(pending.next(),{name:'AbortError'});
assert.equal(calls.length,before);
corrupt=true;
await assert.rejects(client.refinements(expected.id).next(),/Corrupt/);
assert.throws(()=>httpsRanges('http://example.org/model.json'),/HTTPS/);
await assert.rejects(httpsRanges('https://example.org/model.json')('../a',0,1,2),/range/);
const network=httpsRanges('https://example.org/item/model.json');
const realFetch=globalThis.fetch;
try {
  const request=(status,range,count=4)=>async(url,opts)=>{
    assert.equal(url.href,'https://example.org/item/layer.bin');
    assert.equal(opts.headers.Range,'bytes=11-14');
    return new Response(new Uint8Array(count), {status,headers:{'Content-Range':range}});
  };
  globalThis.fetch=request(206,'bytes 11-14/16');
  assert.equal((await network('layer.bin',11,4,16)).byteLength,4);
  globalThis.fetch=request(200,'bytes 11-14/16');
  await assert.rejects(network('layer.bin',11,4,16),/206/);
  globalThis.fetch=request(206,'bytes 10-13/16');
  await assert.rejects(network('layer.bin',11,4,16),/206/);
  globalThis.fetch=request(206,'bytes 11-14/16',6);
  await assert.rejects(network('layer.bin',11,4,16),/Trailing/);
  globalThis.fetch=async()=>new Response(new Uint8Array(4),{status:206,headers:{
    'Content-Range':'bytes 11-14/16','Content-Length':'5',
  }});
  await assert.rejects(network('layer.bin',11,4,16),/206/);
} finally {
  globalThis.fetch=realFetch;
}
console.log('Browser decoder agrees with the Python encoder.');
