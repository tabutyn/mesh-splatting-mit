import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {join} from 'node:path';
import {createHash} from 'node:crypto';
import {decodeAncestry,expandParent,installParentMorph,prepareBasis} from '../web/ancestry.mjs';
import {readBase} from '../web/stream.mjs';
import {previewPages,readPalette,validatePreview} from '../web/preview.mjs';
import {decodeFan} from '../web/valence.mjs';
const read=name=>readFileSync(join(process.argv[2],name));
const fan=read('encoded-fan.bin'), expected=read('unpacked-fan.bin');
assert.deepEqual(Buffer.from(await decodeFan(fan,expected.length)),expected);
const badFan=Uint8Array.from(fan);
badFan[7]^=1;
await assert.rejects(decodeFan(badFan,expected.length),/checksum/);
await assert.rejects(decodeFan(fan.subarray(0,-1),expected.length));
const {descriptor,child,parent,preview,finer}=JSON.parse(read('meta.json'));
const source=Uint8Array.from(read('source.bin')).buffer, links=read('links.bin');
const roots=await decodeAncestry(links,descriptor,child,source,parent);
const start=expandParent(source,roots,0,child.triangles);
assert.ok(Buffer.from(start.buffer).equals(read('endpoint.bin')));
assert.throws(()=>expandParent(source,roots,1,child.triangles));
await assert.rejects(decodeAncestry(links,descriptor,parent,source,child));
await assert.rejects(decodeAncestry(links,{...descriptor,parentGeometrySha256:'0'.repeat(64)},child,source,parent));
const bad=Uint8Array.from(links);bad[54]^=1;
await assert.rejects(decodeAncestry(bad,descriptor,child,source,parent));
await assert.rejects(decodeAncestry(links,descriptor,child,source,parent,{signal:AbortSignal.abort()}));

const amount={value:0}, material={
  customProgramCacheKey:()=>'visible',
  onBeforeCompile(shader){shader.uniforms.visible=true;},
};
installParentMorph(material,amount);
const shader={uniforms:{},vertexShader:'#include <begin_vertex>'};
material.onBeforeCompile(shader);
assert.equal(shader.uniforms.mvhAmount,amount);
assert.equal(shader.uniforms.visible,true);
assert.match(shader.vertexShader,/mix\(mvhParent,transformed,mvhAmount\)/);
assert.match(material.customProgramCacheKey(),/^visible\|mvh/);

const body=b=>new Blob([b]).stream();
for(const count of [1,5,17,256]){
  const colors=read('colors-'+count+'.bin'),ref=read('raw-'+count+'.bin');
  const d={vertices:ref.length/3,colors:{bytes:colors.length,
    sha256:createHash('sha256').update(colors).digest('hex')}};
  const coeff=await readPalette(body(colors),d);
  assert.deepEqual(Buffer.from(coeff.map(x=>Math.round(x*255))),ref);
}
const base=read('parent.mvm'),colors=read('colors.bin');
validatePreview(preview,parent);
assert.throws(()=>validatePreview({...preview,baseBytes:preview.baseBytes+1},parent));
assert.throws(()=>validatePreview(preview,child));
const order=[];
const decodeImage=async(bytes,spec)=>{
  assert.deepEqual(order,['page/base','base']);
  assert.equal(spec.bytes,bytes.length);
  return new Uint8Array(spec.width*spec.height*4).fill(78);
};
for await (const item of previewPages(body(base),body(colors),preview,parent,{decodeImage})){
  order.push(item.type+(item.pass?'/'+item.pass:''));
  assert.equal(item.bytes,order.length<=2?preview.baseBytes:preview.bytes);
  if(item.pass==='base'){
    assert.deepEqual(Buffer.from(item.page.xyz.buffer),read('parent-xyz.bin'));
    assert.equal(item.page.pixels[3],255);
  }else if(item.pass==='fine'){
    assert.equal(item.page.group,0);
    assert.equal(item.page.faces,parent.triangles);
    assert.equal(item.page.pixels[0],78);
    assert.equal(item.page.xyz,undefined);
  }
}
assert.deepEqual(order,['page/base','base','page/fine','done']);
const truncated=colors.subarray(1);
await assert.rejects(readPalette(body(truncated),preview));
const damaged=Uint8Array.from(colors);
damaged[12]^=1;
await assert.rejects(readPalette(body(damaged),preview),/digest/);
const controller=new AbortController();
const iter=previewPages(body(base),body(colors),preview,parent,{signal:controller.signal,decodeImage});
assert.equal((await iter.next()).value.pass,'base');
controller.abort();
await assert.rejects(async()=>{for await (const _ of iter){}},{name:'AbortError'});

let original,parentHeader;
for await(const part of readBase(body(base),parent.stream)){
  if(part.type==='header')parentHeader=part.header;
  if(part.type==='geometry')original=part.source;
}
const basis=await prepareBasis(links,finer.ancestry,finer,parent,original,parentHeader);
const upgrade=read('finer.mvm');
const receive=async(transfer,basis)=>{
  let count=0;
  for await(const item of readBase(body(upgrade),transfer,{basis})){
    if(item.type==='geometry'){
      count++;
      assert.deepEqual(item.roots,roots);
      assert.deepEqual(Buffer.from(item.source),Buffer.from(source));
    }
  }
  assert.equal(count,1);
};
await receive(finer.stream,basis);
const sequential=structuredClone(finer.stream);
delete sequential.segments[1].blocks;
await receive(sequential,basis);
await assert.rejects(receive(finer.stream,undefined),/binding/);
await assert.rejects(receive(finer.stream,{...basis,linksSha256:'0'.repeat(64)}),/binding/);
await assert.rejects(receive(finer.stream,{...basis,min:[123,456,789]}),/binding/);
new Uint8Array(original)[0]^=1;
await assert.rejects(prepareBasis(links,finer.ancestry,finer,parent,original,parentHeader),/parent/);
