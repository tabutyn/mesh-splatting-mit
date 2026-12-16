import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import {join} from 'node:path';
import {createHash} from 'node:crypto';
import {gzipSync} from 'node:zlib';
import {decodeLightField,fetchLightField,lightPage} from '../web/multiview-light-field.mjs';
import {lightingSettings,lightProfile,sunDirection,installLighting,createLighting,captureWeight} from '../web/multiview-lighting.mjs';

const file=name=>readFile(join(process.argv[2],name));
const spec=JSON.parse(await file('field.json'));
const n=spec.vertices,base={vertices:n,sha256:spec.baseSha256};
const data=await file('light.bin'),expected=Uint8Array.from(await file('codes.bin'));
const fetcher=async()=>new Response(data);
const sha=b=>createHash('sha256').update(b).digest('hex');
const decode=(b,s=spec)=>decodeLightField(b,s,base);
const view=new Uint8Array(data.length+9).subarray(7,7+data.length);
view.set(data);
const pending=decode(view);
view.fill(0);
assert.deepEqual(await pending,expected);
assert.deepEqual(await fetchLightField('test',spec,base,{fetcher}),expected);
for(const patch of [{bytes:0},{vertices:n+1},{format:'MVL2'},{baseSha256:'a'.repeat(64)}]){
  await assert.rejects(decode(data,{...spec,...patch}),/MVL1/);
}
for(const i of [0,4,8,9,19,46,70,data.length-4]){
  const bad=Uint8Array.from(data);
  bad[i]^=128;
  await assert.rejects(decode(bad),/MVL1/);
}
// The authenticated container may itself be malformed. Bound the inflate
// allocation even with a forged trailer and a correct compressed digest.
for(const len of [1,n*4,n*4+1,n*8]){
  const corrupt=Buffer.concat([data.subarray(0,44),gzipSync(new Uint8Array(len))]);
  corrupt.writeUInt32LE(n*4,corrupt.length-4);
  await assert.rejects(decode(corrupt,{...spec,sha256:sha(corrupt),bytes:corrupt.length}));
}
for(const response of [new Response(data,{status:206}),new Response(data.subarray(1)),
  new Response(data,{headers:{'Content-Length':'0'}}),new Response(Buffer.concat([data,Buffer.of(1)]))]){
  await assert.rejects(fetchLightField('test',spec,base,{fetcher:async()=>response}),/MVL1/);
}
let cancelled=false;
const controller=new AbortController();
const stream=new ReadableStream({start(c){c.enqueue(data.subarray(0,13));},
  cancel(){cancelled=true;return new Promise(()=>{});}});
const wait=fetchLightField('test',spec,base,{signal:controller.signal,fetcher:async()=>new Response(stream)});
await new Promise(resolve=>setTimeout(resolve,5));
controller.abort();
await assert.rejects(wait,{name:'AbortError'});
assert(cancelled);
await assert.rejects(fetchLightField('test',spec,base,{signal:controller.signal,fetcher}),{name:'AbortError'});

class DataTexture{
  constructor(data,width,height){this.image={data,width,height};}
}
const decoded=new DataView(new ArrayBuffer(6*n+36));
const ids=[3,1,2,n-1,0,5999,3,3,0];
ids.forEach((v,i)=>decoded.setUint32(6*n+4*i,v,true));
const offset=new Uint8Array(expected.length+1).subarray(1);
offset.set(expected);
const field=lightPage({DataTexture},offset,decoded,n,1,2);
const wanted=Uint8Array.from(ids.slice(3).flatMap(id=>[...expected.slice(id*4,id*4+4)]));
assert.deepEqual(field.image.data.slice(0,24),wanted);
assert.equal(field.generateMipmaps,false);
assert.equal(field.flipY,false);
assert.equal(field.image.data.length,field.image.width*field.image.height*4);
assert.throws(()=>lightPage({DataTexture},offset,decoded,n,2,2),/invalid page/);
decoded.setUint32(6*n+12,n,true);
assert.throws(()=>lightPage({DataTexture},offset,decoded,n,1,2),/vertex index/);

for(const bad of [{azimuth:-.1},{elevation:NaN},{power:Infinity},{mode:'terrain'},{other:1},
  {strength:1.01},{strength:null},{elevation:90.001},[],null]){
  assert.throws(()=>lightingSettings(bad),/lighting/);
}
assert.equal(lightingSettings({azimuth:null},lightingSettings({azimuth:70})).azimuth,null);
assert.throws(()=>lightProfile({direct:.8}),/profile/);
assert.throws(()=>lightProfile({reference:0}),/profile/);
assert.equal(lightProfile().direct,.37);
assert.deepEqual(lightProfile().skyChroma,[0,0]);
for(const bad of [true, null, {}, [0], [.26,0], [0,.3], [NaN,0], new Array(2)]){
  assert.throws(()=>lightProfile({gainChroma:bad}),/profile chroma/);
}
const chroma=[.12,-.075],copy=lightProfile({skyChroma:chroma});
chroma[0]=1;
assert.deepEqual(copy.skyChroma,[.12,-.075]);
// A rejected optional profile must never prevent an intact base from drawing.
assert.equal(createLighting(null,null,{children:[{userData:{}}]},{reference:0}),null);
assert.ok(Math.abs(captureWeight(sunDirection(0,35),sunDirection(360,35))-.5)<1e-10);
assert.equal(captureWeight(sunDirection(25,15),sunDirection(205,15)),0);
assert.equal(captureWeight(sunDirection(90,90),sunDirection(270,90)),.5);
const weights=Array.from({length:91},(_,i)=>captureWeight([0,1,0],sunDirection(0,90-i)));
assert.ok(weights.every((v,i)=>v>=0&&v<=.5&&(!i||v<=weights[i-1])));
assert.ok(weights[45]<1e-10&&weights[23]>.1&&weights[23]<.5);
const near=(a,b)=>a.every((x,k)=>Math.abs(x-b[k])<1e-6);
assert(near(sunDirection(0,0),[0,0,-1]));
assert(near(sunDirection(90,0),[1,0,0]));
assert(near(sunDirection(180,0),[0,0,1]));
assert(near(sunDirection(90,90),[0,1,0]));

for(const kind of ['base','gpu','attribute']){
  const material={customProgramCacheKey:()=>'existing',onBeforeCompile(s){s.previous=true;}};
  const page={userData:{lightField:field,mvdLayout:{width:24,height:6}}};
  const rig={uniforms:{mvlSettings:{value:[2,1,1,1]}}};
  installLighting(material,rig,page,kind);
  const shader={uniforms:{},vertexShader:kind==='gpu'?'// MVD_VERTEX_AFTER_POSITION':'#include <project_vertex>',
    fragmentShader:'// MVD_FRAGMENT_BEFORE_TINT'};
  material.onBeforeCompile(shader);
  assert(shader.previous);
  assert.equal(shader.uniforms.mvlField.value,field);
  assert.equal(shader.uniforms.mvlSettings,rig.uniforms.mvlSettings);
  assert.match(shader.fragmentShader,/diffuseColor.rgb=mvlShade/);
  assert.match(material.customProgramCacheKey(),/^existing\|mvl/);
  assert.throws(()=>material.onBeforeCompile({uniforms:{},vertexShader:''}),/hook/);
}
