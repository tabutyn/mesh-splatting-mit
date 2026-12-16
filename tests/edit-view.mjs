// Renderer-independent checks for MVD2 draw ownership. tests/gpu-webgl.mjs
// separately executes the vertex and fragment shaders in a WebGL2 context.
import assert from 'node:assert/strict';
import {createEditView} from '../web/multiview-edit-view.mjs';

class Resource {
  dispose(){assert(!this.disposed);this.disposed=true;}
}
class Geometry extends Resource {
  drawRange={start:0,count:Infinity};
  setIndex(index){this.index=index;}
  setDrawRange(start,count){this.drawRange={start,count};}
}
class Mesh {
  children=new Set();
  constructor(geometry,material){this.geometry=geometry;this.material=material;}
  add(child){this.children.add(child);child.parent=this;}
  removeFromParent(){this.parent.children.delete(this);}
}
const THREE={
  Mesh,BufferGeometry:Geometry,
  BufferAttribute:class {
    constructor(array){this.array=array;}
    setUsage(){}
  },
  DataTexture:class extends Resource {
    constructor(data,width,height){super();this.image={data,width,height};}
  },
};
function patch(count,ids){
  const geometry=new Geometry();
  if(ids)geometry.setIndex({array:Uint32Array.from(ids.flatMap(i=>[3*i,3*i+1,3*i+2]))});
  const material={map:{},clone:()=>new Resource()};
  return {mesh:new Mesh(geometry,material),triangles:count,sourceTriangles:count,
    uniforms:{mvdRecords:{value:{}}}};
}
function batch(face){
  return {
    remove:Uint32Array.of(face),
    anchors:Uint32Array.of(face,0,0,face,65535,0,face,0,65535),
    delta:Int32Array.of(-3,1,0,0,0,0,0,0,0),
    faces:Uint32Array.of(0,1,2),sources:Uint32Array.of(face),
    uv:Uint16Array.of(0,0,65535,0,0,65535),
    colors:Uint8Array.of(10,20,30,0,0,0,0,0,0),confidence:Uint8Array.of(200),
  };
}
function removal(...ids){
  return {remove:Uint32Array.from(ids),anchors:new Uint32Array(),sources:new Uint32Array()};
}
const opts={step:.002,extent:[5,3,2],precision:true};
const gpu=patch(5,[4,2,0,1]),original=gpu.mesh.geometry;
const drawn=()=>Array.from(gpu.mesh.geometry.index.array.subarray(0,gpu.mesh.geometry.drawRange.count));

// Face 3 was already hidden by the host. No batch can make it visible.
assert.throws(()=>createEditView(THREE,gpu,batch(3),opts),/visible/);
assert.throws(()=>createEditView(THREE,{...gpu,sourceTriangles:7},batch(1),opts),/canonical/);
assert.throws(()=>createEditView(THREE,gpu,removal(2,1)),/removed face/);
assert.equal(gpu.mesh.children.size,0);

const a=createEditView(THREE,gpu,batch(1),opts);
const hole=createEditView(THREE,gpu,removal(2,3));
assert.equal(hole.removed,1);
assert.equal(hole.records.image.data[0],2);
assert.throws(()=>createEditView(THREE,gpu,batch(2),opts),/overlapping/);
assert.equal(gpu.mesh.geometry,original);
a.setAmount(.4);
assert.deepEqual(drawn(),[0,1,2,6,7,8,12,13,14]);
const filtered=gpu.mesh.geometry;
hole.setAmount(.65);
assert.equal(hole.deltaTriangles,0);
assert.equal(hole.mesh.visible,true);
assert.deepEqual(drawn(),[0,1,2,12,13,14]);
hole.setAmount(1);
assert.equal(hole.deltaTriangles,-1);
assert.equal(hole.mesh.visible,false);
a.setAmount(0);
assert.deepEqual(drawn(),[0,1,2,3,4,5,12,13,14]);
hole.setAmount(0);
assert.equal(gpu.mesh.geometry,original);
assert.deepEqual(drawn(),[12,13,14,6,7,8,0,1,2,3,4,5]);
assert.throws(()=>a.setAmount(NaN),/transition/);
assert.throws(()=>a.setPrecision(1),/precision/);

// A rejected fine layer cannot partially change any coarse GPU record.
const records=a.records.image.data,initial=records.slice();
const delta=Int32Array.of(-14,5,0,0,0,0,0,0,0);
assert.throws(()=>a.installPrecision({delta},.001),/precision/);
const invalid=delta.slice();invalid[8]=2;
assert.throws(()=>a.installPrecision({delta:invalid},.0005),/precision/);
assert.deepEqual(records,initial);
a.installPrecision({delta},.0005);
assert.equal(a.records.image.data,records);
assert.equal(records[15],0|(3<<2)|(2<<4));
assert.equal(records[23],42);
assert.equal(a.bytes,initial.byteLength);
assert.throws(()=>a.installPrecision({delta},.0005),/precision/);
for(const q of [0,.25,1,.25,0]){
  a.setPrecision(q);assert.equal(a.precisionAmount,q);
}
a.setAmount(1);hole.setAmount(1);
hole.dispose();hole.dispose();
assert.equal(hole.records.disposed,true);
assert.equal(gpu.mesh.geometry,filtered);
assert.deepEqual(drawn(),[0,1,2,6,7,8,12,13,14]);
a.dispose();a.dispose();
assert.equal(gpu.mesh.geometry,original);
assert.equal(filtered.disposed,true);
assert.equal(original.disposed,undefined);
assert.equal(gpu.mesh.children.size,0);
assert.throws(()=>a.setAmount(1),/transition/);

// A large canonical draw uses 32-bit indices to avoid primitive restart.
// A pure insertion needs neither an index allocation nor a changed parent.
const large=patch(22000);
const inserted=createEditView(THREE,large,{...batch(12),remove:new Uint32Array()},opts);
inserted.setAmount(1);
assert.equal(inserted.deltaTriangles,1);
assert.equal(inserted.sharedBytes,0);
const gap=createEditView(THREE,large,removal(1));
gap.setAmount(1);
assert(large.mesh.geometry.index.array instanceof Uint32Array);
assert.equal(large.mesh.geometry.drawRange.count,65997);
gap.dispose();inserted.dispose();

// Camera cancellation releases ownership immediately. A pending Three.js
// compile still needs currentProgram on the material until its final poll.
const aborted=createEditView(THREE,gpu,batch(1),opts);
const waiting=[];
const renderer={
  getRenderTarget:()=>null,
  compileAsync:()=>new Promise((resolve,reject)=>waiting.push({resolve,reject})),
};
const first=aborted.prepare(renderer,{},{}),second=aborted.prepare(renderer,{},{});
assert.equal(gpu.mesh.geometry,original);
aborted.dispose();aborted.dispose();
assert.equal(gpu.mesh.children.size,0);
assert.equal(aborted.mesh.geometry.disposed,true);
assert.equal(aborted.records.disposed,true);
assert.equal(aborted.mesh.material.disposed,undefined);
const next=createEditView(THREE,gpu,batch(1),opts);
waiting[0].resolve();
await assert.rejects(first,/disposed edit view/);
assert.equal(aborted.mesh.material.disposed,undefined);
waiting[1].reject(Error('driver cancelled'));
await assert.rejects(second,/driver cancelled/);
assert.equal(aborted.mesh.material.disposed,true);
await assert.rejects(aborted.prepare(renderer,{},{}),/disposed edit view/);
next.dispose();
