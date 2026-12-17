// Run the actual inspector frame loop with controlled transfers. No renderer,
// browser, server or local capture is required to test late images and errors.
import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import {setImmediate as tick} from 'node:timers/promises';
import {createContext, SourceTextModule, SyntheticModule} from 'node:vm';
import * as transitions from '../web/multiview-transition.mjs';
import * as ancestry from '../web/ancestry.mjs';

const source = await readFile(new URL('../examples/inspect.mjs',import.meta.url),'utf8');
const noop = () => {};
class Vector3 {
  clone(){return this;}
  fromArray(){return this;}
  add(){return this;}
  addScaledVector(){return this;}
  copy(){return this;}
  multiplyScalar(){return this;}
  length(){return 1;}
  toArray(){return [0,0,0];}
  setFromSphericalCoords(){}
}
class Texture {
  constructor(image){this.size=image.width;}
  addEventListener(){}
  dispose(){assert(!this.disposed);this.disposed=true;}
}
class Attribute {
  constructor(array){this.array=array;}
  setUsage(){return this;}
}
class Material { constructor(options){Object.assign(this,options);} }
class Mesh { constructor(geometry,material){Object.assign(this,{geometry,material,userData:{}});} }
class Geometry {
  setAttribute(){}
  setIndex(){}
  setDrawRange(start,count){this.drawRange={start,count};}
}
class Group { scale=new Vector3(); position=new Vector3(); add(){} }
class Camera { position=new Vector3(); lookAt(){} updateProjectionMatrix(){} }

async function inspect(shared=false) {
  const controls = {}, callbacks = {}, draws = [], requests = [];
  const element = id => controls[id] ??= {
    value:'2',dataset:{},clientWidth:800,clientHeight:600,addEventListener:noop,
  };
  const coarse = {width:10,height:10,resolution:8,bundle:1,offset:0};
  const fine = shared ? coarse : {width:18,height:18,resolution:16,bundle:1,offset:77};
  const levels = [coarse,fine].map((texture,i)=>({texture,bundle:0,offset:i*12,bytes:12}));
  const index = {tiles:[{page:0,id:0,levels,baseTriangles:1}],bundles:[{url:'geometry.bin'}]};
  let requested = 1, photo = 1, now=0, nextFrame, waiting;
  const io = {
    async *refinements(){
      for (const level of [1,2]) {
        requests.push('G'+level);
        yield {page:0,level,parents:[0]};
      }
    },
    photo(id,level){
      requests.push('P'+level);
      assert(!waiting);
      return new Promise((resolve,reject)=>{
        waiting = fail => fail ? reject(Error('Interrupted image')) :
          resolve({level,bytes:[],...levels[level-1].texture});
      });
    },
  };
  const context = createContext({
    performance:{now:()=>now}, devicePixelRatio:1, matchMedia:()=>({matches:false}),
    document:{getElementById:element}, window:{addEventListener:(k,v)=>{callbacks[k]=v;}},
    requestAnimationFrame:f=>{nextFrame=f;}, AbortController, Blob,
    fetch:async()=>({ok:true,body:{},json:async()=>({})}),
    createImageBitmap:async()=>{
      const n = requests.at(-1);
      const width = n ? levels[Number(n[1])-1].texture.width : 6;
      return {width,height:width,close:noop};
    },
  });
  const modules = {
    './three.module.js':{
      Color:class {}, Mesh, Group, Scene:Group, Vector3, Texture, MeshBasicMaterial:Material,
      BufferAttribute:Attribute, BufferGeometry:Geometry, PerspectiveCamera:Camera,
      MathUtils:{clamp:x=>x},
      WebGLRenderer:class {
        constructor({canvas}) {this.domElement=canvas;}
        setPixelRatio(){} setSize(){} render(){}
      },
    },
    './stream.mjs':{
      readIndex:async()=>index, openDetail:()=>io,
      async *readBase(){
        yield {type:'header',header:{vertices:3,pages:[{triangles:1,width:6,height:6}]}};
        yield {type:'geometry',source:new ArrayBuffer(30)};
        yield {type:'page',page:0,bytes:[]};
      },
    },
    './select.mjs':{selectDetail:()=>({patches:requested?[{id:0,level:requested,photoLevel:photo}]:[]})},
    './multiview-transition.mjs':transitions,
    './ancestry.mjs':ancestry,
    './multiview-light-field.mjs':{lightPage:noop,fetchLightField:noop},
    './multiview-lighting.mjs':{createLighting:noop,installLighting:noop,lightProfile:noop},
    './multiview-gpu.mjs':{
      installBaseWire:noop,supportsGpuPatches:()=>true,canonicalIndices:()=>new Uint32Array([0,1,2]),
      createGpuPatch(three,data,spec){
        const draw = {
          level:data.level,mesh:{material:{},visible:false},triangles:4**data.level,
          uniforms:{splitAmount:{},photoBlend:{},mvdParentBlend:{}},
          setMaps(current,prior){
            for (const {map,kind} of [current,prior]) {
              const layout = kind==='detail' ? spec.texture : spec.fallback;
              assert.equal(map.size,kind==='base' ? 6 : layout.width,'wrong atlas layout');
            }
            this.source=current.map;
            this.prior=prior.map;
          },
          dispose(){this.disposed=true;},
        };
        draws.push(draw);
        return draw;
      },
    },
  };
  const app = new SourceTextModule(source,{context});
  await app.link(name=>{
    const values = modules[name];
    return new SyntheticModule(Object.keys(values),function(){
      for (const [key,value] of Object.entries(values)) this.setExport(key,value);
    },{context});
  });
  await app.evaluate();
  await tick();
  return {
    requests, status:controls.status,
    plan(level,n=level){requested=level;photo=n;callbacks.resize();},
    slider(value){controls.position.value=String(value);},
    async deliver(fail=false){assert(waiting);waiting(fail);waiting=null;await tick();},
    async frames(count=24,ms=25){
      for (let i=0;i<count;i++) {
        assert(nextFrame,controls.status.textContent);
        nextFrame(now+=ms);
        await tick();
      }
      const visible=draws.filter(p=>p.mesh.visible&&!p.disposed);
      assert(visible.length<=1);
      return visible[0];
    },
  };
}

{
  const app = await inspect();
  app.slider(1);
  await app.frames();
  await app.deliver();
  const coarse=(await app.frames()).source;
  assert.equal(coarse.size,10);
  app.plan(2);
  assert.equal((await app.frames()).source,coarse);
  await app.deliver();
  const mid=await app.frames(2,41.25);
  assert.equal(mid.uniforms.photoBlend.value,.5);
  assert.equal(mid.uniforms.mvdParentBlend.value,1,'crossfade leaked the base');
  assert.notEqual(app.status.textContent,'Ready');
  const low=await app.frames(), fine=low.source;
  assert.equal(app.status.textContent,'Ready');
  assert.equal(low.level,1);
  assert.equal(fine.size,18);
  assert(coarse.disposed);
  app.slider(2);
  const high=await app.frames();
  assert.equal(high.level,2);
  assert.equal(high.source,fine);
  app.slider(.5);
  assert.equal((await app.frames()).uniforms.photoBlend.value,.5);
  app.slider(2);
  assert.equal((await app.frames()).source,fine);
  assert.deepEqual(app.requests,['G1','P1','G2','P2']);
  app.plan(1);
  assert.equal((await app.frames()).source,fine,'lost the current photo while waiting');
  assert(high.disposed);
  await app.deliver();
  assert.equal((await app.frames()).source.size,10);
  assert(fine.disposed);
}

{
  const app=await inspect();
  await app.frames();
  await app.deliver(true);
  assert.equal((await app.frames()).source.size,6);
  assert.equal(app.status.textContent,'Interrupted image');
  app.plan(2);
  assert.equal((await app.frames()).level,2,'one failed photo stopped geometry');
  await app.deliver();
  assert.equal((await app.frames()).source.size,18);
  assert.equal(app.status.textContent,'Ready');
  assert(!('error' in app.status.dataset));
  assert.deepEqual(app.requests,['G1','P1','G2','P2']);
}

{
  const app=await inspect();
  app.plan(2);
  await app.frames();
  await app.deliver(true);
  await app.frames();
  await app.deliver();
  assert.equal((await app.frames()).source.size,10);
  assert.deepEqual(app.requests,['G1','G2','P2','P1']);
}

{
  const app=await inspect();
  await app.frames();
  await app.deliver();
  const coarse=(await app.frames()).source;
  app.plan(2);
  await app.frames();
  await app.deliver(true);
  const high=await app.frames();
  assert.equal(high.level,2);
  assert.equal(high.source,coarse,'a fine-photo failure discarded the resident parent');
  assert(!coarse.disposed);
  assert.deepEqual(app.requests,['G1','P1','G2','P2']);
}

{
  const app=await inspect(true);
  await app.frames();
  await app.deliver();
  const common=(await app.frames()).source;
  app.plan(2);
  assert.equal((await app.frames()).source,common);
  app.plan(1);
  assert.equal((await app.frames()).source,common);
  app.plan(0);
  assert.equal(await app.frames(),undefined);
  assert(common.disposed);
  assert.deepEqual(app.requests,['G1','P1','G2']);
}
