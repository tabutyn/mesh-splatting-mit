// Served locally by test_gpu_mesh.py. This exercises the actual renderer,
// GLSL compiler, integer texture fetches, draw counts and framebuffer colors.
import * as THREE from './three.module.js';
import {createGpuPatch,installBaseWire,pullCorner,supportsGpuPatches} from './multiview-gpu.mjs';
import {createEditView} from './multiview-edit-view.mjs';
import {installParentMorph} from './ancestry.mjs';
import {stagedAttributes} from './multiview-upload.mjs';
import {nextParent,packGpuPatch} from './multiview-gpu-data.mjs';
import {refinePatch} from './multiview-refinement-codec.mjs';
import {MeshTransition,advancePhoto,blendPhotos} from './multiview-transition.mjs';
import {createLighting,installLighting} from './multiview-lighting.mjs';
import {patchDrawIndex,coverageStencil,coverageBoundary} from './multiview-visibility.mjs';

function check(condition,message) {
  if (!condition) throw Error(message);
}
const size=192;
function pixel(image,x,y) {
  const i=4*(y*size+x);
  return Array.from(image.subarray(i,i+3));
}
function equal(a,b,name,tolerance=1) {
  check(a.length===b.length && a.every((v,k)=>Math.abs(v-b[k])<=tolerance),
    name+' '+a+' vs '+b);
}
function rgba(pitch,colors) {
  const width=pitch*2,height=pitch*2;
  const bytes=new Uint8Array(width*height*4);
  for (let y=0;y<height;y++) for (let x=0;x<width;x++) {
    const chart=Math.floor(y/pitch)*2+Math.floor(x/pitch);
    bytes.set([...colors[chart],255],4*(y*width+x));
  }
  const map=new THREE.DataTexture(bytes,width,height);
  map.minFilter=map.magFilter=THREE.LinearFilter;
  map.needsUpdate=true;
  return map;
}

function fixture() {
  const xyz=new Float64Array([.125,.125,.5, .875,.125,.5, .125,.875,.5, .875,.875,.5]);
  const parent=new Uint32Array([1,3]);
  const core={xyz,corners:new Uint32Array([0,1,2,2,1,3]),
    charts:new Uint32Array([0,1]),bary:new Uint8Array([0,4,32,0,4,32])};
  const s1={extent:[1,1,1]},s2={extent:[1,1,1]};
  const a=refinePatch(core,new Int8Array([1]),.125,4,s1);
  s2.prior=s1.nonzero;
  const b=refinePatch(a,new Int8Array([1,-2,0,2]),.02,12,s2);
  const display=Float32Array.from(xyz);
  return [packGpuPatch(parent,display,a,s1,1),packGpuPatch(parent,nextParent(display,s1),b,s2,2)];
}

async function run() {
  const renderer=new THREE.WebGLRenderer({antialias:false});
  const errors=[];
  renderer.debug.onShaderError=(gl,p,v,f)=>{
    errors.push(gl.getProgramInfoLog(p),gl.getShaderInfoLog(v),gl.getShaderInfoLog(f));
  };
  check(supportsGpuPatches(THREE,renderer),'Unexpected WebGL2 capabilities');
  const target=new THREE.WebGLRenderTarget(size,size,{stencilBuffer:true});
  renderer.setRenderTarget(target);
  const camera=new THREE.OrthographicCamera(0,1,1,0,.1,10);
  camera.position.z=3;
  const scene=new THREE.Scene();
  const style={wire:{value:0},area:{value:0},wireWidth:{value:2},wireColor:{value:new THREE.Color(1,1,1)},
    displaced:{value:0},displacedColor:{value:new THREE.Color(1,0,0)},
    enabled:{value:0},colors:[0x336699,0x339966,0xff6633].map(v=>new THREE.Color(v))};
  const colors=[[1,1,1],[40,60,80],[5,5,5],[120,90,30]];
  const base=rgba(6,colors), coarse=rgba(8,[[200,90,20],[20,200,70],[2,2,2],[4,4,4]]);
  const fine=rgba(10,[[40,200,250],[170,200,30],[6,6,6],[3,3,3]]);
  const material=new THREE.MeshBasicMaterial({map:base,side:THREE.DoubleSide,toneMapped:false});
  const geometry=new THREE.BufferGeometry();
  geometry.setAttribute('position',new THREE.BufferAttribute(new Float32Array([
    .125,.125,.5, .875,.125,.5, .125,.875,.5,
    .125,.875,.5, .875,.125,.5, .875,.875,.5,
  ]),3));
  geometry.setAttribute('uv',new THREE.BufferAttribute(new Float32Array([
    .625,.125, .875,.125, .625,.375, .625,.625, .875,.625, .625,.875,
  ]),2));
  geometry.setIndex([3,4,5,0,1,2]);
  geometry.computeBoundingSphere();
  const page=new THREE.Mesh(geometry,material);
  page.userData.mvdLayout={resolution:4,width:12,height:12,triangles:4};
  let chained=0;
  material.onBeforeCompile=()=>{chained++;};
  installBaseWire(material,style);
  installBaseWire(material,style);
  const [data1,data2]=fixture();
  const a={width:16,height:16,resolution:6}, b={width:20,height:20,resolution:8};
  const one=createGpuPatch(THREE,data1,{page,level:1,texture:a,style});
  const two=createGpuPatch(THREE,data2,{page,level:2,texture:b,fallback:a,style});
  const inspect={value:0};
  for (const layer of [one,two]) {
    check(!layer.mesh.geometry.attributes.position,'Unexpected expanded geometry');
    const child=layer.mesh.material;
    const before=child.onBeforeCompile;
    child.onBeforeCompile=(shader,r)=>{
      before(shader,r);
      shader.uniforms.inspectMesh=inspect;
      shader.vertexShader='varying vec3 inspectColor;\n'+shader.vertexShader.replace(
        '// MVD_VERTEX_AFTER_POSITION',
        'inspectColor=vec3(transformed.z,mvdBaseBary.x,float(mvdBaseFace)*.2);');
      shader.fragmentShader='uniform float inspectMesh; varying vec3 inspectColor;\n'+shader.fragmentShader.replace(
        '// MVD_FRAGMENT_BEFORE_TINT','if(inspectMesh>0.5) diffuseColor.rgb=inspectColor;');
    };
  }
  function draw(part,amount=1,view=camera) {
    const object=part.mesh??part;
    if (part.uniforms) part.uniforms.splitAmount.value=amount;
    object.visible=true;
    scene.add(object);
    renderer.render(scene,view);
    scene.remove(object);
    check(!errors.length,errors.join('\n'));
    check(renderer.info.render.triangles===(part.triangles??2),'Incorrect vertex-pulled draw count');
    const pixels=new Uint8Array(size*size*4);
    renderer.readRenderTargetPixels(target,0,0,size,size,pixels);
    check(renderer.getContext().getError()===0,'WebGL error');
    return pixels;
  }
  // Chrome's --dump-dom virtual clock advances timers without requiring
  // display refresh. Keep the real WebGL context and control only the clock.
  const {requestAnimationFrame:raf,cancelAnimationFrame:cancel}=window;
  try{
    window.requestAnimationFrame=fn=>setTimeout(()=>fn(performance.now()),16);
    window.cancelAnimationFrame=id=>clearTimeout(id);
    await checkStagedUploads(renderer,draw);
  }finally{
    window.requestAnimationFrame=raf;
    window.cancelAnimationFrame=cancel;
  }
  const first=draw(page);
  check(chained===1,'Base hook was not preserved');
  equal(pixel(first,50,52),colors[1],'base A');
  equal(pixel(first,142,140),colors[3],'base B');
  equal(pixel(draw(one,0),50,52),colors[1],'new A');
  equal(pixel(draw(two,1),142,140),colors[3],'new B');
  inspect.value=1;
  const z=[];
  for (const amount of [0,.5,1]) z.push(pixel(draw(one,amount),96,96)[0]);
  check(Math.abs(z[0]-128)<=1 && Math.abs(z[1]-143)<=1 && Math.abs(z[2]-159)<=1,
    'Bad midpoint displacement '+z);
  const endpoint=draw(one,1), parent=draw(two,0);
  for (const point of [[50,52],[142,140],[96,96],[121,65]]) {
    equal(pixel(endpoint,...point),pixel(parent,...point),'Parent endpoint and lighting');
  }
  equal(pixel(endpoint,50,52).slice(1),[158,51],'Base barycentric coordinates and page index',2);
  inspect.value=0;
  checkAreaColors(draw,style,page,one,two);
  style.wire.value=1;
  const baseWire=draw(page), zero=draw(one,0), half=draw(one,.5), full=draw(one,1);
  equal(pixel(zero,56,56),colors[1],'new edge hidden');
  equal(pixel(full,56,56),[255,255,255],'new edge visible');
  equal(pixel(half,56,56),colors[1],'child edge has not reached the center');
  equal(pixel(half,34,34),[255,255,255],'child edge grows from a corner');
  for (const image of [baseWire,zero,half,full,draw(two,0)]) {
    equal(pixel(image,56,135),[255,255,255],'inherited wire');
  }
  equal(pixel(draw(two,0),56,56),pixel(full,56,56),'L2 inherited wire');
  const clock=new MeshTransition(200);
  style.wire.value=0;
  inspect.value=1;
  const draws=[];
  for (const request of [2,2,2,0,0]) {
    const state=clock.advance(request,2,50);
    draws.push(pixel(draw(one,state.amount),96,96)[0]);
  }
  check(draws[0]<draws[1] && draws[1]<draws[2] && draws[3]===draws[1] && draws[4]===draws[0],
    'Transition failed to reverse '+draws);
  inspect.value=0;
  style.displaced.value=1;
  const old=draw(one,0),mid=draw(one,.5),marked=draw(one),inherited=draw(two,0),added=draw(two);
  equal(pixel(old,96,96),pixel(first,96,96),'No marker on parent');
  equal(pixel(marked,96,96),[255,0,0],'Displaced marker');
  equal(pixel(inherited,96,96),[255,0,0],'Inherited marker');
  equal(pixel(added,96,96),[255,0,0],'Inherited marker at L2');
  check(pixel(mid,96,96)[0]>pixel(old,96,96)[0]&&pixel(mid,96,96)[0]<255,'Marker fade');
  for(let i=0;i<two.triangles*3;i++){
    const p=pullCorner(data2,i);
    if(p.id<5)continue;
    const [x,y]=p.position.map(v=>Math.floor(v*size));
    check((pixel(added,x,y)[0]>245)===p.displaced,'Marker on linear midpoint or missing signed code');
    const [u,v]=pullCorner(data2,i,0).position.map(x=>Math.floor(x*size));
    check(pixel(inherited,u,v)[0]<245,'L2 marker on L1 surface');
  }
  equal(pixel(draw(two,0),96,96),[255,0,0],'Marker reversal');
  style.displaced.value=0;
  // Shrink the whole square below a line width. Its pixels must retain the
  // photograph, including when the child is in its parent configuration.
  for(const part of [page,one,two]){
    const object=part.mesh??part;
    object.scale.setScalar(.01);object.position.set(.4975,.4975,0);
    style.wire.value=0;
    const plain=pixel(draw(part),96,96);
    check(plain[0]>0,'Missing tiny fixture');
    style.wire.value=1;
    style.displaced.value=1;
    equal(pixel(draw(part),96,96),plain,'Subpixel attenuation',2);
    style.displaced.value=0;
    object.scale.setScalar(1);object.position.set(0,0,0);
  }
  style.wire.value=0;
  two.setMaps({map:fine,kind:'detail'},{map:coarse,kind:'fallback'});
  for (const [amount,color] of [[0,[200,90,20]],[.5,[120,145,135]],[1,[40,200,250]]]) {
    two.uniforms.photoBlend.value=amount;
    equal(pixel(draw(two,amount),50,52),color,'Photo blend');
  }
  equal(pixel(draw(two),142,140),[170,200,30],'Photo chart index');
  await checkEditDraw(draw,two,data2,style,renderer,scene,camera);
  const mask={hidden:Uint8Array.of(0,1,0,0),count:1};
  const kept=patchDrawIndex(mask,page.userData.mvdLayout,data2,two.triangles);
  two.mesh.geometry.setIndex(new THREE.BufferAttribute(kept,1));
  const masked=draw({...two,triangles:kept.length/3});
  equal(pixel(masked,50,52),[0,0,0],'Excluded descendants');
  equal(pixel(masked,142,140),[170,200,30],'Retained descendant chart');
  // A suspect foreground layer should fill uncovered pixels only. Its
  // normal depth still decides which of two competing fallback colors wins.
  coverageStencil(THREE,two.mesh.material);
  const reserves=[];
  for(const [dz,color] of [[1.1,0xff0000],[.8,0x00ff00]]){
    const spare=new THREE.Mesh(geometry,coverageStencil(THREE,new THREE.MeshBasicMaterial({
      color,side:THREE.DoubleSide,toneMapped:false}),true));
    spare.renderOrder=1;
    spare.position.z=dz;
    scene.add(spare);
    reserves.push(spare);
  }
  scene.add(two.mesh);
  for(const visible of [true,false,true]){
    two.mesh.visible=visible;
    renderer.render(scene,camera);
    const frame=new Uint8Array(size*size*4);
    renderer.readRenderTargetPixels(target,0,0,size,size,frame);
    equal(pixel(frame,50,52),[255,0,0],'Fallback priority in the gap');
    equal(pixel(frame,142,140),visible?[170,200,30]:[255,0,0],'Stale or missing stencil');
  }
  // A later compositor hides opaque samples behind its boundary. The
  // boundary changes only the stencil bit, even in front of both reserves.
  const boundary=new THREE.Mesh(geometry,coverageBoundary(THREE,new THREE.MeshBasicMaterial()));
  boundary.renderOrder=.5;
  scene.add(boundary);
  for(const dz of [-.3,.5,1.5,-.3]){
    boundary.position.z=dz;
    renderer.render(scene,camera);
    const frame=new Uint8Array(size*size*4);
    renderer.readRenderTargetPixels(target,0,0,size,size,frame);
    equal(pixel(frame,50,52),[255,0,0],'Boundary wrote color or depth');
    equal(pixel(frame,142,140),dz<0?[170,200,30]:[255,0,0],'Boundary displaced retained coverage');
  }
  scene.remove(boundary);
  boundary.material.dispose();
  scene.remove(two.mesh);
  for(const spare of reserves){scene.remove(spare);spare.material.dispose();}
  two.mesh.material.stencilWrite=false;
  two.mesh.geometry.setIndex(null);
  // A delayed parent starts on the original chart while a separate detail
  // image may already be partially visible. Exercise both UVs and the base.
  const parentPhoto={},detailPhoto={};
  for (const p of [parentPhoto,detailPhoto]) {
    advancePhoto(p,50);
    advancePhoto(p,32.5);
  }
  blendPhotos(two.uniforms,detailPhoto,parentPhoto);
  equal(pixel(draw(two),50,52),[80,138,150],'Three simultaneous charts',2);
  two.setMaps({map:coarse,kind:'fallback'},{map:coarse,kind:'fallback'});
  one.setMaps({map:coarse,kind:'detail'},{map:base,kind:'base'});
  one.uniforms.splitAmount.value=1;
  for (const step of [0,16,33,50]) {
    advancePhoto(parentPhoto,step);
    blendPhotos(one.uniforms,parentPhoto);
    const expected=pixel(draw(one),50,52);
    for (const shared of [undefined,parentPhoto]) {
      blendPhotos(two.uniforms,shared,parentPhoto);
      equal(pixel(draw(two,0),50,52),expected,'Delayed parent after L2 reversal',1);
    }
  }
  two.setMaps({map:fine,kind:'detail'},{map:coarse,kind:'fallback'});
  two.uniforms.photoBlend.value=1;
  style.enabled.value=1;
  check(pixel(draw(two),50,52)[0]>100,'Level overlay did not update');
  style.enabled.value=0;
  const compact=rgba(4,colors);
  compact.repeat.set(65535/(8*4),65535/(8*4));
  page.userData.mvdLayout={resolution:4,width:8,height:8,triangles:4,compactCharts:true};
  page.material.map=compact;
  const packed=createGpuPatch(THREE,data1,{page,level:1,style});
  equal(pixel(draw(packed),142,140),colors[3],'Compact base layout');
  const summary=await litGrid(renderer,draw,style);
  let released=0,borrowed=0;
  one.uniforms.mvdRecords.value.addEventListener('dispose',()=>{released++;});
  for (const t of [base,coarse,fine,compact]) t.addEventListener('dispose',()=>{borrowed++;});
  for (const p of [one,two,packed]) { p.dispose(); p.dispose(); }
  check(released===1 && !borrowed,'Texture ownership');
  for (const t of [base,coarse,fine,compact]) t.dispose();
  material.dispose();
  geometry.dispose();
  target.dispose();
  renderer.dispose();
  return {three:THREE.REVISION,z,draws,...summary};
}

// Compare the two actual draw modes on a clipped, curved surface under a
// perspective camera. Non-constant chart colors and fields expose UV drift.
async function checkStagedUploads(renderer,draw){
  const w=27,h=19,bytes=new Uint8Array(w*h*4);
  for(let i=0;i<bytes.length;i+=4)bytes.set([i%255,(i*5)%253,(i*13)%251,255],i);
  function page(pixels,amount){
    const map=new THREE.DataTexture(pixels,w,h);
    map.colorSpace=THREE.SRGBColorSpace;
    map.minFilter=map.magFilter=THREE.LinearFilter;
    map.needsUpdate=true;
    const geometry=new THREE.BufferGeometry();
    const attribute=(name,values,n)=>geometry.setAttribute(name,
      new THREE.BufferAttribute(Uint16Array.from(values,v=>Math.round(v*65535)),n,true));
    const xy=[0,0, 1,0, 0,1, 0,1, 1,0, 1,1];
    const positions=xy.flatMap((v,i)=>i%2?[v,.5]:[v]);
    attribute('position',positions,3);
    attribute('uv',xy,2);
    attribute('mvhParent',positions.map((v,i)=>i%3===0?v*.55:v),3);
    geometry.setIndex(new THREE.BufferAttribute(Uint32Array.of(0,1,2,3,4,5),1));
    const material=new THREE.MeshBasicMaterial({map,toneMapped:false});
    installParentMorph(material,amount);
    const mesh=new THREE.Mesh(geometry,material);
    mesh.frustumCulled=false;
    return mesh;
  }
  const amount={value:0},a=page(bytes,amount),b=page(null,amount),stats={};
  const queue=stagedAttributes(THREE,renderer,stats,null,{bytesPerFrame:4*w*3,minVertices:1,indices:true});
  queue.add(b.geometry);
  await queue.atlas(b.material.map,bytes);
  await queue.finish();
  check(!stats.uploadFallback&&stats.atlasUploadSteps>1&&stats.atlasUploadBytes===bytes.length&&
    stats.uploadBytes===120&&b.geometry.attributes.position.isGLBufferAttribute&&b.geometry.index.isGLBufferAttribute,
    'Incorrect upload accounting '+JSON.stringify(stats));
  const images=[];
  for(const value of [0,.5,1]){
    amount.value=value;
    const expected=draw(a),actual=draw(b);
    check(expected.every((x,i)=>x===actual[i]),'Staged upload changed a pixel at '+value);
    images.push(actual);
  }
  check(images[1].some((x,i)=>x!==images[0][i])&&images[1].some((x,i)=>x!==images[2][i]),
    'Missing interior morph');
  check(b.geometry.userData.releaseParent()===36,'Missing morph buffer');
  check(draw(b).every((x,i)=>x===images[2][i]),'Release changed the fine endpoint');
  const index=b.geometry.index;
  index.array.set([0,1,2],3);
  index.addUpdateRange(3,3);
  index.needsUpdate=true;
  check(!index.updateRanges.length&&draw(b).some((x,i)=>x!==images[2][i]),'Ignored partial element update');
  index.array.set([3,4,5],3);
  index.needsUpdate=true;
  check(draw(b).every((x,i)=>x===images[2][i]),'Failed to restore changed triangles');
  const abort=new AbortController(),c=page(null,amount);
  const pending=stagedAttributes(THREE,renderer,{},abort.signal,{minVertices:1});
  pending.add(c.geometry);
  await pending.atlas(c.material.map,bytes);
  abort.abort();
  await pending.finish().then(()=>check(false,'Expected abort'),e=>check(e.name==='AbortError','Wrong abort'));
  check(!c.geometry.userData.releaseParent,'Interrupted queue retained the page');
  for(const mesh of [a,b,c]){
    mesh.geometry.dispose();mesh.material.map.dispose();mesh.material.dispose();
  }
}

async function litGrid(renderer,draw,style) {
  const n=6,xyz=[],corners=[],uv=[],charts=[],positions=[];
  for(let j=0;j<n;j++)for(let i=0;i<n;i++){
    const v=xyz.length/3;
    xyz.push(.08+.84*i/(n-1),.08+.84*j/(n-1),.45+.065*Math.sin(i)*Math.cos(j));
    if(i&&j)corners.push(v-n-1,v-n,v-1,v-1,v-n,v);
  }
  for(const v of corners)positions.push(...xyz.slice(v*3,v*3+3));
  for(let i=0;i<corners.length/3;i++){charts.push(i);uv.push(0,4,32);}
  const source={xyz:Float64Array.from(xyz),corners:Uint32Array.from(corners),
    charts:Uint32Array.from(charts),bary:Uint8Array.from(uv)};
  const parents=Uint32Array.from(charts);
  const first={extent:[1,1,1]};
  const codes=Int8Array.from({length:(corners.length-4*(n-1))/2},(_,i)=>[1,-1,0][i%3]);
  const a=refinePatch(source,codes,.012,charts.length+2*codes.length,first);
  const display=Float32Array.from(xyz),stage=nextParent(display,first);
  const fine=Int8Array.from({length:(a.corners.length-4*(n-1))/2},(_,i)=>i%19?0:i%2?-1:1);
  function packed(compact){
    const s={extent:first.extent,compact,prior:first.nonzero};
    const b=refinePatch(a,fine,.006,a.charts.length+2*fine.length,s);
    return packGpuPatch(parents,stage,b,s,2);
  }
  const group=new THREE.Group(),geometry=new THREE.BufferGeometry();
  geometry.setAttribute('position',new THREE.Float32BufferAttribute(positions,3));
  geometry.computeBoundingSphere();
  const makeMap=pitch=>{
    const w=8*pitch,bytes=new Uint8Array(w*w*4);
    for(let y=0;y<w;y++)for(let x=0;x<w;x++){
      bytes.set([35+x%pitch*8,50+y%pitch*5,45+(x*3+y*5)%125,255],(y*w+x)*4);
    }
    const map=new THREE.DataTexture(bytes,w,w);
    map.minFilter=map.magFilter=THREE.LinearFilter;map.needsUpdate=true;
    return map;
  };
  const maps=[6,4,10,18].map(makeMap);
  const page=new THREE.Mesh(geometry,new THREE.MeshBasicMaterial({map:maps[0]}));
  group.add(page);
  const bytes=new Uint8Array(2048*4);
  for(let i=0;i<corners.length;i++){
    const v=corners[i];
    bytes.set([120+v%12,241-v%8,70+v%50,158+v%70],i*4);
  }
  const field=new THREE.DataTexture(bytes,2048,1);
  field.needsUpdate=true;
  page.userData.lightField=field;
  const rig=createLighting(THREE,renderer,group,{azimuth:180,elevation:32,
    gainChroma:[.17,-.18],skyChroma:[-.02,.03]},{shadowSize:256,chromaRecovery:.04});
  rig.setVisible(true);
  await new Promise(done=>setTimeout(done,50));
  const light=rig.snapshot();
  check(light.shadowReady&&light.shadowDraws===1&&!light.shadowError,'Missing shadow '+JSON.stringify(light));
  await testShadowRecovery(renderer,group);
  const view=new THREE.PerspectiveCamera(36,1,.35,5);
  view.position.set(1.12,.83,1.26);view.lookAt(.5,.5,.45);
  const texture={width:144,height:144,resolution:16},fallback={width:80,height:80,resolution:8};
  let mean=0,peak=0,frames=0,diff=0;
  const changed=(a,b)=>{
    let sum=0;
    for(let i=0;i<a.length;i++)if(i%4!==3)sum+=Math.abs(a[i]-b[i]);
    return sum/(size*size*3);
  };
  let counts;
  for(const compactCharts of [false,true]){
    const width=compactCharts?32:48;
    page.material.map=maps[+compactCharts];
    page.userData.mvdLayout={triangles:charts.length,width,height:width,resolution:4,compactCharts};
    const make=(data,level)=>{
      const part=createGpuPatch(THREE,data,{level,page,texture,fallback,style});
      installLighting(part.mesh.material,rig,page,'gpu');
      return part;
    };
    const one=make(packGpuPatch(parents,display,a,first,1),1);
    const full=make(packed(false),2),small=make(packed(true),2);
    counts=[full.triangles,small.triangles];
    check(full.triangles>small.triangles&&small.sourceTriangles===full.triangles,'Compact draw count');
    const plain=draw(full,1,view);
    const recovery=rig.uniforms.mvlChromaRecovery;
    recovery.value=0;
    const untreated=draw(full,1,view);
    recovery.value=.04;
    check(changed(untreated,plain)>.01,'No chroma recovery in direct light');
    for(let i=0;i<plain.length;i+=4){
      const dy=.2126*(plain[i]-untreated[i])+.7152*(plain[i+1]-untreated[i+1])+.0722*(plain[i+2]-untreated[i+2]);
      check(Math.abs(dy)<1.05,'Chroma recovery changed brightness');
    }
    rig.set({mode:'original'});
    const original=draw(full,1,view);
    diff=Math.max(diff,changed(plain,original));
    rig.set({mode:'neutral',strength:0});
    check(changed(original,draw(full,1,view))===0,'Correction leaked at zero strength');
    rig.set({strength:1});
    const neutral=draw(full,1,view);
    const chroma=rig.uniforms.mvlChroma.value,previous=chroma.clone();
    chroma.set(0,0,0,0);
    const gray=draw(full,1,view);
    check(changed(neutral,gray)>.02,'No measured chroma response');
    for(let i=0;i<gray.length;i+=4){
      const shift=.2126*(gray[i]-neutral[i])+.7152*(gray[i+1]-neutral[i+1])+.0722*(gray[i+2]-neutral[i+2]);
      check(Math.abs(shift)<1.05,'Chroma changed neutral luminance');
    }
    chroma.copy(previous);
    let low=null;
    for(const power of [0,.25,.75,1,1.25,2]){
      rig.set({mode:'relit',power});
      const frame=draw(full,1,view);
      if(low)check(frame.every((n,i)=>n>=low[i]),'Power ramp darkened the surface');
      low=frame;
    }
    rig.set({power:1});
    check(changed(plain,draw(full,1,view))===0,'Lighting did not reset');
    for(const part of [full,small]){
      style.wire.value=.9;style.displaced.value=1;
      check(changed(draw(one,1,view),draw(part,0,view))<.5,'Wire swap at parent endpoint');
      style.wire.value=0;style.displaced.value=0;
    }
    for(const photo of [false,true]){
      if(photo)for(const part of [full,small]){
        part.setMaps({map:maps[3],kind:'detail'},{map:maps[2],kind:'fallback'});
      }
      let forward=null;
      for(const t of [0,.38,1,.38,0]){
        full.uniforms.photoBlend.value=small.uniforms.photoBlend.value=t;
        const normal=draw(full,t,view),reduced=draw(small,t,view);
        mean=Math.max(mean,changed(normal,reduced));frames++;
        let missing=0;
        for(let i=0;i<normal.length;i+=4)if((normal[i]===0)!==(reduced[i]===0))missing++;
        peak=Math.max(peak,missing);
        if(t===.38&&forward)check(changed(reduced,forward)===0,'Non-reversible lighting or chart');
        if(t===.38)forward=reduced;
      }
    }
    for(const part of [one,full,small])part.dispose();
  }
  check(mean<.3 && peak<=4 && diff>1,'Compact photo/lighting drift '+[mean,peak,diff]);
  rig.dispose();field.dispose();page.material.dispose();geometry.dispose();
  for(const map of maps)map.dispose();
  return {counts,frames,mean,peak,diff,shadows:light.shadowDraws};
}

async function checkEditDraw(draw,gpu,data,style,renderer,scene,camera){
  const original=gpu.mesh.geometry;
  function replacement(face){
    const corners=[0,0,65535,0,0,65535];
    return {
      remove:Uint32Array.of(face),anchors:Uint32Array.of(face,0,0,face,65535,0,face,0,65535),
      delta:Int32Array.of(0,0,2,0,0,2,0,0,2),
      faces:Uint32Array.of(0,1,2),sources:Uint32Array.of(face),uv:Uint16Array.from(corners),
      colors:Uint8Array.of(255,0,0,255,0,0,255,0,0),confidence:Uint8Array.of(255),
    };
  }
  const xyz=[0,1,2].map(i=>pullCorner(data,i).position);
  const point=[0,1].map(k=>Math.floor(size*xyz.reduce((s,p)=>s+p[k],0)/3));
  const before=pixel(draw(gpu),...point);
  const showConfidence={value:0};
  const options={step:.02,extent:[1,1,1],precision:true,showConfidence};
  function coverage(tint,base,label){
    showConfidence.value=1;
    equal(pixel(draw(gpu),...point),tint.map((x,k)=>.8*x*255+.2*base[k]),label,2);
    showConfidence.value=0;
  }
  const a=createEditView(THREE,gpu,replacement(0),options);
  const b=createEditView(THREE,gpu,replacement(1),options);
  const inspect={value:0};
  const compile=a.mesh.material.onBeforeCompile;
  a.mesh.material.customProgramCacheKey=()=> 'inspect-edit-position';
  a.mesh.material.onBeforeCompile=shader=>{
    compile(shader);
    shader.uniforms.checkEdit=inspect;
    shader.vertexShader='varying float checkDelta;\n'+shader.vertexShader.replace(
      '// MVD_VERTEX_AFTER_POSITION','checkDelta=mvdDelta.z*mvdEditAmount;');
    shader.fragmentShader='varying float checkDelta; uniform float checkEdit;\n'+shader.fragmentShader.replace(
      '// MVD_FRAGMENT_BEFORE_TINT','if(checkEdit>0.)diffuseColor.rgb=vec3(checkDelta*10.);');
  };
  // The scheduler normally runs between frames, outside the offscreen
  // render pass. Preparation must compile the actual draw variant.
  const target=renderer.getRenderTarget();
  renderer.setRenderTarget(null);
  await Promise.all([a.prepare(renderer,camera,scene),b.prepare(renderer,camera,scene)]);
  check(renderer.getRenderTarget()===null,'Preparation leaked a render target');
  check(!a.mesh.visible&&!b.mesh.visible&&gpu.mesh.geometry===original,'Preparation changed visibility');
  renderer.setRenderTarget(target);
  const prepared=renderer.info.programs.length;
  a.setAmount(.5);b.setAmount(1);
  equal(pixel(draw(gpu),...point),before.map((c,k)=>(c+(k===0?255:0))*.5),'Edit half blend',2);
  check(renderer.info.programs.length===prepared,'Edit compiled on the first visible frame');
  a.setAmount(1);
  equal(pixel(draw(gpu),...point),[255,0,0],'Measured color');
  coverage([.03,.82,.16],[255,0,0],'Sampled color coverage');
  b.dispose();
  equal(pixel(draw(gpu),...point),[255,0,0],'Disjoint edit retired');
  inspect.value=1;
  equal(pixel(draw(gpu),...point),[102,102,102],'Signed coarse displacement');
  const bytes=a.bytes;
  a.installPrecision({delta:Int32Array.of(0,0,9,0,0,9,0,0,9)},.005);
  check(a.bytes===bytes,'Precision update changed texture size');
  for(const [t,expected] of [[.5,108],[1,115],[0,102],[1,115]]){
    a.setPrecision(t);
    equal(pixel(draw(gpu),...point),[expected,expected,expected],'Low-bit morph '+t,1);
  }
  inspect.value=0;
  style.wire.value=1;
  draw(gpu);
  style.wire.value=0;
  a.setAmount(0);
  check(gpu.mesh.geometry===original,'Edit did not restore canonical draw');
  equal(pixel(draw(gpu),...point),before,'Edit reverse');
  a.dispose();
  check(gpu.mesh.children.length===0,'Leaked edit mesh');
  const hole=createEditView(THREE,gpu,{
    remove:Uint32Array.of(0),anchors:new Uint32Array(),sources:new Uint32Array(),
  },{showConfidence});
  await hole.prepare(renderer,camera,scene);
  const preparedOpening=renderer.info.programs.length;
  hole.setAmount(.35);
  equal(pixel(draw(gpu),...point),before,'Retiring triangle centroid');
  coverage([.95,.08,.4],before,'Opening coverage');
  check(renderer.info.programs.length===preparedOpening,'Opening compiled during transition');
  hole.setAmount(1);
  equal(pixel(draw({...gpu,triangles:gpu.triangles-1}),...point),[0,0,0],'Removed face');
  hole.setAmount(.35);
  equal(pixel(draw(gpu),...point),before,'Restored triangle centroid');
  hole.dispose();
  check(gpu.mesh.geometry===original,'Retired geometry did not reset');
  const shift=replacement(0);
  shift.colors.fill(0);shift.confidence.fill(0);
  const chartOnly=createEditView(THREE,gpu,shift,options);
  chartOnly.installPrecision({delta:Int32Array.of(0,0,9,0,0,9,0,0,9)},.005);
  for(const t of [.1,.65,1,.65,0]){
    chartOnly.setAmount(t);chartOnly.setPrecision(t);
    equal(pixel(draw(gpu),...point),before,'Zero-confidence edit changed chart exposure');
    if(t===1)coverage([.02,.65,.95],before,'Geometry-only coverage');
  }
  showConfidence.value=1;
  equal(pixel(draw(gpu),...point),before,'Inactive edits tinted the original patch');
  showConfidence.value=0;
  chartOnly.dispose();
}

function checkAreaColors(draw,style,page,one,two){
  style.area.value=1;
  const g=new THREE.BufferGeometry();
  const material=new THREE.MeshBasicMaterial({side:THREE.DoubleSide,toneMapped:false});
  installBaseWire(material,style);
  const mesh=new THREE.Mesh(g,material);
  mesh.frustumCulled=false;
  const pos=new THREE.BufferAttribute(new Float32Array(9),3);
  g.setAttribute('position',pos);
  // Reconstruct a known projected right triangle. Use very different
  // clip depths so a perspective-incorrect area varies across the face.
  const camera=new THREE.PerspectiveCamera(90,1,.1,10);
  const project=(x,z)=>((x/size)*2-1)*z;
  for(const [area,color] of [[.5,[.68,.13,.12]],[4,[.72,.43,.09]],
                            [16,[.08,.51,.32]],[256,[.11,.23,.66]]]){
    const span=Math.sqrt(2*area),left=80.5-span/3;
    for(const [k,d] of [.5,1.75,4].entries()){
      pos.setXYZ(k,project(left+(k===1?span:0),d),project(left+(k===2?span:0),d),-d);
    }
    pos.needsUpdate=true;
    const frame=draw({mesh,triangles:1},1,camera);
    equal(pixel(frame,80,80),color.map(x=>x*255),'Projected area '+area,2);
    if(area>=256){
      for(const pt of [[74,74],[75,89],[89,75]]){
        equal(pixel(frame,...pt),pixel(frame,80,80),'Nonuniform projected area',1);
      }
    }
  }
  // At a rung boundary the heatmap must show the outgoing parent.
  for(const obj of [page,one.mesh,two.mesh]){
    obj.scale.setScalar(.08333);
    obj.position.set(.45833,.45833,0);
  }
  for(const [a,b] of [[page,one],[one,two]]){
    const before=draw(a,1),after=draw(b,0);
    for(const [x,y] of [[92,93],[99,98],[95,96]]){
      equal(pixel(before,x,y),pixel(after,x,y),'Area changed at level boundary',2);
    }
  }
  for(const obj of [page,one.mesh,two.mesh]){
    obj.scale.setScalar(1);
    obj.position.set(0,0,0);
  }
  style.area.value=0;
  g.dispose();material.dispose();
}

async function testShadowRecovery(renderer,group){
  const prior=renderer.getRenderTarget(),auto=renderer.autoClear;
  const gl=renderer.getContext();
  let failures=1;
  const delegate={
    capabilities:renderer.capabilities,
    getRenderTarget:()=>renderer.getRenderTarget(),
    setRenderTarget:(...args)=>renderer.setRenderTarget(...args),
    getContext:()=>({
      FRAMEBUFFER:gl.FRAMEBUFFER,FRAMEBUFFER_COMPLETE:gl.FRAMEBUFFER_COMPLETE,
      isContextLost:()=>false,
      checkFramebufferStatus:id=>failures-- > 0 ? gl.FRAMEBUFFER_INCOMPLETE_ATTACHMENT : gl.checkFramebufferStatus(id),
    }),
    clear:(...args)=>renderer.clear(...args),
    render:(...args)=>renderer.render(...args),
    set autoClear(value){renderer.autoClear=value;},
    get autoClear(){return renderer.autoClear;},
  };
  const delay=ms=>new Promise(done=>setTimeout(done,ms));
  const rig=createLighting(THREE,delegate,group,{}, {shadowSize:512,shadowFadeMs:0});
  rig.setVisible(true);await delay(60);
  let s=rig.snapshot();
  check(s.shadowReady&&s.shadowRetries===1&&s.shadowDraws===1&&Math.max(...s.shadowSize)===256,
    'Incomplete shadow map did not downsize '+JSON.stringify(s));
  check(renderer.getRenderTarget()===prior&&renderer.autoClear===auto,'Lost render target during retry');
  for(let i=0;i<25;i++)rig.set({azimuth:i*3});
  check(rig.snapshot().shadowWeight===0,'Stale map on sun rotation');
  await delay(150);s=rig.snapshot();
  check(s.shadowDraws===2&&s.shadowReady&&s.azimuth===72&&s.shadowWeight>0,'Sun update was not coalesced');
  rig.set({power:.45});rig.set({strength:.35});
  check(rig.snapshot().shadowReady&&rig.snapshot().shadowDraws===2,'Unnecessary recast');
  failures=1;
  rig.set({azimuth:90});await delay(150);s=rig.snapshot();
  check(s.shadowError&&s.shadowWeight===0&&s.shadowBytes===0,'Failed map was retained');
  check(renderer.getRenderTarget()===prior&&renderer.autoClear===auto,'Lost render target after failed cast');
  rig.set({azimuth:92});await delay(150);s=rig.snapshot();
  check(!s.shadowError&&s.shadowReady&&s.shadowDraws===3,'Shadow did not recover');
  rig.set({azimuth:34});rig.dispose();await delay(125);
  check(rig.snapshot().shadowDraws===3&&rig.snapshot().shadowBytes===0,'Delayed cast after disposal');
}

try {
  document.body.textContent='WEBGL_PASS '+JSON.stringify(await run());
} catch (error) {
  document.body.textContent='WEBGL_FAIL '+error.stack;
}
