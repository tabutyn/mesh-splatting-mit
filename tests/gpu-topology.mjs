// Portable worker-side checks. No WebGL context or renderer is required.
import assert from 'node:assert/strict';
import {refinePatch} from '../web/multiview-refinement-codec.mjs';
import {nextParent,packGpuPatch,gpuPatchInfo,pullCorner} from '../web/multiview-gpu-data.mjs';
import {visibilityPages,baseDrawIndex,patchDrawIndex,submittedSplits,fallbackFaces,coverageStencil} from '../web/multiview-visibility.mjs';

{
  const reference={sha256:'b'.repeat(64),triangles:11};
  const binding={format:'MVO1',baseSha256:reference.sha256,baseTriangles:11,hidden:[0,3,4,8]};
  const pages=[{triangles:4},{triangles:1},{triangles:2},{triangles:4}];
  const [a,b,c,d]=visibilityPages(binding,reference,pages);
  const layered={...binding,format:'MVO2',requiresStencil:true,stencilLayers:3};
  assert.throws(()=>visibilityPages(layered,reference,pages),/stencil coverage/);
  for(const update of [{requiresStencil:false},{stencilLayers:1},{stencilLayers:9},{stencilLayers:1.25}]){
    assert.throws(()=>visibilityPages({...layered,...update},reference,pages,{stencil:true}),/MVO2/);
  }
  assert.deepEqual(visibilityPages(layered,reference,pages,{stencil:true}),[a,b,c,d]);
  assert.throws(()=>visibilityPages({...binding,requiresStencil:true},reference,pages),/invalid format/);
  assert.deepEqual([...a.hidden],[1,0,0,1]);
  assert.deepEqual([...b.hidden],[1]);
  assert.equal(c,null);
  assert.deepEqual([...d.hidden],[0,1,0,0]);
  const positions=new Uint16Array(36).fill(9);
  const uv=Uint16Array.from({length:24},(_,i)=>i);
  const reserve=fallbackFaces(a,positions,uv);
  assert.equal(fallbackFaces(null,positions,uv),null);
  assert.deepEqual([...reserve.uv],[0,1,2,3,4,5,18,19,20,21,22,23]);
  for(const count of [1,3])assert.throws(()=>fallbackFaces({...a,count},positions,uv),/MVO1/);
  for(const bit of [-1,0,3,256,.5])assert.throws(()=>coverageStencil({}, {}, true, bit),/MVO1/);
  assert.deepEqual([...baseDrawIndex(a,positions)],[3,4,5,6,7,8]);
  assert.deepEqual(reserve.positions,new Uint16Array(18).fill(9));
  assert.ok(positions.every((n,i)=>n===(i<9||i>=27?0:9)));
  for(const hidden of [[-1],[3,3],[1,.5],[11],[2,0],[null],{},undefined]){
    assert.throws(()=>visibilityPages({...binding,hidden},reference,pages),/MVO1/);
  }
  assert.throws(()=>visibilityPages(binding,{...reference,sha256:'0'.repeat(64)},pages),/wrong base/);
  assert.throws(()=>visibilityPages(binding,reference,pages.slice(0,2)),/incomplete/);
  for(const packed of [false,true]){
    const n=90001,width=packed?4096:4080,height=packed?360:798;
    const pitch=packed?4:6,columns=width/pitch,hidden=new Uint8Array(n);
    const uv=new Uint16Array(n*6);
    for(let i=0;i<n;i++){
      hidden[i]=i%7===1?1:0;
      const offset=(packed?.5:1.5)+.75*(i%5);
      uv[6*i]=Math.round((i%columns*pitch+offset)*(packed?4:65535/width));
      uv[6*i+1]=Math.round((Math.floor(i/columns)*pitch+offset)*(packed?4:65535/height));
    }
    const indices=patchDrawIndex({hidden},{width,height,triangles:n,compactCharts:packed},
      {uv,parents:Uint32Array.of(1)},n);
    assert.ok(indices instanceof Uint32Array);
    assert.equal(indices.length,(n-hidden.reduce((s,x)=>s+x,0))*3);
    assert.ok(indices.every((x,i)=>!hidden[Math.floor(x/3)]&&x%3===i%3));
  }
}

function base(vertices,triangles) {
  return {
    xyz:Float64Array.from(vertices.flat()),corners:Uint32Array.from(triangles.flat()),
    charts:Uint32Array.from(triangles,(_,i)=>i),bary:Uint8Array.from(triangles.flatMap(()=>[0,4,32])),
  };
}
function parents(mesh) {
  return Uint32Array.from(mesh.charts,i=>i*3+1);
}
function split(mesh,codes,options={}) {
  const motion={extent:[1,1,1],...options};
  const child=refinePatch(mesh,codes,options.step??.002,mesh.charts.length+2*codes.length,motion);
  return {child,motion};
}
const sign=(x,y)=>x<y?1:-1;
const pair=(x,y)=>x<y?[x,y].join('/'):[y,x].join('/');
function boundary(corners) {
  const halfEdges=new Map();
  for (let i=0;i<corners.length;i+=3) for(let k=0;k<3;k++) {
    const x=corners[i+k],y=corners[i+(k+1)%3],key=pair(x,y);
    assert.notEqual(x,y);
    if (!halfEdges.has(key)) halfEdges.set(key,[]);
    halfEdges.get(key).push(sign(x,y));
  }
  const open=[];
  for (const [edge,signs] of halfEdges) {
    if (signs.length===1) open.push([edge,signs[0]]);
    else assert.deepEqual(signs.sort(),[-1,1]);
  }
  return open.sort();
}

// All 8 choices of shared edge on the central face, including rotations of
// the one-edge and two-edge templates. Split IDs are shared across UV seams.
const points=[[0,0,0],[1,0,0],[0,1,0],[.5,-1,0],[1,1,0],[-1,.5,0]];
for (let mask=0;mask<8;mask++) {
  const triangles=[[0,1,2]];
  for (let k=0;k<3;k++) if (mask&(1<<k)) triangles.push([(k+1)%3,k,3+k]);
  const mesh=base(points,triangles);
  const codes=Int8Array.from(triangles.slice(1),(_,i)=>i===1?-1:1);
  const {child,motion}=split(mesh,codes);
  const data=packGpuPatch(parents(mesh),Float32Array.from(mesh.xyz),child,motion,1);
  const info=gpuPatchInfo(data);
  assert.equal(info.moved,triangles.length-1);
  const hidden=new Uint8Array(12);hidden[1]=1;
  const indices=patchDrawIndex({hidden},{triangles:hidden.length},data,info.triangles);
  assert.ok(indices.every(id=>pullCorner(data,id).parent!==1));
  const counts=submittedSplits(indices,data,info);
  assert.equal(counts.moved,triangles.length-1);
  assert.equal(counts.edges,triangles.length-1);
  assert.deepEqual(boundary(child.corners),boundary(mesh.corners));
  for (let i=0;i<info.triangles;i++) {
    const vertices=[0,1,2].map(k=>pullCorner(data,i*3+k));
    for (let k=0;k<3;k++) {
      const {id,position,displaced,inherited}=vertices[k];
      const a=vertices[(k+1)%3],b=vertices[(k+2)%3];
      const inheritedEdge=a.bary.some((x,n)=>x===0&&b.bary[n]===0);
      assert.equal(!!(inherited&(1<<k)),inheritedEdge);
      assert.equal(displaced,id>=points.length);
      assert.equal(position[2],Math.fround((codes[id-points.length]??0)*.002));
      assert.equal(pullCorner(data,3*i+k,0).position[2],0);
    }
  }
}
// A degree-three edge is never split, even inside a patch.
const junction=base(points,[[0,1,2],[1,0,3],[0,1,4]]);
assert.deepEqual(split(junction,[]).child.corners,junction.corners);

// A coarse shared step can round two valid, opposite-signed offsets up.
// Both endpoints pass the static winding test, but their path crosses a
// fold around t=.94. Sampling only the start, halfway and end misses it.
const sliver=base([
  [.6481489235843113,.14069680928586042,0],[0,0,0],[1,0,0],
  [.845887220791561,.7099523611199249,3],[.6481489235843113,-.8260978807545303,3],
],[[0,1,2],[1,0,3],[2,1,4]]);
const coarseStep=.44941345691596357,opposite=Int8Array.of(1,-1);
const staticEnd=refinePatch(sliver,opposite,coarseStep,7);
const staticStart=refinePatch(sliver,Int8Array.of(0,0),coarseStep,7);
function orientedAt(t){
  const value=i=>staticStart.xyz[i]*(1-t)+staticEnd.xyz[i]*t;
  return (value(16)*value(18)-value(15)*value(19))/sliver.xyz[1];
}
assert(orientedAt(0)>0 && orientedAt(.5)>0 && orientedAt(1)>1e-5);
assert(orientedAt(.94)<0);
for(const options of [{},{extent:[1,1,1]},{extent:[1,1,1],compact:true}]) {
  assert.throws(()=>refinePatch(sliver,opposite,coarseStep,7,options),/during transition/);
  assert.doesNotThrow(()=>refinePatch(sliver,opposite,.01,7,options));
}

// A tiny signed code can round away when normalized for the display. Its
// identity is still meaningful, including in the next level's parent mask.
for (const code of [-1,1]) {
  const parent=base(points,[[0,1,2],[1,0,3]]);
  const {child,motion}=split(parent,[code],{extent:[1,1,1e60]});
  assert(motion.delta.every(d=>d===0));
  const data=packGpuPatch(parents(parent),Float32Array.from(parent.xyz),child,motion,1);
  assert.equal(gpuPatchInfo(data).moved,1);
  assert(pullCorner(data,1).displaced);
  assert.deepEqual(pullCorner(data,1,0).position,pullCorner(data,1,1).position);
}

// Build curved L1 geometry with positive and negative residuals, then a
// much sparser L2. Check exact boundaries, including where L2 omits edges.
const vertices=[],triangles=[],n=9;
for(let y=0;y<n;y++) for(let x=0;x<n;x++) {
  const i=vertices.length;
  vertices.push([x/n,y/n,.2+.01*Math.sin(x+y)]);
  if(x&&y)triangles.push([i-n-1,i-n,i-1],[i-1,i-n,i]);
}
const mesh=base(vertices,triangles),display=Float32Array.from(mesh.xyz),ids=parents(mesh);
const edges1=(3*triangles.length-4*(n-1))/2;
const codes1=Int8Array.from({length:edges1},(_,i)=>[1,0,-1][i%3]);
const a=split(mesh,codes1);
const parent=nextParent(display,a.motion);
const edges2=(3*a.child.charts.length-4*(n-1))/2;
const codes2=Int8Array.from({length:edges2},(_,i)=>i%37?0:(i%2?1:-1));
const full=split(a.child,codes2,{prior:codes1});
const small=split(a.child,codes2,{prior:codes1,compact:true});
assert.deepEqual(small.child,full.child); // canonical geometry remains intact
const f=packGpuPatch(ids,parent,full.child,full.motion,2);
const s=packGpuPatch(ids,parent,small.child,small.motion,2);
const fi=gpuPatchInfo(f),si=gpuPatchInfo(s);
assert(si.compact && !fi.compact && si.omittedEdges>0);
assert.equal(si.sourceTriangles,fi.triangles);
assert.equal(si.sourceEdges,fi.edges);
assert.equal(si.moved,fi.moved);
assert.equal(si.triangles+2*si.omittedEdges,fi.triangles);
assert(si.bytes<fi.bytes && si.triangles<.6*fi.triangles);
assert.deepEqual(boundary(mesh.corners),boundary(small.motion.draw.corners));
assert.deepEqual(boundary(mesh.corners),boundary(full.child.corners));

function inspect(data,motion) {
  const {vertices,triangles}=gpuPatchInfo(data);
  const byParent=new Map(),area=new Float64Array(ids.length);
  const marked=new Set();
  for(let i=0;i<triangles;i++) {
    const original=new Set(),corners=[],uv=[];
    let affected=false;
    for(let k=0;k<3;k++) {
      const point=pullCorner(data,i*3+k);
      const {id,displaced}=point;
      const old=id<vertices,j=id-vertices;
      const endpoints=old?[id]:[motion.ends[2*j],motion.ends[2*j+1]];
      const moved=old?!!codes1[id-display.length/3]:motion.delta.slice(j*3,j*3+3).some(Boolean);
      assert.equal(displaced,moved);
      assert.equal(point.parent,ids[point.chart]);
      assert.equal(pullCorner(data,i*3+k,.5).displaced,moved);
      const label=old?id:pair(...endpoints);
      if (displaced)marked.add(label);
      if (moved&&!old)affected=true;
      for(const p of endpoints)original.add(p);
      corners.push([label,point.chart,point.bary,point.position,pullCorner(data,3*i+k,.4).position]);
      uv.push(point.bary);
    }
    const [u,v,w]=uv;
    const twiceArea=(v[1]-u[1])*(w[2]-u[2])-(v[2]-u[2])*(w[1]-u[1]);
    assert(twiceArea>0);
    area[corners[0][1]]+=twiceArea;
    assert.equal(original.size,3);
    // Reconstruct the shader's parent-corner identities independently
    // by intersecting the sets of actual endpoints. Each basis coordinate
    // should identify exactly one of the three immediate parent vertices.
    const ordered=[...original].map(()=>new Set(original));
    const vertex=pullCorner(data,3*i),mask=vertex.inherited;
    for(let k=0;k<3;k++){
      const {id}=pullCorner(data,3*i+k),j=id-vertices;
      const endpoints=j<0?[id]:[motion.ends[2*j],motion.ends[2*j+1]];
      const fixed=mask<2?(k+1)%3:[6,5,3].indexOf(mask);
      for(let slot=0;slot<3;slot++){
        const contributes=slot===k||(j>=0&&slot===fixed);
        for(const value of ordered[slot])if(endpoints.includes(value)!==contributes)ordered[slot].delete(value);
      }
    }
    let priorMask=0;
    for(let k=0;k<3;k++){
      assert.equal(ordered[k].size,1);
      const id=ordered[k].values().next().value;
      if(codes1[id-display.length/3])priorMask|=1<<k;
    }
    assert.equal(vertex.previousMask,priorMask);
    const key=[...original].sort().join(',');
    if(!byParent.has(key))byParent.set(key,{affected:false,faces:[]});
    byParent.get(key).faces.push(corners);
    byParent.get(key).affected||=affected;
  }
  assert(area.every(a=>a===1));
  return {byParent,marked};
}
const canonical=inspect(f,full.motion),compact=inspect(s,small.motion);
assert.deepEqual(canonical.marked,compact.marked);
assert.equal(canonical.byParent.size,a.child.charts.length);
assert.equal(compact.byParent.size,a.child.charts.length);
for(const [key,row] of canonical.byParent) {
  const draw=compact.byParent.get(key);
  assert.equal(draw.affected,row.affected);
  if(row.affected)assert.deepEqual(draw.faces,row.faces);
}
// Metadata packets are internal, but a malformed worker envelope must not
// trigger a large GPU upload or misstate the number of source faces.
for(const [slot,value] of [[0,0],[1,1],[6,1<<20],[7,1<<20],[8,fi.triangles-1],[9,0]]) {
  const info=s.info.slice();info[slot]=value;
  assert.throws(()=>gpuPatchInfo({...s,info}),/Invalid GPU patch/);
}
assert.throws(()=>pullCorner(s,si.triangles*3),/Invalid GPU patch/);

// Exercise a hole and a strongly nonuniform grid, including near-axis
// slivers. The topology is stable across mixed LODs and reversed movement.
const uneven=base(vertices.map(([x,y])=>[x**7,y**2,0]),
  triangles.filter((_,i)=>i!==38&&i!==39&&i!==54&&i!==55));
const edgeCount=m=>(m.corners.length-boundary(m.corners).length)/2;
const uneven1=Int8Array.from({length:edgeCount(uneven)},(_,i)=>[1,0,-1,0][i%4]);
const coarse=split(uneven,uneven1,{step:1e-9});
const baseIds=parents(uneven),xyz1=nextParent(Float32Array.from(uneven.xyz),coarse.motion);
const uneven2=Int8Array.from({length:edgeCount(coarse.child)},(_,i)=>i%53?0:i%2?1:-1);
const variants=[];
for(const compact of [false,true]){
  const b=split(coarse.child,uneven2,{step:5e-10,compact,prior:uneven1});
  const data=packGpuPatch(baseIds,xyz1,b.child,b.motion,2),info=gpuPatchInfo(data);
  assert.equal(info.compact,compact);
  assert.equal(info.moved,uneven2.filter(Boolean).length);
  assert.deepEqual(boundary((b.motion.draw??b.child).corners),boundary(uneven.corners));
  const markers=new Set();
  for(let i=0;i<info.triangles;i++){
    let forward;
    for(const t of [0,.27,.61,.94,1,.61,0]){
      const row=[0,1,2].map(k=>pullCorner(data,3*i+k,t));
      const [a,b,c]=row.map(v=>v.position);
      const area=(b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0]);
      assert(area>0);
      if(t===.61){
        if(forward)assert.deepEqual(row,forward);
        forward=row;
      }
      if(t===1)for(const p of row)if(p.displaced)markers.add(p.position.join('/'));
    }
  }
  variants.push(markers);
}
assert.deepEqual(variants[0],variants[1]);

// A 13-bit photo chart must not overlap either three-bit marker field.
const wide=base(points,Array.from({length:8192},()=>[0,1,2]));
const range=new Uint32Array(8192).map((_,i)=>i);
const wideData=packGpuPatch(range,Float32Array.from(wide.xyz),wide,{
  ends:new Uint32Array(),delta:new Float32Array(),inherited:new Uint8Array(8192).fill(7),
  previous:new Uint8Array(8192).fill(7),prior:new Int8Array(6).fill(-1),
},2);
for(const i of [0,1,255,256,4095,4096,8191]) {
  const corner=pullCorner(wideData,i*3);
  assert.equal(corner.chart,i);
  assert.equal(corner.parent,i);
  assert.equal(corner.inherited,7);
  assert.equal(corner.previousMask,7);
  assert(corner.displaced);
}
