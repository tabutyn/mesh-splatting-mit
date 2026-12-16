// Optional, opaque replacement geometry. The canonical patch retains its
// records, atlas and original index for the entire lifetime of an edit.
import {compilePullShader,patchRenderTarget} from './multiview-gpu.mjs';

const check=(ok,message)=>{if(!ok)throw Error('MVD2: '+message);};
const owners=new WeakMap();

const vertex=`
uniform highp usampler2D mvdEditRecords;
uniform highp int mvdEditRowBits;
uniform float mvdEditAmount;
uniform float mvdPrecisionAmount;
uniform vec3 mvdStep;
varying vec4 mvdEditColor;
varying float mvdConfidence;

uvec4 mvdEditRead(int i) {
  int mask=(1<<mvdEditRowBits)-1;
  return texelFetch(mvdEditRecords,ivec2(i & mask,i>>mvdEditRowBits),0);
}

vec3 mvdWeights(uint pair) {
  vec2 bc=vec2(uvec2(pair,pair>>16u)&65535u)/65535.;
  return vec3(1.-bc.x-bc.y,bc);
}

vec3 mvdAnchor(uvec4 tri,vec3 w) {
  uvec3 id=tri.xyz&0x3ffffu;
  return mvdPosition(int(id.x))*w.x + mvdPosition(int(id.y))*w.y + mvdPosition(int(id.z))*w.z;
}

vec2 mvdEditUv(vec4 spec,int face,int chart,vec2 st) {
  vec2 lo=mvdChart(spec,face,chart,uvec2(0u));
  vec2 hi=mvdChart(spec,face,chart,uvec2(4u));
  return mix(lo,hi,st);
}
`;
const begin=`
int mvdEditFace=(gl_VertexID/3)*2;
int mvdEditCorner=gl_VertexID%3;
uvec4 mvdEditTri=mvdEditRead(mvdEditFace);
uvec4 mvdEditChart=mvdEditRead(mvdEditFace+1);
int mvdEditId=int(mvdEditTri[mvdEditCorner]);
uvec4 mvdEditVertex=mvdEditRead(mvdEditId);
uvec4 mvdCode=mvdEditRead(mvdEditId+1);
// Each signed fine correction stays in the spare six bits of this texel.
vec3 mvdResidual=vec3((uvec3(mvdCode.w)>>uvec3(0u,2u,4u))&3u)-2.;
vec3 mvdDelta=(vec3(ivec3(mvdCode.xyz))+mvdResidual*(.25*mvdPrecisionAmount))*mvdStep;
vec3 transformed=mvdAnchor(mvdRead(int(mvdEditVertex.x)),mvdWeights(mvdEditVertex.y))
  + mvdDelta*mvdEditAmount;

// Anchor and photo provenance are independent. A vertex shared by two
// triangles can have different UVs on either side of an atlas seam.
uvec4 mvdTri=mvdRead(int(mvdEditTri.w));
vec3 mvdSourceWeights=mvdWeights(mvdEditChart[mvdEditCorner]);
int mvdBaseFace=int(mvdTri.w);
int mvdChartIndex=int((mvdTri.x>>24u) | (((mvdTri.y>>24u)&31u)<<8u));
vec2 mvdST=.25*vec2(dot(mvdSourceWeights,vec3((mvdTri.xyz>>18u)&7u)),
                      dot(mvdSourceWeights,vec3((mvdTri.xyz>>21u)&7u)));
vec3 mvdBaseBary=vec3(1.-mvdST.x-mvdST.y,mvdST);
vMapUv=mvdEditUv(mvdMapLayout,mvdBaseFace,mvdChartIndex,mvdST);
mvdPreviousUv=mvdEditUv(mvdPreviousLayout,mvdBaseFace,mvdChartIndex,mvdST);
mvdBaseUv=mvdEditUv(mvdBaseLayout,mvdBaseFace,mvdChartIndex,mvdST);
vec3 rgb=vec3((uvec3(mvdEditVertex.z)>>uvec3(0u,8u,16u)) & 255u)/255.;
float measured=any(notEqual(mvdDelta,vec3(0.)))?1.:0.;
mvdEditColor=vec4(mix(rgb/12.92,pow((rgb+.055)/1.055,vec3(2.4)),greaterThan(rgb,vec3(.04045))),
                  float(mvdEditChart.w>>8u)/255.*mvdEditAmount*measured);
mvdEditColor.rgb*=mvdEditColor.a;
mvdConfidence=float(mvdEditChart.w>>8u)/255.;
// MVD_VERTEX_AFTER_POSITION
`;
// A supported opening does not need an encoded copy of its old surface.
// One texel gives four canonical triangle ordinals. Shrink each projected
// footprint in place, then stop drawing it altogether at the endpoint.
const shrink=`
int mvdEditFace=gl_VertexID/3;
uvec4 mvdTri=mvdRead(int(mvdEditRead(mvdEditFace/4)[mvdEditFace%4]));
vec3 mvdSourceWeights=vec3(0.);
mvdSourceWeights[gl_VertexID%3]=1.;
vec3 transformed=mvdAnchor(mvdTri,mix(mvdSourceWeights,vec3(1./3.),mvdEditAmount));
int mvdBaseFace=int(mvdTri.w);
int mvdChartIndex=int((mvdTri.x>>24u) | (((mvdTri.y>>24u)&31u)<<8u));
uint corner=mvdTri[gl_VertexID%3];
uvec2 q=uvec2(corner>>18u,corner>>21u)&7u;
vMapUv=mvdChart(mvdMapLayout,mvdBaseFace,mvdChartIndex,q);
mvdPreviousUv=mvdChart(mvdPreviousLayout,mvdBaseFace,mvdChartIndex,q);
mvdBaseUv=mvdChart(mvdBaseLayout,mvdBaseFace,mvdChartIndex,q);
mvdEditColor=vec4(0.);
mvdConfidence=-1.;
`;
const wire=`
mvdParentWire=mvdSourceWeights;
uint mvdCurrentMask=mvdPrecisionAmount>0. ? (mvdEditChart.w>>3u) : mvdEditChart.w;
mvdMarked=(((mvdTri.z>>27u)&7u)<<3u) | (mvdCurrentMask&7u);
`;
const fragment=`
varying vec4 mvdEditColor;
uniform float mvdEditPhotoWeight;
varying float mvdConfidence;
uniform float mvdShowConfidence;
`;
const shade=`
diffuseColor.rgb=diffuseColor.rgb*(1.-mvdEditColor.a*mvdEditPhotoWeight)+mvdEditColor.rgb*mvdEditPhotoWeight;
if(mvdShowConfidence>0.5) {
  // The stored byte weights sampled color. Zero still represents a measured
  // geometry edit and says nothing about the quality of its reconstruction.
  vec3 tint=mvdConfidence<0.?vec3(.95,.08,.4):
            mvdConfidence>0.?vec3(.03,.82,.16):vec3(.02,.65,.95);
  diffuseColor.rgb=mix(diffuseColor.rgb,tint,.8);
}
// MVD_FRAGMENT_BEFORE_TINT
`;

// Preserve a permanent visibility mask. Read original corner ordinals,
// never the re-ordered draw positions, when resolving an edit's face IDs.
function membership(geometry,count){
  const ids=geometry.index?.array;
  const {start,count:length}=geometry.drawRange;
  const end=Math.min(ids?.length??3*count,start+length);
  check(start%3===0&&end%3===0&&start<=end,'partial parent triangle');
  const visible=new Uint8Array(count);
  if(!ids)visible.fill(1,start/3,end/3);
  else for(let i=start;i<end;i+=3){
    const a=ids[i];
    check(a%3===0&&a<3*count&&ids[i+1]===a+1&&ids[i+2]===a+2,'invalid parent index');
    visible[a/3]=1;
  }
  return visible;
}

// All batches address the same canonical faces. Maintain one filtered
// draw even if batches arrive out of order or reverse independently.
function owner(THREE,parent,count){
  const original=parent.geometry,visible=membership(original,count);
  const claims=new Uint8Array(count);
  let filtered=null,entries=0,hidden=0;
  function reserve(ids){
    for(const id of ids)check(!claims[id],'overlapping edits');
    let removed=0;
    for(const id of ids)removed+=visible[id];
    if(removed&&!filtered){
      const Index=count*3<=65535?Uint16Array:Uint32Array;
      const attr=new THREE.BufferAttribute(new Index(count*3),1);
      attr.setUsage(THREE.DynamicDrawUsage);
      filtered=new THREE.BufferGeometry();
      filtered.setIndex(attr);
      filtered.boundingSphere=original.boundingSphere;
    }
    for(const id of ids)claims[id]=1;
    entries++;
    return removed;
  }
  function toggle(ids,enable){
    if(!ids.length)return;
    for(const id of ids){
      claims[id]=enable?2:1;
      hidden+=visible[id]*(enable?1:-1);
    }
    if(!hidden){parent.geometry=original;return;}
    const index=filtered.index;
    let p=0;
    for(let i=0;i<count;i++)if(visible[i]&&claims[i]!==2){
      index.array[p++]=3*i;index.array[p++]=3*i+1;index.array[p++]=3*i+2;
    }
    index.needsUpdate=true;
    filtered.setDrawRange(0,p);
    parent.geometry=filtered;
  }
  function release(ids){
    for(const id of ids)claims[id]=0;
    if(--entries)return;
    owners.delete(parent);
    filtered?.dispose();
  }
  return {visible,reserve,toggle,release,
    get indexBytes(){return filtered?.index.array.byteLength??0;},
    originalBytes:original.index?.array.byteLength??0};
}

// Two RGBA32UI texels per visible face and per shared measured vertex.
// The shader reads each anchor directly from the parent's existing texture.
// No expanded CPU or GPU copy of the parent vertex positions is required.
function pack(batch,visible,step,extent,limit,precision){
  const {remove,anchors,delta,faces,sources,uv,colors,confidence}=batch;
  const n=anchors.length/3,f=sources.length;
  check(remove.every((id,i)=>id<visible.length&&(!i||remove[i-1]<id)),'invalid removed face');
  if(!f&&!n&&!precision){
    const deleted=remove.filter(id=>visible[id]);
    check(deleted.length,'no visible removals');
    const width=Math.max(1,Math.min(512,2**Math.ceil(Math.log2(Math.sqrt(deleted.length/4)))));
    const height=Math.ceil(deleted.length/(4*width));
    check(width<=limit&&height<=limit,'removal texture exceeds device limit');
    const records=new Uint32Array(width*height*4);
    records.set(deleted);
    return {records,width,height,added:deleted.length,n,removal:true};
  }
  check(Number.isSafeInteger(n)&&n>0&&f>0&&delta.length===3*n&&colors.length===3*n&&
    faces.length===3*f&&uv.length===6*f&&confidence.length===f,'invalid edit arrays');
  check(Number.isFinite(step)&&step>0&&extent?.length===3&&
    extent.every(x=>Number.isFinite(x)&&x>=0),'invalid displacement scale');
  let added=0;
  for(const id of sources){
    check(id<visible.length,'invalid source face');
    added+=visible[id];
  }
  check(added>0,'no visible edits');
  const size=2*(added+n);
  const width=Math.min(1024,2**Math.ceil(Math.log2(Math.sqrt(size))));
  const height=Math.ceil(size/width);
  check(width<=limit&&height<=limit,'edit texture exceeds device limit');
  const records=new Uint32Array(width*height*4);
  const scale=Array.from(extent,x=>Math.fround(step/(x||1)));
  check(scale.every(x=>Number.isFinite(x)&&x>0),'invalid normalized scale');
  const moved=new Uint8Array(n);
  for(let i=0;i<n;i++){
    const p=8*(added+i),j=i*3;
    check(anchors[j]<visible.length&&anchors[j+1]+anchors[j+2]<=65535,'invalid vertex anchor');
    records[p]=anchors[j];
    records[p+1]=anchors[j+1]|(anchors[j+2]<<16);
    records[p+2]=colors[j]|(colors[j+1]<<8)|(colors[j+2]<<16);
    for(let k=0;k<3;k++){
      records[p+4+k]=delta[j+k];
      check(Number.isFinite(Math.fround(scale[k]*delta[j+k])),'invalid displacement');
      if(delta[j+k])moved[i]=1;
    }
  }
  let p=0;
  for(let i=0;i<f;i++){
    if(!visible[sources[i]])continue;
    records[p+3]=sources[i];
    records[p+7]=confidence[i]<<8;
    for(let k=0;k<3;k++){
      const j=i*3+k,id=faces[j];
      check(id<n&&uv[2*j]+uv[2*j+1]<=65535,'invalid edit corner');
      records[p+k]=2*(added+id);
      records[p+4+k]=uv[2*j]|(uv[2*j+1]<<16);
      records[p+7]|=moved[id]<<k;
    }
    p+=8;
  }
  return {records,width,height,added,n,scale};
}

/** Attach one validated, decoded edit batch. step and extent are in the
 * same world units as MVD1. Call setAmount after updating the parent, and
 * dispose this view before disposing the parent. No data is fetched here. */
export function createEditView(THREE,gpu,batch,{
  step,extent,maxTextureSize=4096,photoWeight=1,precision=false,showConfidence={value:0},
}={}){
  const parent=gpu.mesh;
  check(gpu.triangles===gpu.sourceTriangles&&
    gpu.uniforms?.mvdRecords?.value,'expected a canonical GPU patch');
  check(Number.isFinite(photoWeight)&&photoWeight>=0&&photoWeight<=1,'invalid photo weight');
  const state=owners.get(parent)??owner(THREE,parent,gpu.triangles);
  const {records:array,width,height,added,n,scale,removal=false}=pack(batch,state.visible,step,extent,maxTextureSize,precision);
  const ids=batch.remove.slice();
  const removed=state.reserve(ids);
  const records=new THREE.DataTexture(array,width,height,THREE.RGBAIntegerFormat,THREE.UnsignedIntType);
  records.internalFormat='RGBA32UI';
  records.minFilter=records.magFilter=THREE.NearestFilter;
  records.generateMipmaps=records.flipY=false;
  records.needsUpdate=true;
  const geometry=new THREE.BufferGeometry();
  geometry.setDrawRange(0,added*3);
  geometry.boundingSphere=parent.geometry.boundingSphere;
  const material=parent.material.clone();
  const amount={value:0},fine={value:0};
  const uniforms={...gpu.uniforms,mvdWirePhase:amount,mvdEditAmount:amount,
    mvdEditPhotoWeight:{value:photoWeight},mvdEditRecords:{value:records},
    mvdPrecisionAmount:fine,mvdStep:{value:scale},mvdShowConfidence:showConfidence,
    mvdEditRowBits:{value:Math.log2(width)}};
  material.customProgramCacheKey=()=>removal?'mvd-shrink-1':'mvd-edit-1';
  material.onBeforeCompile=shader=>compilePullShader(shader,uniforms,{
    vertex,begin:removal?shrink:begin,fragment,shade,
    wire:removal?'mvdMarked=(mvdTri.z>>27u)&7u;':wire,
  });
  const mesh=new THREE.Mesh(geometry,material);
  mesh.name='MVD2-'+parent.name;
  mesh.visible=mesh.frustumCulled=false;
  mesh.onBeforeRender=()=>{material.map=parent.material.map;};
  parent.add(mesh);
  owners.set(parent,state);
  let disposed=false,ready=false,preparing=0;
  // Compile while the original draw is still complete. In particular the
  // removal program must be ready *before* the backing surface settles.
  // compileAsync captures the pass synchronously, then polls the driver.
  async function prepare(renderer,camera,scene){
    check(!disposed,'disposed edit view');
    if(!renderer.compileAsync||!camera)return;
    if(!scene){
      scene=parent;
      while(scene.parent)scene=scene.parent;
    }
    const previous=renderer.getRenderTarget();
    const target=patchRenderTarget(renderer,scene);
    const face=renderer.getActiveCubeFace?.(),mip=renderer.getActiveMipmapLevel?.();
    preparing++;
    try{
      let pending;
      try{
        if(target!==previous)renderer.setRenderTarget(target);
        pending=renderer.compileAsync(mesh,camera,scene);
      }finally{
        if(target!==previous)renderer.setRenderTarget(previous,face,mip);
      }
      await pending;
      check(!disposed,'disposed edit view');
    }finally{
      // Three polls the material's currentProgram until linking completes.
      // A camera change can detach this edit in the middle of that poll.
      if(--preparing===0&&disposed)material.dispose();
    }
  }
  function installPrecision({delta},fineStep){
    check(!disposed&&precision&&!ready&&delta.length===3*n&&fineStep===step/4,
      'invalid precision target');
    const low=new Uint8Array(n);
    for(let i=0;i<n;i++){
      const p=8*(added+i)+4;
      for(let k=0;k<3;k++){
        const code=delta[3*i+k]-4*(array[p+k]|0)+2;
        check(Number.isInteger(code)&&code>=0&&code<=3,'invalid precision displacement');
        low[i]|=code<<(2*k);
      }
    }
    for(let i=0;i<n;i++)array[8*(added+i)+7]=low[i];
    for(let i=0;i<added;i++){
      const p=8*i;
      for(let k=0;k<3;k++){
        const j=3*(array[p+k]/2-added);
        if(delta[j]||delta[j+1]||delta[j+2])array[p+7]|=1<<(k+3);
      }
    }
    records.needsUpdate=true;
    ready=true;
  }
  function setPrecision(t){
    check(!disposed&&ready&&Number.isFinite(t)&&t>=0&&t<=1,'invalid precision transition');
    fine.value=t;
  }
  function setAmount(t){
    check(!disposed&&Number.isFinite(t)&&t>=0&&t<=1,'invalid edit transition');
    if((amount.value>0)!==(t>0))state.toggle(ids,t>0);
    amount.value=t;
    mesh.visible=t>0&&(!removal||t<1);
    material.map=parent.material.map;
  }
  function dispose(){
    if(disposed)return;
    setAmount(0);
    disposed=true;
    state.release(ids);
    mesh.removeFromParent();
    geometry.dispose();records.dispose();
    if(!preparing)material.dispose();
  }
  return {mesh,records,prepare,setAmount,installPrecision,setPrecision,dispose,bytes:array.byteLength,removed,added,removal,
    get deltaTriangles(){return (mesh.visible?added:0)-(amount.value>0?removed:0);},
    get sharedBytes(){return state.indexBytes+state.originalBytes;},
    get precisionAmount(){return fine.value;},get amount(){return amount.value;}};
}
