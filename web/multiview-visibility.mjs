// Optional MVO1 or MVO2 mask. The trusted manifest supplies the exact
// base digest and sorted, global face IDs. Never renumber charts or edges:
// the same IDs address photographs, residuals and the cached parent topology.
const check=(ok,what)=>{if(!ok)throw Error('MVO1: '+what);};

export function visibilityPages(spec,base,pages,{stencil=false}={}) {
  if(spec==null)return pages.map(()=>null);
  if(spec.format==='MVO2'){
    if(stencil!==true||spec.requiresStencil!==true||!Number.isSafeInteger(spec.stencilLayers)||
       spec.stencilLayers<2||spec.stencilLayers>8)throw Error('MVO2: stencil coverage required');
  }else check(spec.format==='MVO1'&&!spec.requiresStencil,'invalid format');
  check(typeof base?.sha256==='string'&&/^[0-9a-f]{64}$/.test(base.sha256)&&
    spec.baseSha256===base.sha256&&spec.baseTriangles===base.triangles,'wrong base');
  check(Array.isArray(spec.hidden)&&Number.isSafeInteger(base.triangles)&&base.triangles>0&&
    spec.hidden.length<base.triangles,'invalid face count');
  let last=-1;
  for(const id of spec.hidden){
    check(Number.isSafeInteger(id)&&id>last&&id<base.triangles,'invalid face ID');
    last=id;
  }
  let first=0,index=0;
  const result=pages.map(({triangles})=>{
    check(Number.isSafeInteger(triangles)&&triangles>0&&first+triangles<=base.triangles,
      'invalid page count');
    const next=first+triangles,start=index;
    while(index<spec.hidden.length&&spec.hidden[index]<next)index++;
    let mask=null;
    if(index!==start){
      const hidden=new Uint8Array(triangles);
      for(let i=start;i<index;i++)hidden[spec.hidden[i]-first]=1;
      mask={hidden,count:index-start};
    }
    first=next;
    return mask;
  });
  check(first===base.triangles&&index===spec.hidden.length,'incomplete pages');
  return result;
}

function indices(count,hidden,visible) {
  // Reserve 0xffff on WebGL2 for fixed primitive restart.
  const Index=count*3<=65535?Uint16Array:Uint32Array;
  const out=new Index((count-hidden)*3);
  let j=0;
  for(let i=0;i<count;i++)if(visible(i)){
    const k=i*3;
    out[j++]=k;out[j++]=k+1;out[j++]=k+2;
  }
  check(j===out.length,'inconsistent visibility count');
  return out;
}

// Expanded base corners belong to exactly one face. Flatten rejected triples
// in this draw copy only, so an unindexed shadow pass cannot cast a ghost.
// The indexed source used for the hierarchy must remain untouched.
export function baseDrawIndex(mask,positions) {
  if(!mask)return null;
  const n=mask.hidden.length;
  check(positions.length===n*9,'invalid expanded page');
  return indices(n,mask.count,i=>{
    if(!mask.hidden[i])return true;
    positions.fill(0,i*9,i*9+9);
    return false;
  });
}

// Call before baseDrawIndex flattens rejected corners in the caster buffer.
// The sparse copy keeps its original chart addresses, so it needs neither
// a second atlas nor any of the streamed child records.
export function fallbackFaces(mask,positions,uv) {
  if(!mask?.count)return null;
  const {hidden,count}=mask;
  check(Number.isSafeInteger(count)&&count>0&&count<=hidden.length&&
    positions.length===hidden.length*9&&uv.length===hidden.length*6,'invalid fallback page');
  const xyz=new positions.constructor(count*9);
  const charts=new uv.constructor(count*6);
  let j=0;
  for(let i=0;i<hidden.length;i++)if(hidden[i]){
    check(j<count,'too many fallback faces');
    xyz.set(positions.subarray(i*9,i*9+9),j*9);
    charts.set(uv.subarray(i*6,i*6+6),j*6);
    j++;
  }
  check(j===count,'too few fallback faces');
  return {positions:xyz,uv:charts};
}

// Reserve one cleared stencil bit. Every ordinary opaque surface marks
// pixels that pass its depth test. Draw the sparse fallback AFTER these,
// with a depth test and normal depth writes of its own. This also resolves
// multiple fallback surfaces in depth order without touching the bit.
export function coverageStencil(THREE,material,fallback=false,bit=1) {
  check(Number.isInteger(bit)&&bit>0&&bit<=128&&!(bit&(bit-1)),'invalid stencil bit');
  material.stencilWrite=true;
  material.stencilWriteMask=bit;
  material.stencilFuncMask=bit;
  material.stencilRef=fallback?0:bit;
  material.stencilFunc=fallback?THREE.EqualStencilFunc:THREE.AlwaysStencilFunc;
  material.stencilFail=material.stencilZFail=THREE.KeepStencilOp;
  material.stencilZPass=fallback?THREE.KeepStencilOp:THREE.ReplaceStencilOp;
  return material;
}

// A later compositing pass can obscure otherwise valid coverage. Clear
// the bit where that boundary is nearer, preserving color and depth so
// the reserve still has to pass the ordinary nearest-surface test.
export function coverageBoundary(THREE,material,bit=1) {
  coverageStencil(THREE,material,false,bit);
  material.stencilRef=0;
  material.colorWrite=false;
  material.depthWrite=false;
  material.depthTest=true;
  material.depthFunc=THREE.LessDepth;
  return material;
}

// The GPU representation records the page-local parent explicitly. For
// expanded patches, recover that ID from an original, unmodified base UV.
// Both encodings leave a gutter, including at quarter-texel midpoints.
export function patchDrawIndex(mask,layout,data,count) {
  if(!mask||!data.parents.some(p=>mask.hidden[p]))return null;
  const {hidden}=mask;
  check(Number.isSafeInteger(count)&&count>0&&count<=131072&&
    hidden.length===layout.triangles,'invalid patch');
  const packed=layout.compactCharts,pitch=packed?4:6;
  const columns=Math.floor(layout.width/pitch);
  const sx=packed?1/16:layout.width/(65535*pitch);
  const sy=packed?1/16:layout.height/(65535*pitch);
  const {pull,uv}=data;
  check(pull?pull instanceof Uint32Array&&pull.length>=4*count:
    uv instanceof Uint16Array&&uv.length===6*count&&columns>0,'missing parent addresses');
  const visible=i=>{
    const id=pull?pull[i*4+3]:Math.floor(uv[i*6]*sx)+Math.floor(uv[i*6+1]*sy)*columns;
    check(id<hidden.length,'invalid parent ID');
    return !hidden[id];
  };
  let removed=0;
  for(let i=0;i<count;i++)if(!visible(i))removed++;
  return indices(count,removed,visible);
}

// Count only split vertices referenced by submitted triangles. An edge on
// the boundary of an excluded face can still serve its retained neighbor.
export function submittedSplits(drawIndex,data,info) {
  if(!drawIndex)return {edges:info.edges,moved:info.moved};
  const referenced=new Uint8Array(info.edges);
  let edges=0,moved=0;
  for(const corner of drawIndex){
    const record=4*Math.floor(corner/3);
    const id=(data.pull[record+corner%3]&0x3ffff)-info.vertices;
    if(id<0||referenced[id])continue;
    check(id<info.edges,'invalid split ordinal');
    referenced[id]=1;edges++;
    moved+=Number(data.pull[(info.triangles+info.vertices+id)*4+2]!==0);
  }
  return {edges,moved};
}
