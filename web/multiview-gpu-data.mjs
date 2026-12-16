// Worker-side representation only. The authenticated MVD1 bytes and their
// validation are identical for the expanded and vertex-pulling renderers.
const MAGIC = 0x4d565031; // MVP1
const INDEX = 0x3ffff;
const check = ok => { if (!ok) throw new Error('Invalid GPU patch'); };

// Use the same parent rounding at both rungs. At t=1 this is exactly the
// float32 sum the child shader will read as its parent at the next split.
function middle(a,b) {
  return Math.fround(Math.fround(a+b)*.5);
}

export function nextParent(parent, split) {
  const {ends,delta} = split;
  const xyz = new Float32Array(parent.length+delta.length);
  xyz.set(parent);
  for (let i=0;i<ends.length/2;i++) {
    const a=3*ends[2*i], b=3*ends[2*i+1];
    for (let k=0;k<3;k++) {
      xyz[parent.length+3*i+k] = middle(parent[a+k],parent[b+k])+delta[3*i+k];
    }
  }
  return xyz;
}

// One RGBA32UI texture. The triangle table stores three vertex references
// with base chart coordinates, a local photo ordinal, three inherited edge
// flags, current and previous displaced corners, and the page-local chart.
// It is followed by one texel per parent vertex, one per retained undirected
// split and one per nonzero displacement.
export function packGpuPatch(parents, parent, source, split, level) {
  const mesh=split.draw??source;
  const {ends,delta,inherited} = split;
  const count=mesh.charts.length, vertices=parent.length/3, edges=ends.length/2;
  const sourceTriangles=source.charts.length, sourceEdges=edges+(sourceTriangles-count)/2;
  const displacements=count+vertices+edges;
  check(vertices+edges<=INDEX+1 && parents.length<=8192 && count<=131072);
  const marked=new Uint8Array(vertices+edges);
  if (split.prior) marked.set(split.prior,vertices-split.prior.length);
  let moved=0;
  // Preserve the code's provenance even if the normalized vector is
  // smaller than the available floating point precision at this scale.
  for (let i=0;i<edges;i++) if (split.nonzero?.[i]??(delta[3*i]||delta[3*i+1]||delta[3*i+2])) {
    marked[vertices+i]=1;
    moved++;
  }
  const size=displacements+moved;
  const width=Math.min(512,2**Math.ceil(Math.log2(Math.sqrt(size))));
  const height=Math.ceil(size/width);
  const pull=new Uint32Array(width*height*4), floats=new Float32Array(pull.buffer);
  for (let i=0;i<count;i++) {
    const chart=mesh.charts[i];
    const j=3*i, p=4*i;
    const current=(marked[mesh.corners[j]]?1:0)|(marked[mesh.corners[j+1]]?2:0)|
      (marked[mesh.corners[j+2]]?4:0);
    pull[p]   = mesh.corners[j]   | mesh.bary[j]<<18   | (chart&255)<<24;
    pull[p+1] = mesh.corners[j+1] | mesh.bary[j+1]<<18 | (chart>>>8)<<24 | (split.previous?.[i]??0)<<29;
    pull[p+2] = mesh.corners[j+2] | mesh.bary[j+2]<<18 | inherited[i]<<24 | current<<27;
    pull[p+3] = parents[chart];
  }
  for (let i=0;i<vertices;i++) {
    const p=4*(count+i);
    for (let k=0;k<3;k++) {
      const x=parent[3*i+k];
      check(Number.isFinite(x));
      floats[p+k]=x;
    }
  }
  let next=displacements;
  for (let i=0;i<edges;i++) {
    const p=4*(count+vertices+i);
    pull[p]=ends[2*i];
    pull[p+1]=ends[2*i+1];
    if (marked[vertices+i]) {
      pull[p+2]=next;
      for (let k=0;k<3;k++) floats[next*4+k]=delta[3*i+k];
      next++;
    }
  }
  const info=new Uint32Array([MAGIC,level,count,vertices,edges,moved,width,height,sourceTriangles,sourceEdges]);
  return {parents,pull,info};
}

// Validate the in-process transfer envelope before allocating a GPU texture.
// This helper expects the decoder's result, never raw, untrusted wire bytes.
export function gpuPatchInfo({parents,pull,info}) {
  check(parents instanceof Uint32Array && parents.length && parents.length<=8192 &&
    pull instanceof Uint32Array && info instanceof Uint32Array && info.length===10);
  const [magic,level,triangles,vertices,edges,moved,width,height,sourceTriangles,sourceEdges]=info;
  const size=triangles+vertices+edges+moved;
  const omittedEdges=sourceEdges-edges;
  check(magic===MAGIC && (level===1||level===2) &&
    vertices>0 && vertices+sourceEdges<=INDEX+1 && moved<=edges &&
    omittedEdges>=0 && (level===2||omittedEdges===0) && sourceTriangles===triangles+2*omittedEdges &&
    triangles>=parents.length+2*edges && sourceTriangles<=parents.length*4**level &&
    width>0 && width<=512 && !(width&(width-1)) && height>0 && height<=1024 &&
    Math.ceil(size/width)===height && pull.length===width*height*4);
  return {level,triangles,vertices,edges,moved,width,height,bytes:pull.byteLength,
    sourceTriangles,sourceEdges,omittedEdges,compact:omittedEdges>0};
}

export function gpuTransfers(patch) {
  gpuPatchInfo(patch);
  return [patch.parents.buffer,patch.pull.buffer,patch.info.buffer];
}

// Reference evaluation for picking, inspection and GPU parity tests. No
// expanded arrays are retained or needed in the normal rendering path.
export function pullCorner(data,corner,amount=1) {
  const {vertices,triangles}=gpuPatchInfo(data);
  const {pull}=data;
  check(Number.isInteger(corner) && corner>=0 && corner<triangles*3 &&
    Number.isFinite(amount) && amount>=0 && amount<=1);
  const floats=new Float32Array(pull.buffer,pull.byteOffset,pull.length);
  const f=Math.floor(corner/3)*4, packed=pull[f+corner%3], id=packed&INDEX;
  const chart=(pull[f]>>>24) | (((pull[f+1]>>>24)&31)<<8);
  const parent=pull[f+3], u=((packed>>>18)&7)/4, v=((packed>>>21)&7)/4;
  const p=4*(triangles+id), position=[];
  for (let k=0;k<3;k++) {
    if (id<vertices) {
      position.push(floats[p+k]);
    } else {
      const a=floats[4*(triangles+pull[p])+k], b=floats[4*(triangles+pull[p+1])+k];
      const d=pull[p+2] ? floats[4*pull[p+2]+k] : 0;
      position.push(Math.fround(middle(a,b)+Math.fround(d*Math.fround(amount))));
    }
  }
  return {position,id,chart,parent,bary:[1-u-v,u,v],inherited:(pull[f+2]>>>24)&7,
    displaced:!!(pull[f+2]&(1<<(27+corner%3))),previousMask:pull[f+1]>>>29};
}
