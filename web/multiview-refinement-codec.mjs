// MVD1 contains only the new displacements for each level. Its vertex IDs
// come from MVM1's original indexed topology, before expansion for rendering.
function check(ok,message){
  if(!ok)throw new Error('MVD1: '+message);
}

// ISIZE is exact for both bounded formats. Reject a mismatched trailer
// before allocating a destination. Still bound the native decoder's output
// since the trailer cannot tell us whether the actual stream is well formed.
export function gzipStream(bytes,expected){
  const view=new DataView(bytes.buffer,bytes.byteOffset,bytes.byteLength);
  check(bytes.length>=18&&view.getUint16(0)===0x1f8b&&view.getUint8(2)===8&&
    view.getUint32(bytes.length-4,true)===expected,'incorrect gzip header or size');
  return new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'));
}

async function inflate(bytes,expected,signal){
  check(Number.isSafeInteger(expected)&&expected>=24&&expected<=4*1024*1024,'invalid decompressed size');
  const reader=gzipStream(bytes,expected).getReader();
  const output=new Uint8Array(expected);
  let cursor=0;
  try{
    while(true){
      signal?.throwIfAborted();
      const {value,done}=await reader.read();
      if(done)break;
      check(cursor+value.length<=expected,'inflate overflow');
      output.set(value,cursor);cursor+=value.length;
    }
  }finally{
    reader.cancel().catch(()=>{});
    reader.releaseLock();
  }
  check(cursor===expected,'truncated payload');
  return output;
}

function decodeOrdinals(bytes,offset,length,count,limit,runs=false){
  const values=new Uint32Array(count),end=offset+length;
  let cursor=offset,previous=-1,written=0;
  function read(){
    let value=0,multiplier=1;
    while(true){
      check(cursor<end&&multiplier<=2**28,'invalid ordinal varint');
      const byte=bytes[cursor++];
      value+=(byte&127)*multiplier;
      if(!(byte&128)){
        check(multiplier===1||byte!==0,'noncanonical ordinal varint');
        return value;
      }
      multiplier*=128;
    }
  }
  while(written<count){
    const skip=read(),first=previous+1+skip,run=runs?read()+1:1;
    check(!runs||!written||skip>0,'adjacent runs must be merged');
    check(first+run<=limit&&written+run<=count,'ordinal outside declared range');
    for(let i=0;i<run;i++)values[written++]=first+i;
    previous=first+run-1;
  }
  check(cursor===end,'unused ordinal bytes');
  return values;
}

export function parsePatch(bytes,tile,level,pageTriangles){
  const data=new DataView(bytes.buffer,bytes.byteOffset,bytes.byteLength);
  check(bytes.length>=24&&data.getUint32(0,false)===0x4d564431,'incorrect magic');
  check(data.getUint32(4,true)===level&&data.getUint32(8,true)===tile.id,'wrong tile or level');
  const count=data.getUint32(12,true),residualCount=data.getUint32(16,true),indexBytes=data.getUint32(20,true);
  check(count===tile.baseTriangles&&count>0&&count<=pageTriangles,'incorrect parent count');
  check(level===1||level===2&&indexBytes===0,'invalid progressive dependencies');
  const record=tile.levels[level-1],start=24+indexBytes;
  const parents=level===1?count:tile.levels[0].triangles;
  if(level===1){
    check(indexBytes>=(record.indices==='runs'?2:count)&&indexBytes<=5*count,'invalid index length');
  }
  check(residualCount===record.edges&&residualCount===(record.triangles-parents)/2&&
    start<=bytes.length,'incorrect residual count');
  check(record.indices===undefined||level===1&&record.indices==='runs','invalid parent coding');
  const faces=level===1?decodeOrdinals(bytes,24,indexBytes,count,pageTriangles,record.indices==='runs'):null;
  let residuals;
  if(record.coding==='gaps'){
    check(start+4<=bytes.length&&bytes.length<start+residualCount&&
      Number.isSafeInteger(record.movedEdges)&&record.movedEdges>0&&
      record.movedEdges<=residualCount,'invalid sparse residuals');
    const gapBytes=data.getUint32(start,true),codes=start+4+gapBytes;
    check(codes+record.movedEdges===bytes.length,'incorrect sparse payload length');
    const ordinals=decodeOrdinals(bytes,start+4,gapBytes,record.movedEdges,residualCount);
    residuals=new Int8Array(residualCount);
    for(let i=0;i<ordinals.length;i++){
      const code=data.getInt8(codes+i);
      check(code!==0&&code!==-128,'invalid sparse displacement');
      residuals[ordinals[i]]=code;
    }
  }else{
    check(record.coding===undefined||record.coding==='dense','invalid residual coding');
    check(bytes.length===start+residualCount,'incorrect payload length');
    residuals=new Int8Array(bytes.buffer,bytes.byteOffset+start,residualCount);
    let moved=0;
    for(let i=0;i<residuals.length;i++){
      check(residuals[i]!==-128,'invalid displacement');
      if(residuals[i])moved++;
    }
    check(moved===record.movedEdges,'incorrect displacement count');
  }
  return {faces,residuals};
}

export function basePatch(header,source,page,parents){
  const data=new DataView(source);
  const pageFirst=header.pages.slice(0,page).reduce((n,p)=>n+p.triangles,0);
  const vertices=new Map(),xyz=new Float64Array(parents.length*9);
  const corners=new Uint32Array(parents.length*3),charts=new Uint32Array(parents.length);
  const bary=new Uint8Array(corners.length);
  for(let f=0;f<parents.length;f++){
    const start=header.vertices*6+(pageFirst+parents[f])*12;
    charts[f]=f;
    // Packed 3-bit U,V components with denominator 4 remain exact through
    // two midpoint splits. Across a UV seam the adjacent chart has its own UV.
    bary[f*3+1]=4;bary[f*3+2]=32;
    for(let k=0;k<3;k++){
      const id=data.getUint32(start+4*k,true);
      check(id<header.vertices,'invalid base index');
      let local=vertices.get(id);
      if(local===undefined){
        local=vertices.size;vertices.set(id,local);
        for(let axis=0;axis<3;axis++){
          const q=data.getUint16(6*id+axis*2,true);
          xyz[local*3+axis]=header.min[axis]+header.extent[axis]*q/65535;
        }
      }
      corners[f*3+k]=local;
    }
  }
  return {xyz:xyz.subarray(0,vertices.size*3),corners,charts,bary};
}

// A short offset can still turn a thin triangle inside out. Check only
// the children of moved faces, in their original parent's plane.
function checkChildren(parent,children,a,b,c,indices,first,last){
  const p=3*a,q=3*b,r=3*c;
  const ux=parent[q]-parent[p],uy=parent[q+1]-parent[p+1],uz=parent[q+2]-parent[p+2];
  const vx=parent[r]-parent[p],vy=parent[r+1]-parent[p+1],vz=parent[r+2]-parent[p+2];
  const nx=uy*vz-uz*vy,ny=uz*vx-ux*vz,nz=ux*vy-uy*vx;
  const floor=1e-5*(nx*nx+ny*ny+nz*nz);
  for(let cursor=first;cursor<last;cursor+=3){
    const x=3*indices[cursor],y=3*indices[cursor+1],z=3*indices[cursor+2];
    const dx=children[y]-children[x],dy=children[y+1]-children[x+1],dz=children[y+2]-children[x+2];
    const ex=children[z]-children[x],ey=children[z+1]-children[x+1],ez=children[z+2]-children[x+2];
    const oriented=nx*(dy*ez-dz*ey)+ny*(dz*ex-dx*ez)+nz*(dx*ey-dy*ex);
    check(Number.isFinite(oriented)&&oriented>=floor,'inverted child triangle');
  }
}

// Number undirected edges in face-major AB, BC, CA order. Only a pair of
// incident faces may split an edge. Boundary and nonmanifold edges are kept
// intact so either side of a tile boundary can change resolution on its own.
export function refinePatch(mesh,residuals,step,triangleCount,motion){
  const {corners,xyz,bary,charts}=mesh,size=corners.length,vertexCount=xyz.length/3;
  check(Number.isFinite(step)&&step>=0,'invalid displacement scale');
  check(triangleCount===size/3+2*residuals.length&&triangleCount<=size/3*4,'invalid child count');
  const byPair=new Map(),edgeId=new Uint32Array(size),first=new Uint32Array(size);
  const degree=new Uint8Array(size),normal=new Float64Array(size*3);
  const unusable=new Uint8Array(size),moved=new Uint8Array(size);
  for(let i=0;i<size;i+=3){
    const a=corners[i]*3,b=corners[i+1]*3,c=corners[i+2]*3;
    const ux=xyz[b]-xyz[a],uy=xyz[b+1]-xyz[a+1],uz=xyz[b+2]-xyz[a+2];
    const vx=xyz[c]-xyz[a],vy=xyz[c+1]-xyz[a+1],vz=xyz[c+2]-xyz[a+2];
    const nx=uy*vz-uz*vy,ny=uz*vx-ux*vz,nz=ux*vy-uy*vx;
    const area2=nx*nx+ny*ny+nz*nz;
    for(let k=0;k<3;k++){
      const x=corners[i+k],y=corners[i+(k+1)%3];
      const key=Math.min(x,y)*vertexCount+Math.max(x,y);
      let edge=byPair.get(key);
      if(edge===undefined){edge=byPair.size;byPair.set(key,edge);first[edge]=i+k;}
      edgeId[i+k]=edge;
      if(degree[edge]<3)degree[edge]++;
      if(!(area2>1e-40&&Number.isFinite(area2)))unusable[edge]=1;
      normal[edge*3]+=nx;normal[edge*3+1]+=ny;normal[edge*3+2]+=nz;
    }
  }
  const positions=new Float64Array(xyz.length+residuals.length*3);
  positions.set(xyz);
  // Store only this split's residuals. An L2 vertex inherited from L1 must
  // stay on L1 even when the worker had to reconstruct both levels at once.
  if(motion){
    motion.start=xyz.length;
    motion.delta=new Float32Array(residuals.length*3);
    motion.peak=0;
  }
  const mid=new Int32Array(byPair.size);mid.fill(-1);
  let splits=0;
  for(let edge=0;edge<byPair.size;edge++){
    if(degree[edge]!==2)continue;
    check(splits<residuals.length,'missing residuals');
    const start=first[edge],a=corners[start]*3,b=corners[start+(start%3===2?-2:1)]*3;
    const j=edge*3,nx=normal[j],ny=normal[j+1],nz=normal[j+2];
    const length=Math.sqrt(nx*nx+ny*ny+nz*nz);
    const code=residuals[splits];
    if(code){
      check(!unusable[edge]&&length>1e-20&&Number.isFinite(length),'unusable displacement edge');
      moved[edge]=1;
      const dx=xyz[a]-xyz[b],dy=xyz[a+1]-xyz[b+1],dz=xyz[a+2]-xyz[b+2];
      // The encoder limits movement to 35% of the parent edge before rounding.
      check((Math.abs(code)-.5)*step<=.35*Math.sqrt(dx*dx+dy*dy+dz*dz)+1e-9,'excessive displacement');
    }
    const displacement=code*step;
    const index=vertexCount+splits++;
    mid[edge]=index;
    for(let axis=0;axis<3;axis++){
      const delta=code?displacement*(normal[j+axis]/length):0;
      positions[index*3+axis]=(xyz[a+axis]+xyz[b+axis])*.5+delta;
      if(motion){
        motion.delta[index*3+axis-motion.start]=-delta;
        motion.peak=Math.max(motion.peak,Math.abs(delta));
      }
    }
  }
  check(splits===residuals.length,'unused residuals');
  const indices=new Uint32Array(triangleCount*3),coords=new Uint8Array(indices.length);
  const owners=new Uint32Array(triangleCount);
  let cursor=0,owner=0;
  function put(a,b,c,u,v,w){
    indices[cursor]=a;indices[cursor+1]=b;indices[cursor+2]=c;
    coords[cursor]=u;coords[cursor+1]=v;coords[cursor+2]=w;
    owners[cursor/3]=owner;cursor+=3;
  }
  for(let i=0;i<size;i+=3){
    owner=charts[i/3];
    const m0=mid[edgeId[i]],m1=mid[edgeId[i+1]],m2=mid[edgeId[i+2]];
    const count=(m0>=0)+(m1>=0)+(m2>=0);
    if(!count){put(corners[i],corners[i+1],corners[i+2],bary[i],bary[i+1],bary[i+2]);continue;}
    // Rotate until the selected edges are first. M, N, P lie on AB, BC, CA.
    const shift=count===3?0:count===1?(m0>=0?0:m1>=0?1:2):(m2<0?0:m0<0?1:2);
    const ia=i+shift,ib=i+(shift+1)%3,ic=i+(shift+2)%3;
    const a=corners[ia],b=corners[ib],c=corners[ic],u=bary[ia],v=bary[ib],w=bary[ic];
    const m=mid[edgeId[ia]],n=mid[edgeId[ib]],p=mid[edgeId[ic]];
    const s=(u+v)/2,t=(v+w)/2,r=(w+u)/2;
    const begin=cursor;
    if(count===3){
      put(a,m,p,u,s,r);put(m,b,n,s,v,t);put(p,n,c,r,t,w);put(m,n,p,s,t,r);
    }else{
      put(a,m,c,u,s,w);
      if(count===2){put(m,n,c,s,t,w);put(m,b,n,s,v,t);}
      else put(m,b,c,s,v,w);
    }
    if(moved[edgeId[i]]||moved[edgeId[i+1]]||moved[edgeId[i+2]]){
      checkChildren(xyz,positions,corners[i],corners[i+1],corners[i+2],indices,begin,cursor);
    }
  }
  check(cursor===indices.length,'topology mismatch');
  return {xyz:positions,corners:indices,bary:coords,charts:owners};
}

function chartUv(mesh,atlas,parents){
  const packed=parents&&atlas.compactCharts;
  const {width,height,resolution}=atlas,stride=packed?4:resolution+2,columns=Math.floor(width/stride);
  const uv=new Uint16Array(mesh.corners.length*2);
  // Both the compact base and the local photo material apply a repeat
  // transform to integer quarter texels. This keeps every subdivided corner
  // on its intended chart, including at opposite sides of a shared edge.
  const exact=packed||!parents;
  const dx=exact?4:65535/width,dy=exact?4:65535/height,scale=(resolution-1)/4,bias=packed ? .5 : 1.5;
  for(let i=0;i<mesh.charts.length;i++){
    const chart=parents?parents[mesh.charts[i]]:mesh.charts[i];
    const x=(chart%columns)*stride+bias,y=Math.floor(chart/columns)*stride+bias;
    for(let k=0;k<3;k++){
      const p=3*i+k,b=mesh.bary[p];
      uv[p*2]=Math.round((x+(b&7)*scale)*dx);
      uv[p*2+1]=Math.round((y+(b>>3)*scale)*dy);
    }
  }
  return uv;
}

// Cache only the intermediate topology between a first-level display and
// the requested second level. Consuming a parent removes it from the queue.
// The two authenticated chunks remain sufficient even after an eviction.
export class ParentTopologyCache {
  entries=new Map();
  bytes=0;
  constructor(limit){this.limit=limit;}
  take(id){
    const item=this.entries.get(id);
    if(item){this.entries.delete(id);this.bytes-=item.size;}
    return item;
  }
  save(id,mesh,parents){
    const size=mesh.xyz.byteLength+mesh.corners.byteLength+mesh.bary.byteLength+mesh.charts.byteLength+parents.byteLength;
    this.take(id);
    if(size>this.limit)return;
    while(this.bytes+size>this.limit)this.take(this.entries.keys().next().value);
    // The first response transfers its face array to the render thread.
    this.entries.set(id,{mesh,parents:parents.slice(),size});this.bytes+=size;
  }
}

function checkBounds(xyz,bounds,final){
  const lo=[Infinity,Infinity,Infinity],hi=[-Infinity,-Infinity,-Infinity];
  for(let i=0;i<xyz.length;i+=3){
    for(let k=0;k<3;k++){
      lo[k]=Math.min(lo[k],xyz[i+k]);
      hi[k]=Math.max(hi[k],xyz[i+k]);
    }
  }
  for(let k=0;k<3;k++){
    check(Number.isFinite(lo[k])&&Number.isFinite(hi[k])&&
      lo[k]>=bounds[k]-1e-8&&hi[k]<=bounds[k+3]+1e-8&&
      (!final||(Math.abs(lo[k]-bounds[k])<=1e-8&&Math.abs(hi[k]-bounds[k+3])<=1e-8)),
      'geometry disagrees with tile bounds');
  }
}

export async function decodePatch(header,source,tile,chunks,{cache,keepParent=false,onInflate,signal,morph=false}={}){
  check(chunks.length===1||chunks.length===2,'expected one or two levels');
  const page=header.pages[tile.page];
  const key=tile.id+':'+tile.levels[0].sha256;
  const parent=chunks.length===2?cache?.take(key):null;
  const motion=morph?{}:null;
  let mesh=parent?.mesh,parents=parent?.parents;
  for(let index=parent?1:0;index<chunks.length;index++){
    const compressed=chunks[index];
    const level=tile.levels[index];
    const data=await inflate(compressed,level.rawBytes,signal);
    signal?.throwIfAborted();
    onInflate?.(index+1,data.length);
    const {faces,residuals}=parsePatch(data,tile,index+1,page.triangles);
    if(index===0){
      parents=faces;
      mesh=basePatch(header,source,tile.page,faces);
    }
    mesh=refinePatch(mesh,residuals,level.step,level.triangles,index+1===chunks.length?motion:null);
    checkBounds(mesh.xyz,tile.bounds,index+1===tile.levels.length);
  }
  if(keepParent&&chunks.length===1)cache?.save(key,mesh,parents);
  // Use the MVM1 group transform without quantizing the new detail to the
  // original site's 16-bit grid. Parent vertices are still on that exact grid.
  const position=new Float32Array(mesh.corners.length*3);
  const parentDelta=morph?new Int16Array(position.length):null;
  const parentScale=morph?Float32Array.from(header.extent,v=>motion.peak/(v||1)):null;
  for(let i=0;i<mesh.corners.length;i++){
    const offset=mesh.corners[i]*3;
    for(let axis=0;axis<3;axis++){
      position[i*3+axis]=(mesh.xyz[offset+axis]-header.min[axis])/(header.extent[axis]||1);
      check(Number.isFinite(position[i*3+axis]),'nonfinite render position');
      if(motion?.peak&&offset>=motion.start){
        parentDelta[i*3+axis]=Math.round(32767*motion.delta[offset+axis-motion.start]/motion.peak);
      }
    }
  }
  const texture=tile.levels[chunks.length-1].texture;
  const fallback=chunks.length===2?tile.levels[0].texture:null;
  const sameLayout=texture&&fallback&&texture.width===fallback.width&&texture.height===fallback.height&&
    texture.resolution===fallback.resolution;
  return {parents,position,...(morph?{parentDelta,parentScale}:{}),uv:chartUv(mesh,page,parents),
    detailUv:texture?chartUv(mesh,texture):null,
    fallbackUv:fallback&&!sameLayout?chartUv(mesh,fallback):null};
}
