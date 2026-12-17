// Convert a diffuse MSP1 overview to small, independently uploadable pages.
// Charts have four texels per edge. The GPU interpolates within each chart.
const cols=128;
export function overviewPage(model,group,geometry=false){
  const {header:h,indices,positions,coefficients,residual}=model;
  const first=group*h.block,faces=Math.min(h.block,h.faces-first);
  if(h.resolution!==4||h.terms!==1||h.block!==8192||!Number.isInteger(group)||group<0||faces<=0)
    throw Error('MSP1: expected a 4x4 diffuse overview page');
  const width=cols*4,height=4*Math.ceil(faces/cols);
  const pixels=new Uint8ClampedArray(width*height*4);
  const xyz=geometry?new Uint16Array(faces*9):null,uv=geometry?new Uint16Array(faces*6):null;
  const min=[65535,65535,65535],max=[0,0,0];
  const factor=255*h.step;
  for(let f=0;f<faces;f++){
    const k=(first+f)*3,ax=(f%cols)*4,ay=(f>>>7)*4;
    if(geometry)for(let c=0;c<3;c++){
      const ix=indices[k+c]*3,dst=f*9+c*3;
      for(let j=0;j<3;j++){
        const p=positions[ix+j];
        if((p&65535)!==p)throw Error('MSP1: invalid overview grid coordinate');
        xyz[dst+j]=p;
        min[j]=Math.min(min[j],p);max[j]=Math.max(max[j],p);
      }
      // Quarter texel units keep the UV corners exactly on texel centers.
      uv[f*6+c*2]=4*ax+(c===1?14:2);
      uv[f*6+c*2+1]=4*ay+(c===2?14:2);
    }
    const a=indices[k]*3,b=indices[k+1]*3,c=indices[k+2]*3;
    let tap=(first+f)*39; // 4 + 4 + 3 + 2 supported texels, RGB
    for(let y=0;y<4;y++){
      const row=((ay+y)*width+ax)*4;
      for(let x=0;x<4;x++){
        const p=row+x*4;
        if(x+y>4){
          // Replicate the last supported texel for round-off at chart edges.
          pixels[p]=pixels[p-4];pixels[p+1]=pixels[p-3];pixels[p+2]=pixels[p-2];
        }else{
          for(let j=0;j<3;j++)pixels[p+j]=85*((3-x-y)*coefficients[a+j]+
            x*coefficients[b+j]+y*coefficients[c+j])+(residual?factor*residual[tap++]:0);
        }
        pixels[p+3]=255;
      }
    }
  }
  return {group,faces,width,height,pixels:new Uint8Array(pixels.buffer),xyz,uv,bounds:{min,max}};
}

const hashRE=/^[a-f0-9]{64}$/;
export function validateOverview(desc,lod){
  if(desc?.format!=='MSP1'||!hashRE.test(desc.sourceSha256)||desc.sourceSha256!==lod.sha256||
    desc.vertices!==lod.vertices||desc.triangles!==lod.triangles||!hashRE.test(desc.sha256)||
    !Number.isSafeInteger(desc.bytes)||desc.bytes<=76||desc.bytes>128*1024*1024||
    !Array.isArray(desc.ranges)||!desc.ranges.length||desc.ranges.length>512||
    desc.ranges[0].bytes!==desc.baseBytes||!Number.isSafeInteger(desc.coarseBytes)||
    ![desc.min,desc.extent].every(v=>Array.isArray(v)&&v.length===3&&v.every(Number.isFinite))||
    !desc.extent.every(x=>x>0))throw Error('MSP1: invalid overview binding');
  let n=0,coarse=false;
  for(const r of desc.ranges){
    if(!hashRE.test(r.sha256)||!Number.isSafeInteger(r.bytes)||r.bytes<=0||r.bytes>32*1024*1024)
      throw Error('MSP1: invalid range');
    n+=r.bytes;
    if(n===desc.coarseBytes)coarse=true;
  }
  if(n!==desc.bytes||!coarse)throw Error('MSP1: inconsistent ranges');
}
