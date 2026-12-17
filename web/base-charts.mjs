// Single-image AVIF profile emitted by the MVM3 atlas encoder. Bound all
// declared image sizes before handing a page to a native image decoder.
export const chartCodec='avif-charts-v1';

export function checkChartImage(bytes,page) {
  const fail=()=>{throw new Error('Invalid AVIF chart image');};
  if(!(bytes instanceof Uint8Array) || bytes.length!==page.bytes || bytes.length<24)fail();
  const data=new DataView(bytes.buffer,bytes.byteOffset,bytes.byteLength);
  let image=false,meta=false,payload=false;
  function scan(pos,end,parent) {
    while(pos<end){
      if(end-pos<8)fail();
      const length=data.getUint32(pos), type=data.getUint32(pos+4);
      if(length<8 || pos+length>end)fail();
      if(!parent && pos===0) {
        if(type!==0x66747970 || length<16 || data.getUint32(pos+8)!==0x61766966)fail();
      } else if(!parent && type===0x6d657461) { // meta (FullBox)
        if(meta || length<12 || data.getUint32(pos+8))fail();
        meta=true;
        scan(pos+12,pos+length,1);
      } else if((parent===1 && type===0x69707270) || (parent===2 && type===0x6970636f)) {
        scan(pos+8,pos+length,parent+1); // iprp, ipco
      } else if(parent===3 && type===0x69737065) { // ispe
        if(image || length!==20 || data.getUint32(pos+8)!==0 ||
           data.getUint32(pos+12)!==page.width || data.getUint32(pos+16)!==page.height)fail();
        image=true;
      } else if(!parent && type===0x6d646174) { // mdat
        if(payload || length===8)fail();
        payload=true;
      } else if(!parent || parent===3 && [0x69726f74,0x696d6972,0x636c6170].includes(type)) {
        fail(); // no movie, rotation, mirroring or crop
      }
      pos+=length;
    }
  }
  scan(0,bytes.length,0);
  if(!image || !meta || !payload)fail();
}
