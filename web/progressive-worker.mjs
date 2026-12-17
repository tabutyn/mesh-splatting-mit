// Network, validation, inflation, index prediction and chart generation run
// off the rendering thread. Bound the transferable queue with upload credits.
import {openMSP} from './progressive.mjs';
import {overviewPage,validateOverview} from './progressive-overview.mjs';

let credits=6,wake,started=false;
async function sendPage(model,group,base,pass){
  if(!credits)await new Promise(resolve=>{wake=resolve;});
  credits--;
  const page=overviewPage(model,group,base);
  const transfer=[page.pixels.buffer];
  if(base)transfer.push(page.xyz.buffer,page.uv.buffer);
  self.postMessage({type:'page',page,pass,bytes:model.bytesRead},transfer);
}

async function verify(data,digest){
  const hash=new Uint8Array(await crypto.subtle.digest('SHA-256',data));
  if(Array.from(hash,n=>n.toString(16).padStart(2,'0')).join('')!==digest)
    throw Error('MSP1: range checksum mismatch');
}

// Two HTTP requests in the normal case. The second is a streamed response
// split at signed packet boundaries, so later bytes need not arrive first.
async function* ranges(url,desc,reload){
  let offset=0;
  for(let i=0;i<desc.ranges.length;){
    const end=i===0?desc.baseBytes-1:desc.bytes-1;
    const response=await fetch(url,{headers:{Range:'bytes='+offset+'-'+end},cache:reload?'reload':'default'});
    const entire=response.status===200&&offset===0;
    if(!entire&&(response.status!==206||response.headers.get('Content-Range')!==
      'bytes '+offset+'-'+end+'/'+desc.bytes))throw Error('MSP1: wrong HTTP byte range');
    const reader=response.body.getReader();
    let remaining=new Uint8Array();
    try{
      const stop=entire?desc.bytes:end+1;
      while(offset<stop){
        const part=desc.ranges[i++],buffer=new Uint8Array(part.bytes);
        let used=0;
        while(used<buffer.length){
          if(!remaining.length){
            const chunk=await reader.read();
            if(chunk.done)throw Error('MSP1: truncated response');
            remaining=chunk.value;
          }
          const n=Math.min(buffer.length-used,remaining.length);
          buffer.set(remaining.subarray(0,n),used);used+=n;remaining=remaining.subarray(n);
        }
        if(offset+buffer.length===stop&&(remaining.length||!(await reader.read()).done))
          throw Error('MSP1: trailing response bytes');
        await verify(buffer,part.sha256);
        yield {offset,buffer};
        offset+=buffer.length;
      }
    }finally{await reader.cancel().catch(()=>{});}
  }
}

async function preview({desc,lod,url,baseUrl,reload,retainBasis}){
  const {previewPages,validatePreview}=await import('./preview.mjs');
  validatePreview(desc,lod);
  const controller=new AbortController();
  async function open(href){
    if(new URL(href).origin!==self.location.origin)throw Error('MVP1: foreign source');
    const r=await fetch(href,{signal:controller.signal,cache:reload?'reload':'default',
      priority:'high',redirect:'error'});
    if(r.status!==200 || !r.body)throw Error('MVP1: unavailable source');
    return r.body;
  }
  try{
    const [body,palette]=await Promise.all([open(baseUrl),open(url)]);
    for await(const item of previewPages(body,palette,desc,lod,{signal:controller.signal,retainBasis})){
      const transfer=[];
      if(item.source)transfer.push(item.source);
      if(item.page){
        if(!credits)await new Promise(resolve=>{wake=resolve;});
        credits--;
        transfer.push(item.page.pixels.buffer);
        if(item.pass==='base')transfer.push(item.page.xyz.buffer,item.page.uv.buffer);
      }
      self.postMessage(item,transfer);
    }
  }finally{controller.abort();}
}

async function decode({desc,lod,url,reload,baseUrl,retainBasis}){
  if(desc?.format==='MVP1')return preview({desc,lod,url,reload,baseUrl,retainBasis});
  validateOverview(desc,lod);
  if(new URL(url).origin!==self.location.origin)throw Error('MSP1: foreign overview');
  let model;
  for await(const {offset,buffer} of ranges(url,desc,reload)){
    if(!model){
      model=await openMSP(buffer,desc.bytes);
      const h=model.header;
      if(h.vertices!==desc.vertices||h.faces!==desc.triangles||h.baseBytes!==desc.baseBytes||
        h.coarseBytes!==desc.coarseBytes||h.block!==8192||h.resolution!==4||h.terms!==1)
        throw Error('MSP1: model does not match overview');
      for(let group=0;group<Math.ceil(h.faces/h.block);group++)await sendPage(model,group,true,'base');
      self.postMessage({type:'base',bytes:model.bytesRead});
    }else{
      await model.append(buffer,{start:offset,onPacket:p=>sendPage(model,p.group,false,p.isFine?'fine':'coarse')});
    }
  }
  if(!model?.complete)throw Error('MSP1: partial model');
  self.postMessage({type:'done',bytes:model.bytesRead});
}

self.onmessage=({data})=>{
  if(data.type==='credit'){
    credits++;
    if(wake){const resolve=wake;wake=null;resolve();}
  }else if(data.type==='start'&&!started){
    started=true;
    decode(data).catch(error=>self.postMessage({type:'error',message:String(error.message)}));
  }
};
