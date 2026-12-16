import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import {openMSP,mspHeader} from '../web/progressive.mjs';
import {overviewPage,validateOverview} from '../web/progressive-overview.mjs';

const data=await readFile(process.argv[2]);
const expected=JSON.parse(await readFile(process.argv[3],'utf8'));
const h=mspHeader(data,data.length),prefix=data.subarray(0,h.baseBytes);
assert.throws(()=>mspHeader(data,data.length,{maxDecodedBytes:1}),/allocation/);
const broken=Buffer.from(prefix);broken[broken.length-1]^=1;
await assert.rejects(openMSP(broken,data.length),/checksum/);
const model=await openMSP(prefix,data.length);
assert.deepEqual([...model.positions],expected.positions);
assert.deepEqual([...model.indices],expected.indices);
assert.deepEqual([...model.coefficients],expected.coefficients);
assert.equal(model.bytesRead,expected.base);
assert.equal(model.header.coarseBytes,expected.coarse);
assert(model.residual.every(x=>!x));
if(model.nextBytes){
  const partial=data.subarray(h.baseBytes,h.baseBytes+model.nextBytes-1);
  await assert.rejects(model.append(partial),/inside/);
  await assert.rejects(model.append(partial,{start:h.baseBytes-1}),/order/);
  const corrupt=Buffer.from(data.subarray(h.baseBytes,h.baseBytes+model.nextBytes));
  corrupt[corrupt.length-1]^=1;
  await assert.rejects(model.append(corrupt));
  assert.equal(model.bytesRead,h.baseBytes);
}
for(const [end,values] of [[expected.coarse,expected.low],[data.length,expected.full]]){
  const before=model.packet;
  let calls=0;
  await model.append(data.subarray(model.bytesRead,end),{onPacket:()=>{calls++;}});
  assert.equal(model.packet-before,calls);
  assert.equal(model.bytesRead,end);
  assert.deepEqual([...model.residual],values);
}
assert(model.complete);
assert.equal(model.packet,h.coarse+h.fine);
if(expected.overview){
  const desc=expected.overview,lod={...desc,sha256:desc.sourceSha256};
  validateOverview(desc,lod);
  assert.throws(()=>validateOverview(desc,{...lod,sha256:'a'.repeat(64)}),/binding/);
  const page=overviewPage(model,0,true);
  for(let i=0;i<h.faces;i++)for(const tap of model.support){
    const p=((tap>>>2)*page.width+4*i+(tap&3))*4;
    for(let j=0;j<3;j++)
      assert(Math.abs(page.pixels[p+j]-expected.rgb[i][tap][j])<=expected.tolerance);
  }
  assert.equal(page.xyz.length,h.faces*9);
  assert.equal(page.uv.length,h.faces*6);
  // Run the actual worker protocol with fragmented HTTP bodies and no network.
  for(const mode of ['range','whole','badDigest','short','badRange']){
    const messages=[],requests=[];
    const ended=new Promise(resolve=>{
      globalThis.self={location:{origin:'https://example.test'},postMessage(message){
        messages.push(message);
        if(message.type==='done'||message.type==='error')resolve();
        if(message.type==='page')queueMicrotask(()=>self.onmessage({data:{type:'credit'}}));
      }};
    });
    globalThis.fetch=async(url,{headers})=>{
      const [,a,b]=headers.Range.match(/^bytes=(\d+)-(\d+)$/).map(Number);
      requests.push([a,b]);
      const whole=mode==='whole';
      const body=new Uint8Array(whole?data:data.subarray(a,b+1));
      if(mode==='badDigest'&&a)body[0]^=1;
      const stream=new ReadableStream({start(c){
        const length=body.length-(mode==='short'?1:0);
        for(let i=0;i<length;i+=7)c.enqueue(body.subarray(i,Math.min(i+7,length)));
        c.close();
      }});
      return new Response(stream,{status:whole?200:206,headers:{
        'Content-Range':mode==='badRange'?'bytes 0-0/1':'bytes '+a+'-'+b+'/'+data.length,
      }});
    };
    await import('../web/progressive-worker.mjs?test='+mode);
    self.onmessage({data:{type:'start',desc,lod,url:'https://example.test/model.msp'}});
    await ended;
    if(mode==='range'||mode==='whole'){
      assert.equal(messages.at(-1).type,'done');
      assert.equal(messages.at(-1).bytes,data.length);
      assert.deepEqual(messages.at(-2).page.pixels,page.pixels);
      assert.equal(requests.length,mode==='whole'?1:2);
      assert.deepEqual(requests[0],[0,desc.baseBytes-1]);
    }else{
      assert.equal(messages.at(-1).type,'error');
      assert(!messages.some(row=>row.pass==='fine'));
    }
  }
}
