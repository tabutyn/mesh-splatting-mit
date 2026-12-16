import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import {join} from 'node:path';
import {createHash} from 'node:crypto';
import {readEditIndex,editIndexPage,readEditPage,editBatches} from '../web/edit-stream.mjs';

const load = name=>readFile(join(process.argv[2],name));
const canonical = JSON.parse(await load('manifest.json'));
const descriptor = JSON.parse(await load('descriptor.json'));
const bytes = await load('index.json'), packed = await load('edit-pages.bin');
const sha = data=>createHash('sha256').update(data).digest('hex');
const binding = {...canonical,tiles:Array.from({length:6},(_,id)=>({levels:[
  {},{triangles:80,sha256:id.toString(16).padStart(64,'0')},
]}))};
const doc = await readEditIndex(bytes,descriptor,binding);
assert.equal(editIndexPage(doc,1),undefined);
assert.equal(editIndexPage(doc,0),editIndexPage(doc,2));
const last = editIndexPage(doc,5);
assert(last.offset>0);
const payload = packed.subarray(last.offset,last.offset+last.bytes);
assert.deepEqual(await readEditPage(payload,doc,last),canonical.tiles.slice(2));
const calls = [];
async function read(name,offset,count,total,signal) {
  signal?.throwIfAborted();
  calls.push([name,offset,count]);
  const input = await load(name);
  assert.equal(total,input.length);
  return input.subarray(offset,offset+count);
}
for await (const item of editBatches(doc,4,read)) assert.fail('Absent tile');
assert.equal(calls.length,0);
const it = editBatches(doc,5,read);
assert.equal((await it.next()).value.fine,false);
assert.deepEqual(calls[0],['edit-pages.bin',last.offset,last.bytes]);
assert.equal(calls.length,2);
const fine = (await it.next()).value;
assert(fine.fine);
assert.deepEqual(Array.from(fine.batch.delta.subarray(9,12)),[1,4,-9]);
assert.equal(calls.length,3);
let row;
const nearby = editBatches(doc,3,read,{onRow:value=>{row=value;}});
await nearby.next();
assert.equal(row.id,3);
assert.equal(calls.length,4);
assert.notEqual(calls.at(-1)[0],'edit-pages.bin'); // same authenticated page
await nearby.return();
const damaged = Buffer.from(payload);
damaged[1] ^= 1;
await assert.rejects(readEditPage(damaged,doc,last),/digest/);
await assert.rejects(readEditPage(payload,doc,{...last}),/unknown/);
const controller = new AbortController();
const cancelled = editBatches(doc,0,async(...args)=>{
  const part = await read(...args);
  controller.abort();
  return part;
},{signal:controller.signal});
await assert.rejects(cancelled.next(),/abort/i);
assert.equal(calls.length,5);
async function open(changes) {
  const root = JSON.parse(bytes);
  changes(root);
  const data = Buffer.from(JSON.stringify(root));
  return readEditIndex(data,{...descriptor,bytes:data.length,sha256:sha(data)},binding);
}
for (const change of [r=>r.membership='AA==',r=>r.directory.url='../escape',
                      r=>r.pages[0][0]=1,r=>r.pages[0][2]++,r=>r.pages[0][1]=0]) {
  await assert.rejects(open(change));
}
// Verify semantic checks even with a correctly hashed malformed record.
for (const offset of [0,4,8,60,61]) {
  const bad = Buffer.from(payload);
  bad[offset] ^= 128;
  const root = await open(r=>r.pages[1][3]=sha(bad));
  await assert.rejects(readEditPage(bad,root,editIndexPage(root,5)));
}
