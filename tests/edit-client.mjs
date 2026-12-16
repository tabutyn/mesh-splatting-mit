import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import {join} from 'node:path';
import {createHash} from 'node:crypto';
import {readBase, readIndex, openDetail} from '../web/stream.mjs';
import {readEditIndex, decodeVerifiedEdit, decodeVerifiedPrecision} from '../web/edit-stream.mjs';

const dir = process.argv[2];
const load = (...names)=>readFile(join(dir,...names));
const stream = bytes=>new Blob([bytes]).stream();
const sha = bytes=>createHash('sha256').update(bytes).digest('hex');
const expected = JSON.parse(await load('expected.json'));
let header, source;
for await (const item of readBase(stream(await load('scene.mvm')),expected.transfer)) {
  if (item.type === 'header') header = item.header;
  if (item.type === 'geometry') source = item.source;
}
const bytes = await load('parent','manifest.json');
const index = await readIndex(stream(bytes),{sha256:expected.parent,bytes:bytes.length});
const client = openDetail(header,source,expected.transfer,index,()=>assert.fail('MVD1 read'));
const log = [];
async function read(name,offset,count,total,signal) {
  signal?.throwIfAborted();
  log.push([name,offset,count]);
  const file = await load('edits',name);
  assert.equal(file.length,total);
  return file.subarray(offset,offset+count);
}
const raw = await load('edits','manifest.json');
const edits = await client.openEdits(raw,expected.descriptor,read);
const row = edits.index.tiles[0];
assert.equal(log.length,0);
const it = edits.edits(0);
const first = (await it.next()).value;
assert.equal(first.batch.faces.length,0);
assert.equal(log.length,1);
await it.return();
assert.equal(log.length,1);
const updates = [];
for await (const u of edits.edits(0)) updates.push(u);
assert.deepEqual(updates.map(u=>[u.index,u.fine]),[[0,false],[1,false],[1,true]]);
assert.deepEqual([...updates[2].batch.delta],expected.delta);
assert.notDeepEqual([...updates[1].batch.delta],expected.delta);
assert.equal(updates[1].step,4*updates[2].step);
assert.equal(log.length,4);
for await (const u of edits.edits(1)) assert.fail('Unexpected edit');
assert.equal(log.length,4);
const control = new AbortController();
const cancelled = edits.edits(0,{signal:control.signal});
await cancelled.next();
control.abort();
await assert.rejects(cancelled.next(),/abort/i);
assert.equal(log.length,5);
const binding = {baseSha256:index.baseSha256,parentSha256:expected.parent,tiles:index.tiles};
await assert.rejects(readEditIndex(raw,expected.descriptor,{...binding,parentSha256:'b'.repeat(64)}));
await assert.rejects(client.openEdits(raw.subarray(1),expected.descriptor,read));
const entry = row.batches[1];
const file = await load('edits',edits.index.bundles[entry.bundle].url);
const packet = file.subarray(entry.offset,entry.offset+entry.bytes);
await assert.rejects(decodeVerifiedEdit(packet,entry,row.parentFaces+1));
const wrong = new Uint8Array(packet);
wrong[0] ^= 1;
await assert.rejects(decodeVerifiedEdit(wrong,entry,row.parentFaces),/digest/);
const fine = file.subarray(entry.fine.offset,entry.fine.offset+entry.fine.bytes);
await assert.rejects(decodeVerifiedPrecision(fine,entry,first.batch),/wrong coarse/);
for (const mutate of [
  d=>d.bundles[0].url='../escape',
  d=>d.tiles[0].batches[0].bytes=1e9,
  d=>d.tiles[0].batches[1].offset=0,
  d=>d.tiles[0].batches[1].fine.step = 1,
  d=>d.tiles[0].parentFaces += 1,
]) {
  const d=JSON.parse(raw);
  mutate(d);
  const data=Buffer.from(JSON.stringify(d));
  await assert.rejects(readEditIndex(data,{...expected.descriptor,bytes:data.length,
    sha256:sha(data)},binding));
}
