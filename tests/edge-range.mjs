import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {join} from 'node:path';
import {decodeEdgeRange} from '../web/edge-range.mjs';

const read=file=>readFileSync(join(process.argv[2],file));
const raw=read('data.raw'), packed=read('data.mvr');
const bytes=new Uint8Array(packed.length+2);
bytes.set(packed,1);
assert.deepEqual(Buffer.from(decodeEdgeRange(bytes.subarray(1,-1),raw.length)),raw);
for(const x of [packed.subarray(1),packed.subarray(0,-1),Buffer.concat([packed,Buffer.alloc(1)])])
  assert.throws(()=>decodeEdgeRange(x,raw.length));
assert.throws(()=>decodeEdgeRange(packed,raw.length+1));
assert.throws(()=>decodeEdgeRange(packed,2**32));
