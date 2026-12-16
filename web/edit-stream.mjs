// Optional MVD2 reader. Import lazily once a canonical L2 patch is resident.
import {decodeEditBatch} from './multiview-edit-codec.mjs';

const integer = (x, a, b) => Number.isSafeInteger(x) && x >= a && x <= b;
const hash = x => typeof x === 'string' && /^[a-f0-9]{64}$/.test(x);
const batchSource = new WeakMap();

function check(valid, why) {
  if (!valid) throw new Error('MVD2 '+why);
}

async function verify(data, meta, limit=65536) {
  check(data instanceof Uint8Array && integer(meta?.bytes,1,limit) &&
    data.byteLength === meta.bytes && hash(meta.sha256), 'invalid byte range');
  const copy = new Uint8Array(data);
  const sum = new Uint8Array(await crypto.subtle.digest('SHA-256',copy));
  check(Array.from(sum,x=>x.toString(16).padStart(2,'0')).join('') === meta.sha256,
    'digest mismatch');
  return copy;
}

export async function readEditIndex(bytes, descriptor, {baseSha256,parentSha256,tiles}) {
  check(descriptor?.format === 'MVD2', 'unknown descriptor');
  const data = await verify(bytes,descriptor,32<<20);
  const doc = JSON.parse(new TextDecoder('utf-8',{fatal:true}).decode(data));
  check(doc?.format === 'MVD2' && hash(baseSha256) && hash(parentSha256) &&
    doc.baseSha256 === baseSha256 && doc.parentSha256 === parentSha256 &&
    Number.isFinite(doc.step) && doc.step > 0 && doc.step <= 1 &&
    Array.isArray(doc.bundles) && Array.isArray(doc.tiles) && Array.isArray(tiles) &&
    doc.tiles.length <= tiles.length, 'wrong canonical parent');
  const names = new Set();
  const ends = doc.bundles.map(f=>{
    check(typeof f?.url === 'string' && /^[A-Za-z0-9][A-Za-z0-9_.-]{0,191}$/.test(f.url) &&
      !names.has(f.url) && integer(f.bytes,1,100000000) && hash(f.sha256), 'invalid bundle');
    names.add(f.url);
    Object.freeze(f);
    return 0;
  });
  function segment(r) {
    check(integer(r?.bundle,0,ends.length-1) && hash(r.sha256) && integer(r.bytes,1,65536) &&
      r.offset === ends[r.bundle] && r.offset+r.bytes <= doc.bundles[r.bundle].bytes,
      'invalid or overlapping range');
    ends[r.bundle] += r.bytes;
    Object.freeze(r);
  }
  let previous = -1;
  for (const t of doc.tiles) {
    check(integer(t?.id, previous+1,tiles.length-1) && t.level === 2 &&
      integer(t.parentFaces,1,1<<20), 'invalid tile');
    const l2 = tiles[t.id]?.levels?.[1];
    check(l2?.triangles === t.parentFaces && hash(t.parentSha256) &&
      l2.sha256 === t.parentSha256 && Array.isArray(t.batches) &&
      integer(t.batches.length,1,4096), 'wrong L2 parent');
    previous = t.id;
    let removed = 0, vertices = 0, faces = 0;
    for (const r of t.batches) {
      segment(r);
      check(integer(r.remove,0,t.parentFaces) && integer(r.vertices,0,1<<18) &&
        integer(r.faces,0,1<<18) && Number.isFinite(r.error) && r.error >= 0 &&
        ((r.faces && r.vertices >= 3) || (!r.vertices && !r.faces && r.remove)),
        'invalid edit dimensions');
      removed += r.remove;
      vertices += r.vertices;
      faces += r.faces;
      if ('fine' in r) {
        segment(r.fine);
        const n = Math.ceil(3*r.vertices/4), coding = r.fine.coding ?? 'dense';
        check(r.vertices && r.fine.step === doc.step/4 &&
          ((coding==='dense' && r.fine.bytes===n) ||
           (coding==='sparse' && r.fine.bytes>=Math.ceil(r.vertices/8) && r.fine.bytes<n)),
          'invalid precision layer');
      }
    }
    check(removed <= t.parentFaces && vertices <= 1<<20 && faces <= 1<<20, 'tile too large');
    Object.freeze(t.batches);
    Object.freeze(t);
  }
  check(ends.every((n,i)=>n === doc.bundles[i].bytes), 'unreferenced bundle data');
  Object.freeze(doc.bundles);
  Object.freeze(doc.tiles);
  return Object.freeze(doc);
}

export async function decodeVerifiedEdit(bytes, record, parentFaces) {
  const b = await decodeEditBatch(await verify(bytes,record),{parentFaces});
  check(b.remove.length === record.remove && b.anchors.length === 3*record.vertices &&
    b.faces.length === 3*record.faces, 'dimensions differ from index');
  batchSource.set(b,record.sha256);
  return b;
}

// Bits are little-endian, biased by two. Refining never mutates a drawable batch.
export async function decodeVerifiedPrecision(bytes, record, batch) {
  check(record?.fine && batchSource.get(batch) === record.sha256, 'wrong coarse batch');
  const packed = await verify(bytes,record.fine);
  const delta = new Int32Array(batch.delta.length);
  const sparse = record.fine.coding==='sparse';
  const vertices=delta.length/3, start=sparse?Math.ceil(vertices/8):0;
  check(start<=packed.length && (!sparse || !(vertices%8) ||
    !(packed[start-1] >>> (vertices%8))), 'invalid precision mask padding');
  let j=0;
  for (let i=0; i<delta.length; i++) {
    const id = Math.floor(i/3);
    let v = 4*batch.delta[i];
    if (!sparse || (packed[id>>3] & (1<<(id%8)))) {
      check(start+(j>>2) < packed.length,'truncated precision layer');
      v += ((packed[start+(j>>2)] >> (2*(j%4)))&3) - 2;
      j++;
    }
    check((v|0) === v, 'precision overflow');
    delta[i] = v;
  }
  check(start+Math.ceil(j/4) === packed.length &&
    (!(j%4) || !(packed[packed.length-1] >>> (2*(j%4)))), 'invalid precision padding');
  return {...batch,delta};
}

export async function* editBatches(doc, id, read, {signal,precision=true}={}) {
  signal?.throwIfAborted();
  const tile = doc.tiles.find(t=>t.id === id);
  if (!tile) return;
  const removed = new Set();
  const coarse = [];
  async function get(r) {
    signal?.throwIfAborted();
    const file = doc.bundles[r.bundle];
    const bytes = await read(file.url,r.offset,r.bytes,file.bytes,signal);
    signal?.throwIfAborted();
    return bytes;
  }
  for (const [index,record] of tile.batches.entries()) {
    const batch = await decodeVerifiedEdit(await get(record),record,tile.parentFaces);
    for (const face of batch.remove) {
      check(!removed.has(face),'duplicate removal');
      removed.add(face);
    }
    if (precision && record.fine) coarse.push({index,record,batch});
    signal?.throwIfAborted();
    yield {index,batch,step:doc.step,fine:false};
  }
  for (const {index,record,batch} of coarse) {
    const refined = await decodeVerifiedPrecision(await get(record.fine),record,batch);
    signal?.throwIfAborted();
    yield {index,batch:refined,step:record.fine.step,fine:true};
  }
}
