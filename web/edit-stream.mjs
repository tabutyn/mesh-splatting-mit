// Optional MVD2 reader. Import lazily once a canonical L2 patch is resident.
import {decodeEditBatch} from './multiview-edit-codec.mjs';

const integer = (x, a, b) => Number.isSafeInteger(x) && x >= a && x <= b;
const hash = x => typeof x === 'string' && /^[a-f0-9]{64}$/.test(x);
const batchSource = new WeakMap();
const directories = new WeakMap();
const hex = Array.from({length:256}, (_,i)=>i.toString(16).padStart(2,'0'));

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
    Array.isArray(doc.bundles) && Array.isArray(tiles), 'wrong canonical parent');
  const names = new Set();
  const ends = doc.bundles.map(f=>{
    check(typeof f?.url === 'string' && /^[A-Za-z0-9][A-Za-z0-9_.-]{0,191}$/.test(f.url) &&
      !names.has(f.url) && integer(f.bytes,1,100000000) && hash(f.sha256), 'invalid bundle');
    names.add(f.url);
    Object.freeze(f);
    return 0;
  });
  Object.freeze(doc.bundles);
  if (doc.layout === 'pages-v1') return readDirectory(doc,tiles,names);
  check(doc.layout === undefined && Array.isArray(doc.tiles) &&
    doc.tiles.length <= tiles.length, 'invalid tile table');
  function segment(r) {
    check(integer(r?.bundle,0,ends.length-1) && hash(r.sha256) && integer(r.bytes,1,65536) &&
      r.offset === ends[r.bundle] && r.offset+r.bytes <= doc.bundles[r.bundle].bytes,
      'invalid or overlapping range');
    ends[r.bundle] += r.bytes;
    Object.freeze(r);
  }
  validateRows(doc.tiles,tiles,doc.step,segment);
  check(ends.every((n,i)=>n === doc.bundles[i].bytes), 'unreferenced bundle data');
  return Object.freeze(doc);
}

function validateRows(rows, tiles, step, segment) {
  let previous = -1;
  for (const t of rows) {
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
        check(r.vertices && r.fine.step === step/4 &&
          ((coding==='dense' && r.fine.bytes===n) ||
           (coding==='sparse' && r.fine.bytes>=Math.ceil(r.vertices/8) && r.fine.bytes<n)),
          'invalid precision layer');
      }
    }
    check(removed <= t.parentFaces && vertices <= 1<<20 && faces <= 1<<20, 'tile too large');
    Object.freeze(t.batches);
    Object.freeze(t);
  }
  Object.freeze(rows);
}

function readDirectory(doc,tiles,names) {
  const file = doc.directory;
  check(file?.url === 'edit-pages.bin' && !names.has(file.url) && hash(file.sha256) &&
    integer(file.bytes,0,32<<20) && Array.isArray(doc.pages) && doc.pages.length <= 32768 &&
    doc.tiles === undefined && typeof doc.membership === 'string' &&
    doc.membership.length <= 5464, 'invalid page directory');
  const bits = atob(doc.membership);
  check(bits.length <= 4096 && btoa(bits) === doc.membership, 'invalid tile bitmap');
  const ids = [], lookup = new Map();
  for (let i=0; i<bits.length*8; ++i) if (bits.charCodeAt(i>>3) & (1<<(i%8))) {
    check(tiles[i]?.levels?.[1], 'missing indexed parent');
    ids.push(i);
  }
  const total = doc.bundles.reduce((n,b)=>n+b.bytes,0);
  let offset = 0, next = 0, previous = -1;
  for (const [i,row] of doc.pages.entries()) {
    check(Array.isArray(row) && row.length===4,'invalid page header');
    const [start,count,bytes,sha256] = row;
    check(integer(start,previous+1,total-1) && (i || start===0) &&
      integer(count,1,Math.min(64,ids.length-next)) &&
      integer(bytes,95*count,Math.min(512<<10,file.bytes-offset)) && hash(sha256),
      'invalid page range');
    const page = Object.freeze({bundle:-1,offset,bytes,sha256,start,
      end:doc.pages[i+1]?.[0] ?? total,ids:Object.freeze(ids.slice(next,next+count))});
    for (const id of page.ids) lookup.set(id,page);
    Object.freeze(row);
    previous = start;
    next += count;
    offset += bytes;
  }
  check(next===ids.length && offset===file.bytes && (next>0 || total===0),
        'unreferenced directory data');
  Object.freeze(doc.pages);
  Object.freeze(file);
  doc.tiles = Object.freeze([]);
  directories.set(doc,{lookup,tiles,cache:new Map()});
  return Object.freeze(doc);
}

/** No I/O. An advertised row keeps its canonical L2 ordinals before its page arrives. */
export function editIndexPage(doc,id) {
  return directories.get(doc)?.lookup.get(id);
}

/** Verify and expand one bounded, independently requested directory range. */
export async function readEditPage(bytes,doc,page) {
  const directory = directories.get(doc);
  check(page && directory?.lookup.get(page.ids?.[0]) === page, 'unknown directory page');
  const data = await verify(bytes,page,512<<10);
  const view = new DataView(data.buffer,data.byteOffset,data.byteLength);
  let cursor = 0, bundle = 0, offset = page.start, consumed = page.start;
  while (offset >= doc.bundles[bundle]?.bytes) offset -= doc.bundles[bundle++].bytes;
  function take(n) {
    cursor += n;
    check(cursor<=data.length,'truncated page');
    return cursor-n;
  }
  const u32 = ()=>view.getUint32(take(4),true), u16 = ()=>view.getUint16(take(2),true);
  function digest() {
    const start = take(32);
    let s = '';
    for (let i=start; i<start+32; ++i) s += hex[data[i]];
    return s;
  }
  function segment() {
    const bytes = u16()+1, sha256 = digest();
    check(offset+bytes <= doc.bundles[bundle]?.bytes && consumed+bytes <= page.end,
          'invalid packed edit range');
    const record = {bundle,offset,bytes,sha256};
    offset += bytes;
    consumed += bytes;
    if (offset===doc.bundles[bundle].bytes) {bundle++;offset=0;}
    return record;
  }
  const rows = [];
  for (const expected of page.ids) {
    const id = u16(), count = u16(), parentFaces = u32(), parentSha256 = digest();
    check(id===expected && integer(count,1,4096),'invalid packed tile');
    const batches = [];
    for (let j=0; j<count; ++j) {
      const remove = u32(), vertices = u32(), faces = u32();
      const error = view.getFloat64(take(8),true), coding = data[take(1)];
      check(coding<=2,'invalid packed precision coding');
      const record = {...segment(),remove,vertices,faces,error};
      if (coding) {
        record.fine = {...segment(),step:doc.step/4};
        if (coding===2) record.fine.coding = 'sparse';
      }
      batches.push(record);
    }
    rows.push({id,level:2,parentFaces,parentSha256,batches});
  }
  check(cursor===data.length && consumed===page.end,'unused packed range data');
  validateRows(rows,directory.tiles,doc.step,Object.freeze);
  return rows;
}

export async function decodeVerifiedEdit(bytes, record, parentFaces, parentIndices) {
  const b = await decodeEditBatch(await verify(bytes,record),{parentFaces,parentIndices});
  check(b.remove.length === record.remove && b.anchors.length === 3*record.vertices &&
    b.faces.length === 3*record.faces, 'dimensions differ from index');
  batchSource.set(b,record.sha256);
  return b;
}

// Bits are little-endian, biased by two. Refining never mutates a drawable batch.
export async function decodeVerifiedPrecision(bytes, record, batch) {
  check(record?.fine && batchSource.get(batch) === record.sha256, 'wrong coarse batch');
  const delta = await decodePrecisionDelta(bytes,record,batch.delta);
  return {...batch,delta};
}

// A worker can receive just the coarse integer grid from its authenticated
// owner. The caller keeps the association with the original record.
export async function decodePrecisionDelta(bytes,record,coarse) {
  check(record?.fine && coarse instanceof Int32Array &&
        coarse.length === 3*record.vertices, 'wrong precision dimensions');
  const packed = await verify(bytes,record.fine);
  const delta = new Int32Array(coarse.length);
  const sparse = record.fine.coding==='sparse';
  const vertices=delta.length/3, start=sparse?Math.ceil(vertices/8):0;
  check(start<=packed.length && (!sparse || !(vertices%8) ||
    !(packed[start-1] >>> (vertices%8))), 'invalid precision mask padding');
  let j=0;
  for (let i=0; i<delta.length; i++) {
    const id = Math.floor(i/3);
    let v = 4*coarse[i];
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
  return delta;
}

export async function* editBatches(doc, id, read, {signal,precision=true,onRow,parentIndices}={}) {
  signal?.throwIfAborted();
  const page = editIndexPage(doc,id);
  let rows = doc.tiles;
  if (page) {
    const {cache} = directories.get(doc);
    rows = cache.get(page);
    if (!rows) {
      const data = await read(doc.directory.url,page.offset,page.bytes,doc.directory.bytes,signal);
      signal?.throwIfAborted();
      rows = await readEditPage(data,doc,page);
      signal?.throwIfAborted();
    }
    cache.delete(page);
    cache.set(page,rows);
    if (cache.size>8) cache.delete(cache.keys().next().value);
  }
  const tile = rows.find(t=>t.id === id);
  if (!tile) return;
  onRow?.(tile);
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
    const batch = await decodeVerifiedEdit(await get(record),record,tile.parentFaces,parentIndices);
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
