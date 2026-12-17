// A renderer-independent reader. The application owns camera selection,
// scheduling, cache lifetime, and upload of the yielded geometry or images.
import {decodePatch, gzipStream, ParentTopologyCache} from './multiview-refinement-codec.mjs';
import {readDetailRange,validateBands} from './detail-stream.mjs';
import {chartCodec,checkChartImage} from './base-charts.mjs';
import {ValenceDecoder,decodeValence} from './valence.mjs';
import {verifyBasis} from './ancestry.mjs';

function check(condition, message) {
  if (!condition) throw new Error(message);
}

const integer = (n, min, max) => Number.isSafeInteger(n) && n >= min && n <= max;
const hash = s => typeof s === 'string' && /^[a-f0-9]{64}$/.test(s);
const MiB = 1024 * 1024;
const completed = new WeakMap();
const indexDigests = new WeakMap();
const filename = name => typeof name === 'string' && /^[A-Za-z0-9][A-Za-z0-9_.-]{0,191}$/.test(name);

// Initiate cancellation without blocking release on a stalled network source.
function cancel(source, reason) {
  try { source?.cancel(reason).catch(() => {}); } catch { /* already closed */ }
}

async function authenticate(bytes, meta) {
  check(bytes instanceof Uint8Array && bytes.byteLength === meta.bytes && hash(meta.sha256),
    'Incorrect segment size or digest');
  const digest = new Uint8Array(await crypto.subtle.digest('SHA-256', bytes));
  const hex = Array.from(digest, b => b.toString(16).padStart(2, '0')).join('');
  check(hex === meta.sha256, 'Corrupt segment');
}

// Read exactly one segment at a time regardless of network packet boundaries.
// Stop the underlying transfer when a consumer closes the iterator early.
async function* split(stream, lengths, signal) {
  const reader = stream.getReader();
  let part, offset = 0, finished = false;
  let released = false;
  function release() {
    if (released) return;
    released = true;
    if (!finished) cancel(reader, signal?.reason);
    reader.releaseLock();
  }
  // This listener also releases the reader while the consumer is paused at
  // a yield. Waiting for the next iterator call would leave the network open.
  signal?.addEventListener('abort', release, {once:true});
  async function packet() {
    for (;;) {
      signal?.throwIfAborted();
      const next = await reader.read();
      signal?.throwIfAborted();
      if (next.done) return null;
      check(next.value instanceof Uint8Array, 'Expected a byte stream');
      if (next.value.length) return next.value;
    }
  }
  try {
    for (const n of lengths) {
      signal?.throwIfAborted();
      const bytes = new Uint8Array(n);
      let pos = 0;
      while (pos < n) {
        if (!part) {
          part = await packet();
          check(part, 'Truncated stream');
          offset = 0;
        }
        const count = Math.min(n-pos, part.length-offset);
        bytes.set(part.subarray(offset, offset+count), pos);
        offset += count;
        pos += count;
        if (offset === part.length) part = null;
      }
      yield bytes;
    }
    signal?.throwIfAborted();
    check(!part && !(await packet()), 'Trailing bytes');
    finished = true;
  } catch (error) {
    signal?.throwIfAborted();
    throw error;
  } finally {
    signal?.removeEventListener('abort', release);
    release();
  }
}

async function exact(stream, length, signal) {
  let result;
  for await (const bytes of split(stream, [length], signal)) result = bytes;
  return result;
}

function parseHeader(bytes, segments, maxGeometryBytes, maxPagePixels) {
  const prefix = new DataView(bytes.buffer);
  const magic = prefix.getUint32(0);
  const compact=magic===0x4d564d33;
  check((magic === 0x4d564d31 || magic === 0x4d564d32 || compact) &&
    prefix.getUint32(4, true) === bytes.length-8, 'Invalid base header');
  const h = JSON.parse(new TextDecoder('utf-8', {fatal:true}).decode(bytes.subarray(8)));
  check(h && h.geometryCoding === (compact?'valence-v1':magic === 0x4d564d32 ? 'predict-v1' : undefined),
    'Unknown geometry coding');
  check(integer(h.vertices, 1, 0x7fffffff) && integer(h.triangles, 1, 0xffffffff) &&
    h.geometryBytes === segments[1].bytes && 6*h.vertices+12*h.triangles <= maxGeometryBytes,
    'Invalid geometry size');
  const vec = x => Array.isArray(x) && x.length === 3 && x.every(Number.isFinite);
  check(vec(h.min) && vec(h.extent) && h.extent.every((n, i) => n > 0 &&
    Number.isFinite(h.min[i]+n)), 'Invalid geometry bounds');
  check(Array.isArray(h.pages) && h.pages.length === segments.length-2, 'Invalid page count');
  if (segments[1].blocks) check(compact && segments[1].blocks.length ===
    1+Math.ceil(h.vertices/65536)+Math.ceil(h.triangles/65536), 'Invalid geometry block count');
  let triangles = 0;
  for (const [i, page] of h.pages.entries()) {
    const packed=page?.codec===chartCodec, pitch=packed?4:6;
    check((page?.codec===undefined || compact && packed) &&
      page?.resolution === 4 && page.bytes === segments[i+2].bytes &&
      page.bytes >= 20 && page.width*page.height <= maxPagePixels &&
      !('compactCharts' in page) && [page.width,page.height].every(n =>
        integer(n, pitch, 16383) && n%pitch === 0) &&
      integer(page.triangles, 1, page.width*page.height/(pitch*pitch)), 'Invalid page layout');
    if (packed) page.compactCharts=true;
    triangles += page.triangles;
    Object.freeze(page);
  }
  check(triangles === h.triangles, 'Page count disagrees with topology');
  Object.freeze(h.pages);
  Object.freeze(h.min);
  Object.freeze(h.extent);
  return Object.freeze(h);
}

// Validate the coded dimensions before handing a payload to an image
// decoder. A small declared atlas must not decode into a much larger image.
function checkWebP(bytes, width, height) {
  const v = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const u24 = i => v.getUint16(i,true) + v.getUint8(i+2)*65536;
  check(bytes.length >= 20 && v.getUint32(0) === 0x52494646 &&
    v.getUint32(4,true) === bytes.length-8 && v.getUint32(8) === 0x57454250, 'Invalid WebP file');
  let image = false, pos = 12;
  while (pos < bytes.length) {
    check(pos+8 <= bytes.length, 'Truncated WebP chunk');
    const kind = v.getUint32(pos), n = v.getUint32(pos+4,true), data = pos+8;
    pos = data+n+(n&1);
    check(pos <= bytes.length, 'Truncated WebP payload');
    if (kind === 0x56503858) { // VP8X canvas
      check(data === 20 && n === 10 && !(v.getUint8(data)&2) &&
        u24(data+4)+1 === width && u24(data+7)+1 === height, 'Invalid WebP canvas');
    } else if (kind === 0x56503820) { // VP8 key frame
      check(!image && n >= 10 && !(v.getUint8(data)&1) && u24(data+3) === 0x2a019d &&
        (v.getUint16(data+6,true)&16383) === width &&
        (v.getUint16(data+8,true)&16383) === height, 'Invalid WebP dimensions');
      image = true;
    } else if (kind === 0x5650384c) { // VP8L
      check(!image && n >= 5 && v.getUint8(data) === 0x2f, 'Invalid WebP lossless header');
      const bits = v.getUint32(data+1,true);
      check(!(bits>>>29) && (bits&16383)+1 === width && ((bits>>>14)&16383)+1 === height,
        'Invalid WebP dimensions');
      image = true;
    } else {
      check(kind !== 0x414e494d && kind !== 0x414e4d46, 'Animated WebP is unsupported');
    }
  }
  check(image, 'Missing WebP frame');
}

// Restore one block in place. Index words can begin at an odd 16-bit offset.
function restore(bytes, header) {
  const scratch = new Uint8Array(65536*12);
  const view = new DataView(bytes.buffer);
  let start = 0;
  for (const [count, width] of [[header.vertices,2], [header.triangles,4]]) {
    for (let first = 0; first < count; first += 65536) {
      const n = Math.min(65536, count-first);
      const end = start+n*width*3;
      scratch.set(bytes.subarray(start,end));
      const previous = [0,0,0];
      let largest = 0;
      for (let i = 0; i < n; i++) {
        const prediction = largest;
        for (let axis = 0; axis < 3; axis++) {
          const p = i+axis*width*n;
          let code = scratch[p] | (scratch[p+n]<<8);
          if (width === 4) code |= (scratch[p+2*n]<<16) | (scratch[p+3*n]<<24);
          const diff = (code>>>1) ^ -(code&1);
          if (width === 2) {
            previous[axis] = (previous[axis]+diff)&65535;
            view.setUint16(start, previous[axis], true);
          } else {
            const id = prediction+diff;
            check(id >= 0 && id < header.vertices, 'Invalid predicted index');
            largest = Math.max(largest,id);
            view.setUint32(start,id,true);
          }
          start += width;
        }
      }
    }
  }
}

function baseDescriptor(transfer, {maxGeometryBytes=128*MiB, maxPagePixels=8192**2, signal}) {
  signal?.throwIfAborted();
  const digest = transfer?.sha256;
  check(transfer?.format === 'MVS1' && hash(digest) && Array.isArray(transfer.segments) &&
    integer(transfer.segments.length, 3, 65536) && integer(maxGeometryBytes, 1, 512*MiB) &&
    integer(maxPagePixels, 1, 16383**2), 'Invalid transfer descriptor');
  const parts = Array.from(transfer.segments, (p, i) => {
    check(hash(p?.sha256) && integer(p.bytes, i ? 1 : 9,
      i ? (i === 1 ? maxGeometryBytes : 96*MiB) : 4*MiB+8), 'Invalid transfer segment');
    const part={bytes:p.bytes,sha256:p.sha256};
    if (p.blocks!==undefined) {
      check(i===1 && Array.isArray(p.blocks) && integer(p.blocks.length,3,2048),
        'Invalid geometry block directory');
      part.blocks=Array.from(p.blocks,b=>{
        check(hash(b?.sha256) && integer(b.bytes,12,MiB+8),'Invalid geometry block');
        return {bytes:b.bytes,sha256:b.sha256};
      });
      check(part.blocks.reduce((sum,b)=>sum+b.bytes,0)===p.bytes,'Incorrect block total');
    }
    return part;
  });
  return {parts, digest, maxGeometryBytes, maxPagePixels};
}

/** Authenticate each segment against a trusted MVS1 descriptor. The overall
 * digest identifies the base in that descriptor. It is not rehashed here.
 * Consume through EOF before publishing any model or opening its details. */
export async function* readBase(stream, transfer, options={}) {
  let descriptor;
  try {
    descriptor = baseDescriptor(transfer, options);
  } catch (error) {
    cancel(stream, error);
    throw error;
  }
  yield* decodeBase(stream, descriptor, options, false);
}

/** Recover a parent for a direct upgrade without requesting its photo pages.
 * The result is a geometry dependency only and cannot authorize openDetail. */
export async function fetchGeometryPrefix(url, transfer, options={}) {
  const opts = {...options};
  const descriptor = baseDescriptor(transfer, opts);
  const {parts} = descriptor;
  const count = parts[0].bytes + parts[1].bytes;
  const total = parts.reduce((sum,p)=>sum+p.bytes,0);
  const span = '0-'+(count-1);
  const response = await fetch(url, {
    signal:opts.signal, redirect:'error', headers:{Range:'bytes='+span},
  });
  const partial = response.status === 206;
  if (!response.body || (partial ? (
    response.headers.get('Content-Range') !== 'bytes '+span+'/'+total ||
    (response.headers.get('Content-Encoding') ?? 'identity').toLowerCase() !== 'identity' ||
    (response.headers.get('Content-Length') ?? String(count)) !== String(count)
  ) : response.status !== 200)) {
    cancel(response.body);
    throw new Error('Invalid geometry prefix response');
  }
  let header, geometry;
  for await (const item of decodeBase(response.body, descriptor, opts, partial)) {
    if (item.type === 'header') header = item.header;
    if (item.type === 'geometry') {
      geometry = item;
      // Servers that ignore Range may send a complete 200 response. Stop
      // that transfer immediately. For 206, also check EOF at the boundary.
      if (!partial) break;
    }
  }
  opts.signal?.throwIfAborted();
  return {header, source:geometry.source, roots:geometry.roots};
}

async function* decodeBase(stream, {parts, digest, maxGeometryBytes, maxPagePixels},
  {signal, onGeometryBlock, basis, timeSliceMs}, prefixOnly) {
  let header, source, i = 0, decoder, packed, written=0, blockIndex=0;
  const lengths=(prefixOnly ? parts.slice(0,2) : parts).flatMap(
    p=>p.blocks?p.blocks.map(b=>b.bytes):[p.bytes]);
  for await (const bytes of split(stream, lengths, signal)) {
    const blocks=parts[i].blocks;
    await authenticate(bytes, blocks?blocks[blockIndex]:parts[i]);
    signal?.throwIfAborted();
    if (i === 0) {
      header = parseHeader(bytes, parts, maxGeometryBytes, maxPagePixels);
      check((header.inheritance!==undefined)===!!basis &&
        (!basis || header.geometryCoding==='valence-v1' && basis.childSha256===digest),
        'Missing or incompatible parent binding');
      if (basis) Object.freeze(header.inheritance);
      yield {type:'header', header};
    } else if (blocks) {
      if (!blockIndex) {
        decoder=new ValenceDecoder(header,bytes,maxGeometryBytes,basis);
        packed=new Uint8Array(parts[i].bytes);
      } else {
        const start=decoder.offset, xyz=start<header.vertices*6;
        if(timeSliceMs===undefined)decoder.push(bytes);
        else await decoder.pushAsync(bytes,{signal,timeSliceMs});
        if (onGeometryBlock) {
          const stride=xyz?6:12;
          await onGeometryBlock({kind:xyz?'vertices':'triangles',
            first:(xyz?start:start-header.vertices*6)/stride,
            count:(decoder.offset-start)/stride, bytes:decoder.output.slice(start,decoder.offset)});
          signal?.throwIfAborted();
        }
      }
      packed.set(bytes,written);
      written+=bytes.length;
      if (++blockIndex<blocks.length) continue;
      await authenticate(packed,parts[i]);
      signal?.throwIfAborted();
      source=decoder.finish();
      packed=decoder=null;
      const roots=basis?await verifyBasis(basis,source,{signal,timeSliceMs}):undefined;
      yield {type:'geometry',source,roots};
    } else if (i === 1 && header.geometryCoding==='valence-v1') {
      source=decodeValence(bytes,header,maxGeometryBytes,basis);
      const roots=basis?await verifyBasis(basis,source,{signal,timeSliceMs}):undefined;
      yield {type:'geometry',source,roots};
    } else if (i === 1) {
      const length = header.vertices*6+header.triangles*12;
      const decoded = await exact(gzipStream(bytes,length), length, signal);
      signal?.throwIfAborted();
      if (header.geometryCoding) restore(decoded,header);
      const view = new DataView(decoded.buffer);
      for (let off = header.vertices*6; off < decoded.length; off += 12) {
        const a = view.getUint32(off,true), b = view.getUint32(off+4,true);
        const c = view.getUint32(off+8,true);
        check(Math.max(a,b,c) < header.vertices && a !== b && b !== c && c !== a,
          'Invalid triangle');
      }
      source = decoded.buffer;
      yield {type:'geometry', source};
    } else {
      const page = header.pages[i-2];
      if (page.codec===chartCodec) checkChartImage(bytes,page);
      else checkWebP(bytes, page.width, page.height);
      yield {type:'page', page:i-2, bytes};
    }
    i++;
  }
  signal?.throwIfAborted();
  if (!prefixOnly) completed.set(source, {header, digest});
}

/** Resolve simple filenames next to a caller-selected HTTPS manifest. */
export function httpsRanges(manifestUrl) {
  const url = new URL(manifestUrl);
  check(url.protocol === 'https:' && !url.username && !url.password, 'Expected HTTPS');
  const open = async (name, start, count, total, signal) => {
    signal?.throwIfAborted();
    check(filename(name) &&
      integer(total, 1, 100000000) && integer(count, 1, total) && integer(start, 0, total-count),
      'Invalid byte range');
    const span = start+'-'+(start+count-1);
    const result = await fetch(new URL(name,url), {
      signal, redirect:'error', credentials:'omit', headers:{Range:'bytes='+span},
    });
    if (result.status !== 206 || !result.body ||
        result.headers.get('Content-Range') !== 'bytes '+span+'/'+total ||
        (result.headers.get('Content-Encoding') ?? 'identity').toLowerCase() !== 'identity' ||
        (result.headers.get('Content-Length') ?? String(count)) !== String(count)) {
      cancel(result.body);
      throw new Error('Expected matching HTTP 206 range');
    }
    return result.body;
  };
  const read = async (name,start,count,total,signal) =>
    exact(await open(name,start,count,total,signal),count,signal);
  return Object.assign(read,{open});
}

/** Verify a bounded JSON index from an application-selected trusted digest. */
export async function readIndex(stream, descriptor, {signal}={}) {
  if (!integer(descriptor?.bytes, 1, 32*MiB) || !hash(descriptor.sha256)) {
    cancel(stream);
    throw new Error('Invalid index size or digest');
  }
  const meta = {bytes:descriptor.bytes, sha256:descriptor.sha256};
  const decoded = await exact(stream,meta.bytes,signal);
  await authenticate(decoded,meta);
  signal?.throwIfAborted();
  const index = JSON.parse(new TextDecoder('utf-8',{fatal:true}).decode(decoded));
  if (index && typeof index === 'object') indexDigests.set(index,meta.sha256);
  return index;
}

// Validate metadata once. Do not fetch, inflate or enumerate any patch's
// face list until the caller actually requests its level.
function validateIndex(header, index) {
  check(integer(index.target, 1, 8192) && index.tiles.length <= header.triangles,
    'Invalid partition');
  const totals = new Uint32Array(header.pages.length);
  const names = new Set();
  const groups = [];
  for (const file of index.bundles) {
    check(filename(file?.url) && !names.has(file.url) && hash(file.sha256) &&
      integer(file.bytes, 1, 100000000), 'Invalid bundle metadata');
    names.add(file.url);
    groups.push({images:null, records:[]});
  }
  function add(entry, maxBytes, image) {
    const group = groups[entry.bundle];
    check(integer(entry.bundle, 0, index.bundles.length-1) && hash(entry.sha256) &&
      integer(entry.bytes, image ? 20 : 1, maxBytes) &&
      integer(entry.offset, 0, index.bundles[entry.bundle].bytes-entry.bytes),
      'Invalid bundle range');
    check(group.images === null || group.images === image, 'Mixed bundle types');
    group.images = image;
    group.records.push(entry);
  }
  for (const [id,tile] of index.tiles.entries()) {
    const b = tile?.bounds;
    check(tile?.id === id && integer(tile.page, 0, header.pages.length-1) &&
      integer(tile.baseTriangles, 1, index.target) &&
      Array.isArray(tile.levels) && tile.levels.length <= 2 &&
      Number.isFinite(tile.edgeMeters) && tile.edgeMeters > 0 &&
      Array.isArray(b) && b.length === 6 && b.every(Number.isFinite) &&
      b[0] <= b[3] && b[1] <= b[4] && b[2] <= b[5], 'Invalid tile metadata');
    const count = tile.baseTriangles;
    totals[tile.page] += count;
    check(totals[tile.page] <= header.pages[tile.page].triangles, 'Excess base triangles');
    let parents = count;
    for (const [i,level] of tile.levels.entries()) {
      const sparse = level?.coding === 'gaps';
      const minMoved = i === 0 && tile.levels.length === 2 && !sparse ? 0 : 1;
      check(integer(level?.edges, 1, Math.floor(3*parents/2)) &&
        level.triangles === parents+2*level.edges && Number.isFinite(level.step) && level.step > 0 &&
        integer(level.movedEdges, minMoved, level.edges) &&
        integer(level.observedEdges, level.movedEdges, level.edges) &&
        integer(level.guardedEdges, 0, level.observedEdges-level.movedEdges) &&
        (level.indices === undefined || (i === 0 && level.indices === 'runs')) &&
        (sparse || level.coding === 'dense' || level.coding === 'range' || level.coding === undefined),
        'Invalid geometry level');
      const indices = i === 0 ? count : 0;
      const minPayload = sparse ? 4+2*level.movedEdges : level.edges;
      check(integer(level.rawBytes, 24+minPayload+(level.indices ? 2 : indices),
        24+level.edges+5*indices), 'Invalid uncompressed geometry size');
      add(level, 8*count+1024, false);
      parents = level.triangles;
      if (level.texture != null) {
        const {resolution:r, width:w, height:h} = level.texture;
        check(integer(r,4,32) && integer(w,1,4096) && integer(h,1,4096) &&
          !(w%(r+2)) && !(h%(r+2)) && w*h >= count*(r+2)**2, 'Invalid photo dimensions');
        if(level.texture.codec!==undefined)validateBands(level.texture);
        add(level.texture, 4*w*h+65536, true);
      }
    }
  }
  check(totals.every((n,i) => n === header.pages[i].triangles), 'Incomplete page partition');
  for (const [i,{images,records}] of groups.entries()) {
    let end = 0, previous;
    records.sort((a,b) => a.offset-b.offset);
    for (const record of records) {
      // Adjacent levels may deliberately share one photo.
      if (images && previous && previous.offset === record.offset) {
        check(['bytes','sha256','width','height','resolution','codec','prefixBytes','prefixSha256']
          .every(k => previous[k] === record[k]),
          'Conflicting photo aliases');
        continue;
      }
      check(record.offset === end, 'Missing or overlapping bundle ranges');
      end += record.bytes;
      previous = record;
    }
    check(end === index.bundles[i].bytes, 'Unreferenced bundle bytes');
  }
}

// A custom transport may ignore the signal. Stop waiting for it anyway,
// and keep a rejection handler on the interrupted promise.
function waitFor(request, signal) {
  if (!signal) return request;
  return new Promise((resolve, reject) => {
    const stop = () => reject(signal.reason);
    if (signal.aborted) stop();
    else signal.addEventListener('abort', stop, {once:true});
    Promise.resolve(request).then(resolve,reject).finally(() => {
      signal.removeEventListener('abort',stop);
    });
  });
}

/** Use the original header and buffer from a completed readBase call in
 * this worker. Treat the buffer and the trusted manifest as read-only. */
export function openDetail(header, source, transfer, index, read) {
  const binding = completed.get(source);
  check(binding && binding.header === header && binding.digest === transfer?.sha256 &&
    index?.format === 'MVD1' &&
    transfer.sha256 === index.baseSha256 && header.triangles === index.baseTriangles &&
    source instanceof ArrayBuffer && source.byteLength === 6*header.vertices+12*header.triangles &&
    Array.isArray(index.tiles) && Array.isArray(index.bundles) && typeof read === 'function',
    'Manifest does not match the base');
  validateIndex(header, index);

  function tileFor(id) {
    check(integer(id, 0, index.tiles.length-1), 'Unknown tile');
    return index.tiles[id];
  }
  async function range(entry, limit, signal) {
    signal?.throwIfAborted();
    const file = index.bundles[entry.bundle];
    check(integer(entry.bundle, 0, index.bundles.length-1) && hash(entry.sha256) &&
      integer(file?.bytes, 1, 100000000) && integer(entry.bytes, 1, limit) &&
      integer(entry.offset, 0, file.bytes-entry.bytes), 'Invalid bundle range');
    const bytes = await waitFor(read(file.url,entry.offset,entry.bytes,file.bytes,signal), signal);
    signal?.throwIfAborted();
    await authenticate(bytes,entry);
    signal?.throwIfAborted();
    return bytes;
  }
  async function* refinements(id, {level=2, signal, morph=false, gpu=false, gpuCompact=false}={}) {
    signal?.throwIfAborted();
    const tile = tileFor(id);
    check(integer(level, 0, 2), 'Invalid requested level');
    const chunks = [];
    const cache = new ParentTopologyCache(8*MiB);
    const depth = Math.min(level,tile.levels.length);
    for (let i = 0; i < depth; i++) {
      const info = tile.levels[i];
      chunks.push(await range(info, 8*tile.baseTriangles+1024,signal));
      const patch = await decodePatch(header,source,tile,chunks,{cache,keepParent:i+1<depth,signal,morph,gpu,gpuCompact});
      signal?.throwIfAborted();
      yield {level:i+1, page:tile.page, ...patch};
    }
  }
  // Adjacent complete gzip members share a single HTTP request. Publication
  // is backpressured by the caller. The second level only depends on the
  // previous lossless indexed state, never on its expanded output buffers.
  async function streamTile(id, {level=2, signal, morph=false, gpu=false, gpuCompact=false,
    onLevel, onPhoto, open=read.open}={}) {
    check(typeof open==='function'&&integer(level,1,2)&&typeof onLevel==='function',
      'Expected a streaming transport, a level and a geometry callback');
    const tile=tileFor(id), parts=tile.levels.slice(0,level);
    const chunks=[], cache=new ParentTopologyCache(8*MiB);
    async function receive(records, callbacks) {
      const head=records[0], tail=records.at(-1);
      const file=index.bundles[head.bundle], start=head.offset, end=tail.offset+tail.bytes;
      signal?.throwIfAborted();
      const pending=Promise.resolve(open(file.url,start,end-start,file.bytes,signal)).then(body=>{
        if(signal?.aborted){cancel(body,signal.reason);signal.throwIfAborted();}
        return body;
      });
      const body=await waitFor(pending,signal);
      return readDetailRange(body,{start,end,requests:records.map(segment=>({segment}))},
        {signal,...callbacks});
    }
    const geometry=async ({bytes})=>{
      chunks.push(new Uint8Array(bytes));
      const patch=await decodePatch(header,source,tile,chunks,{cache,keepParent:chunks.length<parts.length,
        signal,morph,gpu,gpuCompact});
      signal?.throwIfAborted();
      await onLevel({level:chunks.length,page:tile.page,...patch});
    };
    const [a,b]=parts;
    if(b&&a.bundle===b.bundle&&a.offset+a.bytes===b.offset){
      await receive(parts,{onSegment:geometry});
    }else for(const entry of parts)await receive([entry],{onSegment:geometry});
    if(onPhoto){
      for(let i=parts.length-1;i>=0;i--){
        const layout=parts[i].texture;
        if(!layout)continue;
        const emit=({bytes},prefix)=>{
          signal?.throwIfAborted();
          if(!layout.codec)checkWebP(new Uint8Array(bytes),layout.width,layout.height);
          return onPhoto({bytes,layout,level:i+1,prefix});
        };
        await receive([layout],{onPrefix:item=>emit(item,true),onSegment:item=>emit(item,false)});
        break;
      }
    }
  }
  async function photo(id, level, signal) {
    signal?.throwIfAborted();
    const tile = tileFor(id);
    check(integer(level, 0, 2), 'Invalid requested level');
    for (let i = Math.min(tile.levels.length,level)-1; i >= 0; i--) {
      const image = tile.levels[i].texture;
      if (!image) continue;
      const {resolution:r, width:w, height:h} = image;
      const bytes = await range(image,4*w*h+65536,signal);
      if(image.codec!==undefined){
        await authenticate(bytes.subarray(0,image.prefixBytes),{bytes:image.prefixBytes,sha256:image.prefixSha256});
        signal?.throwIfAborted();
        return {...image,bytes,level:i+1,layout:{...image}};
      }
      checkWebP(bytes, w, h);
      return {bytes, width:w, height:h, resolution:r, level:i+1};
    }
    return null;
  }
  // Optional topology is never fetched or imported on the startup path.
  // The transport can have a different directory from the MVD1 bundles.
  async function openEdits(bytes, descriptor, readEdits) {
    check(indexDigests.has(index) && typeof readEdits === 'function',
      'Use an authenticated readIndex result for topology edits');
    const {readEditIndex,editBatches} = await import('./edit-stream.mjs');
    const doc = await readEditIndex(bytes,descriptor,{
      baseSha256:index.baseSha256, parentSha256:indexDigests.get(index), tiles:index.tiles,
    });
    const fetchRange = (...args) => waitFor(readEdits(...args),args[4]);
    return {index:doc, edits(id,options) {
      tileFor(id);
      return editBatches(doc,id,fetchRange,options);
    }};
  }
  return {refinements, streamTile, photo, openEdits};
}
