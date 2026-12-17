// MVD2 atomic edit decoder. All coordinates are still integer steps.
// The enclosing stream provides the parent identity and world-space scale.
const limit = 32 * 1024 * 1024, low = 1 << 23, scale = 4096;

function check(ok, message) {
  if (!ok) throw new Error('MVD2: ' + message);
}

const crcTable = Uint32Array.from({length: 256}, (_, i) => {
  for (let j = 0; j < 8; ++j) i = (i >>> 1) ^ ((i & 1) ? 0xedb88320 : 0);
  return i;
});

function updateCRC(crc, bytes) {
  for (let i = 0; i < bytes.length; ++i) crc = (crc >>> 8) ^ crcTable[(crc ^ bytes[i]) & 255];
  return crc;
}

class Cursor {
  constructor(data) {
    this.data = data;
    this.i = 0;
  }
  take(count) {
    const start = this.i;
    this.i += count;
    check(this.i <= this.data.length, 'truncated payload');
    return this.data.subarray(start, this.i);
  }
  byte() {
    check(this.i < this.data.length, 'truncated payload');
    return this.data[this.i++];
  }
  uint() {
    let n = 0;
    // A difference between two signed int32 values can need 33 bits.
    for (let multiplier = 1; multiplier <= 2**28; multiplier *= 128) {
      const b = this.byte();
      n += (b & 127) * multiplier;
      if (b < 128) {
        check(multiplier === 1 || b !== 0, 'noncanonical integer');
        return n;
      }
    }
    throw new Error('MVD2: overlong integer');
  }
  signed() {
    const x = this.uint();
    return x % 2 ? -(x + 1) / 2 : x / 2;
  }
  finish() {
    check(this.i === this.data.length, 'unused payload bytes');
  }
}

async function inflate(payload, size, signal) {
  const view = new DataView(payload.buffer, payload.byteOffset, payload.byteLength);
  check(payload.length >= 18 && view.getUint32(0) === 0x1f8b0800 &&
        view.getUint32(payload.length - 4, true) === size, 'invalid gzip framing');
  // Native gzip readers can silently concatenate members, including empty
  // prefixes. Bound the single DEFLATE stream and verify its trailer here.
  const stream = new Blob([payload.subarray(10, -8)]).stream();
  const reader = stream.pipeThrough(new DecompressionStream('deflate-raw')).getReader();
  const raw = new Uint8Array(size);
  let offset = 0;
  try {
    while (true) {
      signal?.throwIfAborted();
      const {done, value} = await reader.read();
      if (done) break;
      check(offset + value.length <= size, 'inflate overflow');
      raw.set(value, offset);
      offset += value.length;
    }
  } finally {
    reader.cancel().catch(() => {});
    reader.releaseLock();
  }
  check(offset === size, 'incorrect decoded size');
  check((~updateCRC(-1, raw) >>> 0) === view.getUint32(payload.length - 8, true),
        'invalid gzip checksum');
  return raw;
}

function decodeContext(cursor, target) {
  const size = cursor.uint(), tag = cursor.byte();
  check(size <= target.length, 'context overflow');
  if (tag === 0) {
    target.set(cursor.take(size));
  } else if (tag === 1) {
    check(size >= 2, 'invalid constant context');
    target.fill(cursor.byte(), 0, size);
  } else {
    check(tag === 2, 'invalid context mode');
    const count = cursor.byte() + 1;
    check(count >= 2 && count <= size, 'invalid alphabet size');
    const lookup = new Uint8Array(scale), freq = new Uint16Array(256), start = new Uint16Array(256);
    let total = 0, previous = -1;
    for (let i = 0; i < count; ++i) {
      const s = cursor.byte(), f = i + 1 < count ? cursor.uint() : scale - total;
      check(s > previous && f >= 1 && f <= scale - total, 'invalid frequency table');
      start[s] = total;
      freq[s] = f;
      lookup.fill(s, total, total + f);
      total += f;
      previous = s;
    }
    const bytes = cursor.take(4);
    let state = new DataView(bytes.buffer, bytes.byteOffset, 4).getUint32(0, true);
    check(state >= low && state < low * 256, 'invalid initial state');
    for (let i = 0; i < size; ++i) {
      const slot = state & 4095, symbol = lookup[slot];
      target[i] = symbol;
      state = freq[symbol] * (state >>> 12) + slot - start[symbol];
      while (state < low) state = state * 256 + cursor.byte();
    }
    check(state === low, 'invalid final state');
  }
  return size;
}

function decodeRans(payload, size, lanes) {
  const cursor = new Cursor(payload), raw = new Uint8Array(size);
  let offset = 0;
  for (let lane = 0; lane < lanes; ++lane) offset += decodeContext(cursor, raw.subarray(offset));
  cursor.finish();
  check(offset === size, 'incorrect decoded size');
  return raw;
}

function readAxis(cursor, delta, axis, n) {
  const tag = cursor.byte(), mode = tag & 63;
  check(tag < 128 && mode <= 34, 'invalid residual mode');
  let codes;
  if (mode) {
    codes = new Float64Array(n);
    const stride = Math.ceil(n / 8);
    for (let bit = 1; bit < mode; ++bit) {
      const plane = cursor.take(stride);
      check(n % 8 === 0 || !(plane[stride-1] & ((1 << (8-n%8))-1)), 'nonzero bitplane padding');
      for (let i = 0; i < n; ++i) {
        codes[i] = codes[i] * 2 + ((plane[i >> 3] >> (7 - (i & 7))) & 1);
      }
    }
  }
  let previous = 0;
  for (let i = 0; i < n; ++i) {
    const x = codes ? codes[i] : cursor.uint();
    const value = (tag & 64 ? previous : 0) + (x % 2 ? -(x + 1) / 2 : x / 2);
    check(value >= -(2**31) && value < 2**31, 'residual overflow');
    delta[i*3 + axis] = previous = value;
  }
}

function triangles(cursor, n, f) {
  const faces = new Uint32Array(f*3);
  let frontier = 0;
  function vertex() {
    const id = frontier + cursor.signed();
    check(id >= 0 && id < n, 'invalid local index');
    return id;
  }
  for (let i = 0; i < faces.length; i += 3) {
    const tag = cursor.byte();
    if (tag) {
      check(i > 0 && tag <= 9, 'invalid edge reuse');
      const j = Math.floor((tag-1)/3), k = (tag-1)%3;
      faces[i+k] = faces[i-3+j];
      faces[i+(k+1)%3] = faces[i-3+(j+2)%3];
      faces[i+(k+2)%3] = vertex();
    } else {
      faces[i] = vertex();
      faces[i+1] = vertex();
      faces[i+2] = vertex();
    }
    const a = faces[i], b = faces[i+1], c = faces[i+2];
    check(a !== b && b !== c && a !== c, 'invalid local triangle');
    frontier = Math.max(frontier, a+1, b+1, c+1);
  }
  return faces;
}

function readUV(cursor, anchors, faces, simplex) {
  const m = faces.length, uv = new Uint16Array(2*m);
  if (simplex) {
    const bytes = cursor.take(Math.ceil(3*m/8)), tail = (3*m)%8;
    check(!tail || !(bytes[bytes.length-1] >>> tail), 'nonzero UV padding');
    // Zero means no previous corner. Store one plus the last pair's offset.
    const last = new Uint32Array(anchors.length/3);
    const word = () => cursor.byte() + 256*cursor.byte();
    for (let i = 0; i < m; ++i) {
      const bit = 3*i, j = bit >>> 3, id = faces[i];
      const tag = ((bytes[j] | ((bytes[j+1] ?? 0) << 8)) >>> (bit & 7)) & 7;
      let b = 0, c = 0;
      if (!tag) {
        const prior = last[id];
        b = prior ? uv[prior-1] : anchors[id*3+1];
        c = prior ? uv[prior] : anchors[id*3+2];
      } else if (tag === 2) b = 65535;
      else if (tag === 3) c = 65535;
      else if (tag >= 4) {
        if (tag !== 5) b = word();
        if (tag === 5 || tag === 7) c = word();
        if (tag === 6) c = 65535-b;
      }
      check(b+c <= 65535, 'invalid material coordinates');
      uv[2*i] = b;
      uv[2*i+1] = c;
      last[id] = 2*i+1;
    }
  } else {
    const planes = cursor.take(4*m);
    for (let i = 0; i < m; ++i) {
      const j = faces[i] * 3;
      uv[2*i] = anchors[j+1] + planes[i] + 256*planes[i+m];
      uv[2*i+1] = anchors[j+2] + planes[i+2*m] + 256*planes[i+3*m];
      check(uv[2*i]+uv[2*i+1] <= 65535, 'invalid material coordinates');
    }
  }
  return uv;
}

function mask(cursor,n) {
  const bytes=cursor.take(Math.ceil(n/8));
  if(n%8)check(!(bytes[bytes.length-1]>>>(n%8)),'nonzero bit padding');
  return bytes;
}

function inherited(cursor,p,r,n,parent) {
  check(parent instanceof Uint32Array && parent.length===p*3,'missing canonical parent indices');
  const bytes=cursor.take(4);
  const crc=new DataView(bytes.buffer,bytes.byteOffset,4).getUint32(0,true);
  const remove=new Uint32Array(r), layout=cursor.byte();
  if(layout===1) {
    const range=cursor.take(8), v=new DataView(range.buffer,range.byteOffset,8);
    const start=v.getUint32(0,true), span=v.getUint32(4,true);
    check(span>=r && span<=p-start,'invalid removal span');
    const bits=mask(cursor,span);
    let k=0;
    for(let i=0;i<span;i++)if(bits[i>>3]&(1<<(i&7)))remove[k++]=start+i;
    check(k===r && remove[0]===start && remove[r-1]===start+span-1,'invalid removal bitmap');
  }else{
    check(layout===0,'invalid removal encoding');
    let first=0;
    for(let i=0;i<r;i++){
      const id=first+cursor.uint();
      check(id<p,'invalid removal index');
      remove[i]=id;
      first=id+1;
    }
  }
  // Canonicalize by first use. GPU and CPU IDs need not have the same
  // numerical values, but their equality pattern must match exactly.
  const local=new Map(), faces=new Uint32Array(r*3);
  const words=new DataView(faces.buffer);
  for(let i=0;i<r;i++){
    for(let j=0;j<3;j++){
      const id=parent[remove[i]*3+j];
      let k=local.get(id);
      if(k===undefined){k=local.size;local.set(id,k);}
      words.setUint32(4*(3*i+j),k,true);
    }
  }
  check(local.size===n && (~updateCRC(-1,new Uint8Array(faces.buffer))>>>0)===crc,
    'wrong parent topology');
  if(new Uint8Array(new Uint16Array([1]).buffer)[0]!==1)
    for(let i=0;i<faces.length;i++)faces[i]=words.getUint32(i*4,true);
  for(let i=0;i<faces.length;i+=3)check(faces[i]!==faces[i+1] && faces[i]!==faces[i+2] &&
    faces[i+1]!==faces[i+2],'degenerate parent triangle');
  const present=mask(cursor,n), ids=new Uint32Array(n), delta=new Int32Array(3*n);
  let count=0;
  for(let i=0;i<n;i++)if(present[i>>3]&(1<<(i&7)))ids[count++]=i;
  for(let first=0;first<count;first+=512){
    const size=Math.min(count-first,512);
    for(let j=0;j<3;j++){
      const width=cursor.byte();
      check(width<=32,'invalid displacement width');
      for(let b=0;b<width;b++){
        const plane=mask(cursor,size);
        if(b===width-1)check(plane.some(Boolean),'redundant displacement plane');
        for(let i=0;i<size;i++)delta[3*ids[first+i]+j]|=((plane[i>>3]>>>(i&7))&1)<<b;
      }
      for(let i=0;i<size;i++){
        const k=3*ids[first+i]+j,z=delta[k];
        delta[k]=(z>>>1)^-(z&1);
      }
    }
  }
  for(let i=0;i<count;i++){
    const k=3*ids[i];
    check(delta[k] || delta[k+1] || delta[k+2],'inactive displacement marked active');
  }
  return {remove,faces,delta};
}

function unpack(raw, p, r, n, f, flags, parent) {
  const cursor = new Cursor(raw);
  function indices(target, stride, gaps = false) {
    let previous = 0;
    for (let i = 0; i < target.length; i += stride) {
      const id = previous + (gaps ? cursor.uint() : cursor.signed());
      check(id >= 0 && id < p, 'invalid parent index');
      target[i] = id;
      previous = id + (gaps ? 1 : 0);
    }
    return target;
  }
  const shared=flags===3?inherited(cursor,p,r,n,parent):null;
  const remove = shared?.remove ?? indices(new Uint32Array(r), 1, true);
  const anchors = new Uint32Array(3*n);
  if (flags < 2) {
    indices(anchors, 3);
    const weights = cursor.take(4*n);
    for (let i = 0; i < n; ++i) {
      const b = weights[i] + 256*weights[i+n], c = weights[i+2*n] + 256*weights[i+3*n];
      check(b+c <= 65535, 'invalid anchor coordinates');
      anchors[i*3+1] = b;
      anchors[i*3+2] = c;
    }
  }
  const delta = shared?.delta ?? new Int32Array(3*n);
  if (!shared) for (let axis = 0; axis < 3; ++axis) readAxis(cursor, delta, axis, n);
  const faces = shared?.faces ?? triangles(cursor, n, f);
  if (flags >= 2) {
    cursor.finish();
    const uv = new Uint16Array(f*6);
    let next = 0;
    for (let i = 0; i < faces.length; ++i) {
      const id = faces[i], b = i%3 === 1 ? 65535 : 0, c = i%3 === 2 ? 65535 : 0;
      uv[2*i] = b;
      uv[2*i+1] = c;
      check(id <= next, 'noncanonical correction vertex order');
      if (id === next) {
        anchors[id*3] = remove[Math.floor(i/3)];
        anchors[id*3+1] = b;
        anchors[id*3+2] = c;
        ++next;
      }
    }
    check(next === n, 'unused correction vertex');
    return {remove, anchors, delta, faces, sources:remove.slice(), uv,
            colors:new Uint8Array(n*3), confidence:new Uint8Array(f)};
  }
  const sources = indices(new Uint32Array(f), 1);
  const uv = readUV(cursor, anchors, faces, flags);
  const rgb = cursor.take(3*n), colors = new Uint8Array(3*n);
  let red = 0, green = 0, blue = 0;
  for (let i = 0; i < n; ++i) {
    red += rgb[i];
    green += rgb[i+n];
    blue += rgb[i+2*n];
    colors[3*i] = red + green;
    colors[3*i+1] = green;
    colors[3*i+2] = blue + green;
  }
  const confidence = cursor.take(f).slice();
  cursor.finish();
  return {remove, anchors, delta, faces, sources, uv, colors, confidence};
}

/** Decode a complete batch, leaving the parent untouched on any failure. */
export async function decodeEditBatch(bytes, {parentFaces, parentIndices, signal} = {}) {
  signal?.throwIfAborted();
  if (bytes instanceof ArrayBuffer) bytes = new Uint8Array(bytes);
  check(bytes instanceof Uint8Array && bytes.length >= 36 && bytes.length <= 36 + limit,
        'invalid batch length');
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.length);
  const word = i => view.getUint32(i, true);
  const flags = view.getUint16(6, true);
  check(view.getUint32(0) === 0x4d564432 && bytes[4] === 1 && bytes[5] < 2 &&
        (flags === 0 || (flags <= 2 && word(20) > 0) ||
         (flags===3 && word(20)>0 && bytes[5]===0)), 'invalid header');
  const p = word(8), r = word(12), n = word(16), f = word(20), size = word(24);
  check(p === parentFaces && p >= 1 && p <= 2**20, 'invalid parent face count');
  check(r <= p && n <= 2**18 && f <= 2**18 &&
        ((n >= 3 && f > 0) || (!n && !f && r > 0)), 'invalid edit counts');
  const tags = flags === 1 ? Math.ceil(9*f/8) : 0;
  if (flags >= 2) check(r === f && n <= 3*f, 'invalid correction counts');
  const min = flags===3 ? 5+Math.min(r,8+Math.ceil(r/8))+Math.ceil(n/8) :
    flags === 2 ? r + 2*f + 5 : r + 8*n + 4*f + 3 + (flags ? tags : 12*f);
  const max = flags===3 ? 5+Math.max(3*r,8+Math.ceil(p/8))+Math.ceil(n/8)+12*n+3*Math.ceil(n/512)+96 :
    flags === 2 ? 3*r + 15*n + 10*f + 3 : 3*r + 25*n + 26*f + 3 + tags;
  check(size >= min && size <= Math.min(limit, max) &&
        word(28) === bytes.length-36 && word(28) > 0, 'invalid payload size');
  const payload = bytes.subarray(36);
  const crc = updateCRC(updateCRC(-1, bytes.subarray(0, 32)), payload);
  check((~crc >>> 0) === word(32), 'checksum mismatch');
  const raw = bytes[5] ? decodeRans(payload, size, flags === 2 ? 3 : 9)
                       : await inflate(payload, size, signal);
  signal?.throwIfAborted();
  return unpack(raw, p, r, n, f, flags, parentIndices);
}
