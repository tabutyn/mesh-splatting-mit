// Select additive MVD1 working sets. The renderer supplies a camera and a
// visibility predicate in the same metric frame as the exported bounds.
const MiB = 1024 * 1024;

function requireValue(test, field) {
  if (!test) throw new RangeError('Invalid ' + field);
}

/**
 * Plan a new view of a validated MVD1 index, without starting any transfers.
 * Retain both geometry layers for a fine patch, but only one photo texture.
 * previous can be the last plan for this same index.
 */
export function selectDetail(index, {
  eye, focalPixels, visible = () => true, pixelsPerEdge = 4,
  maxLevel = 2, maxTiles = 48, maxTriangles = 1_500_000,
  maxPhotoBytes = 64 * MiB, hysteresis = 0.15, previous,
} = {}) {
  requireValue(eye?.length === 3 && Array.from(eye).every(Number.isFinite), 'eye');
  for (const [key, n] of Object.entries({focalPixels, pixelsPerEdge})) {
    requireValue(Number.isFinite(n) && n > 0, key);
  }
  for (const [key, n] of Object.entries({maxTiles, maxTriangles, maxPhotoBytes, maxLevel})) {
    requireValue(Number.isSafeInteger(n) && n >= 0, key);
  }
  requireValue(maxLevel <= 2, 'maxLevel');
  requireValue(Number.isFinite(hysteresis) && hysteresis >= 0 && hysteresis < 1, 'hysteresis');
  requireValue(typeof visible === 'function', 'visibility predicate');
  const prior = new Map(previous?.patches.map(p => [p.id, p.level]));
  const work = [];
  for (const tile of index.tiles) {
    if (!maxLevel || !tile.levels.length || !visible(tile.bounds, tile.id)) continue;
    const b = tile.bounds;
    let d2 = 0;
    for (let j = 0; j < 3; j++) {
      const gap = Math.max(b[j] - eye[j], eye[j] - b[j+3], 0);
      d2 += gap * gap;
    }
    // The nearest point accounts for large patches with a distant center.
    // Each subdivision roughly halves the remaining projected edge length.
    const px = tile.edgeMeters * focalPixels / Math.max(1e-9, Math.sqrt(d2));
    for (let level = 1; level <= Math.min(tile.levels.length, maxLevel); level++) {
      const retained = (prior.get(tile.id) ?? 0) >= level;
      const priority = px / (2 ** (level - 1)) / (retained ? 1 - hysteresis : 1);
      if (priority < pixelsPerEdge) break;
      work.push({tile, level, priority});
    }
  }
  // Parents always precede their children. Stable ties make deterministic
  // replacement possible even when the eye is inside multiple bounds.
  work.sort((a, b) => b.priority - a.priority || a.level - b.level || a.tile.id - b.tile.id);
  const selected = new Map();
  let triangles = 0, geometryBytes = 0, photoBytes = 0, photoTransferBytes = 0;
  for (const {tile, level} of work) {
    let patch = selected.get(tile.id);
    if (level !== (patch?.level ?? 0) + 1 || (!patch && selected.size >= maxTiles)) continue;
    const record = tile.levels[level-1];
    if (triangles + record.triangles > maxTriangles) continue;
    triangles += record.triangles;
    geometryBytes += record.bytes;
    if (!patch) {
      patch = {id:tile.id, level:0, photoLevel:0};
      selected.set(tile.id, patch);
    }
    patch.level = level;
  }
  // Photos have a separate budget. Prefer a coarse image over no image
  // when its finer successor would exceed the decoded RGBA allocation.
  for (const patch of selected.values()) {
    const tile = index.tiles[patch.id];
    for (let k = patch.level; k >= 1; k--) {
      const image = tile.levels[k-1].texture;
      if (!image) continue;
      const bytes = image.width * image.height * 4;
      if (photoBytes + bytes > maxPhotoBytes) continue;
      photoBytes += bytes;
      photoTransferBytes += image.bytes;
      patch.photoLevel = k;
      break;
    }
  }
  return {patches:[...selected.values()], triangles, geometryBytes, photoBytes, photoTransferBytes};
}
