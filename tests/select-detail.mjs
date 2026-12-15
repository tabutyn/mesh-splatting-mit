import assert from 'node:assert/strict';
import {selectDetail} from '../web/select.mjs';

const level = (triangles, bytes, width) => ({
  triangles, bytes, texture: {width, height:width, bytes:width * 3},
});
const index = {
  tiles: [
    {id:0, bounds:[-2,-2,0,2,2,1], edgeMeters:1, levels:[level(4,50,10), level(16,80,20)]},
    {id:1, bounds:[4,-2,0,8,2,1], edgeMeters:1, levels:[level(4,55,10), level(16,85,20)]},
    {id:2, bounds:[-1,-1,0,1,1,1], edgeMeters:5, levels:[]},
  ],
};
const view = (height, options={}) => selectDetail(index, {
  eye:[0,0,height+1], focalPixels:80, visible:(_, id) => id !== 1, ...options,
});
const first = height => view(height).patches[0]?.level ?? 0;
assert.deepEqual([30,20,15,10,5,0].map(first), [0,1,1,2,2,2]);
assert.deepEqual(view(0), {
  patches:[{id:0, level:2, photoLevel:2}],
  triangles:20, geometryBytes:130, photoBytes:1600, photoTransferBytes:60,
});
const coarse = view(2, {maxTriangles:19});
assert.equal(coarse.patches[0].level, 1);
assert.equal(coarse.geometryBytes, 50);
assert.equal(view(2, {maxLevel:1}).patches[0].level, 1);
assert.equal(view(2, {maxPhotoBytes:400}).patches[0].photoLevel, 1);
assert.equal(view(2, {maxPhotoBytes:399}).patches[0].photoLevel, 0);
assert.equal(view(2, {maxPhotoBytes:0}).triangles, 20);
for (const opts of [{maxTiles:0}, {maxTriangles:3}, {maxLevel:0}, {visible:() => false}]) {
  assert.deepEqual(view(1, opts).patches, []);
}
assert.equal(view(11, {previous:view(9)}).patches[0].level, 2);
assert.equal(view(11, {previous:view(9), hysteresis:0}).patches[0].level, 1);
assert.equal(view(12, {previous:view(9)}).patches[0].level, 1);
assert.equal(view(30, {previous:view(9)}).patches.length, 0);
const both = {visible:() => true};
assert.deepEqual(view(6, {...both, maxTriangles:20}).patches.map(p=>p.level), [1,1]);
assert.equal(view(6, {...both, maxTiles:1}).patches[0].id, 0);
assert.equal(view(6, {...both, maxTiles:1, eye:[4.1,0,1]}).patches[0].id, 1);
assert.equal(view(6, {...both, maxTiles:2}).geometryBytes, 270);
assert.equal(view(6, {...both, maxTiles:2}).photoBytes, 3200);
for (const opts of [{eye:[1,2]}, {eye:[0,0,NaN]}, {maxTiles:-1}, {focalPixels:0},
  {maxLevel:3}, {maxTriangles:Infinity}, {maxPhotoBytes:5.6}, {hysteresis:1}]) {
  assert.throws(() => view(2, opts), RangeError);
}
