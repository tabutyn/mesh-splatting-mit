import assert from 'node:assert/strict';
import {selectDetail} from '../web/select.mjs';
import {MeshTransition,PatchPhotos} from '../web/multiview-transition.mjs';

const transition=new MeshTransition(200);
assert.deepEqual(transition.advance(2,0,50),{level:0,amount:0,active:false});
assert.deepEqual(transition.advance(2,1,0),{level:1,amount:0,active:true});
for(let i=0;i<4;i++)transition.advance(2,1,50);
assert.deepEqual(transition.advance(2,1,1000),{level:1,amount:1,active:false});
assert.deepEqual(transition.advance(2,2,5000),{level:2,amount:.15625,active:true});
assert.deepEqual(transition.advance(2,2,50),{level:2,amount:.5,active:true});
assert.deepEqual(transition.advance(0,2,0),{level:2,amount:.5,active:true});
assert.deepEqual(transition.advance(0,2,50),{level:2,amount:.15625,active:true});
assert.deepEqual(transition.advance(0,2,50),{level:1,amount:1,active:true});
for(let i=0;i<4;i++)transition.advance(0,2,50);
assert.deepEqual(transition.advance(0,2,10),{level:0,amount:0,active:false});
assert.deepEqual(new MeshTransition(0).advance(2,2,0),{level:2,amount:1,active:false});
for(const args of [[3,2,10],[1,-1,50],[1,2,NaN],[0,2,-1]]) {
  assert.throws(()=>transition.advance(...args),RangeError);
}
assert.throws(()=>new MeshTransition(-1),RangeError);
const scrub=new MeshTransition(200);
for(const target of [2,1.5,1.75,1,.5,.25,0,2]){
  for(let i=0;i<10;i++)scrub.advance(2,2,50,target);
  const held=scrub.advance(2,2,5000,target);
  assert.equal(scrub.position,target);
  assert.equal(held.level,Math.ceil(target));
  assert.equal(held.active,false);
  if(target%1===.5)assert.equal(held.amount,.5);
}
for(const target of [-.1,NaN,Infinity,2.01])assert.throws(()=>scrub.advance(2,2,5,target),RangeError);
assert.equal(new MeshTransition(0).advance(2,1,0,1.75).level,1);

// Crossing a rung takes one rendered endpoint even on an uneven clock.
for (const direction of [1,-1]) {
  const c=new MeshTransition(197);
  c.position=1-direction*.071;
  assert.deepEqual(c.advance(1+direction,2,39),{level:1,amount:1,active:true});
  assert.equal(c.position,1);
  const moving=c.advance(1+direction,2,19);
  assert.equal(moving.level,direction===1?2:1);
  assert.ok(moving.amount>0 && moving.amount<1);
  const hold=c.advance(1-direction,2,0);
  assert.deepEqual(hold,moving);
}

// A photo can lose its budget while geometry stays visible. Rebind both
// draws before disposing the old texture, even on a rapid reversal.
for (const shared of [true,false]) {
  const events=[];
  const levels=[0,shared?0:256].map(offset=>({texture:{bundle:2,offset}}));
  const cache=new PatchPhotos(levels,()=>events.push('bind'));
  const texture=id=>({dispose(){
    assert.ok(!cache.slots.some(p=>p?.map===this));
    events.push(id);
  }});
  cache.install(2,texture('fine'));
  for(let i=0;i<4;i++)cache.advance(2,50);
  assert.equal(cache.slots[1].blend,1);
  cache.advance(0,50);
  const partial=cache.slots[1].blend;
  assert.ok(partial>0&&partial<1);
  cache.advance(2,50);
  assert.equal(cache.slots[1].blend,1);
  for(let i=0;i<5;i++)cache.advance(1,50);
  assert.equal(cache.slots[1].blend,1);
  if(shared){
    assert.equal(cache.slots[0],cache.slots[1]);
    assert.throws(()=>cache.install(1,{}),/duplicate/);
    cache.advance(0,0,false);
    assert.deepEqual(events,['bind','bind','fine']);
  }else{
    cache.install(1,texture('coarse'));
    for(let i=0;i<5;i++)cache.advance(1,50);
    assert.equal(cache.slots[1],null);
    assert.equal(cache.slots[0].blend,1);
    cache.advance(0,0,false);
    assert.deepEqual(events,['bind','bind','bind','fine','bind','coarse']);
  }
  assert.deepEqual(cache.slots,[null,null]);
}
let disposed=0;
const alias=new PatchPhotos([1,2].map(()=>({texture:{bundle:1,offset:0}})),()=>{});
alias.install(1,{dispose(){disposed++;}});
alias.advance(2,50);
assert.equal(alias.slots[1].ageMs,50);
alias.dispose();alias.dispose();
assert.equal(disposed,1);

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
