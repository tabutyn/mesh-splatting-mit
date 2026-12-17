// Local example. The host serves an allowlist under one random loopback URL.
import * as THREE from './three.module.js';
import {readBase, readIndex, openDetail} from './stream.mjs';
import {prepareBasis, expandParent, installParentMorph} from './ancestry.mjs';
import {selectDetail} from './select.mjs';
import {supportsGpuPatches, createGpuPatch, installBaseWire, canonicalIndices} from './multiview-gpu.mjs';
import {MeshTransition, PatchPhotos} from './multiview-transition.mjs';
import {lightPage, fetchLightField} from './multiview-light-field.mjs';
import {createLighting, installLighting, lightProfile} from './multiview-lighting.mjs';

const $ = id => document.getElementById(id);
const status = $('status');
const style = {
  wire:{value:0}, displaced:{value:0}, enabled:{value:0}, area:{value:0},
  colors:['#699df4','#27d8ae','#ffb34d'].map(c=>new THREE.Color(c)),
  wireColor:{value:new THREE.Color('#4fe9ed')}, displacedRadius:{value:1.7},
};
const reduced = matchMedia('(prefers-reduced-motion: reduce)').matches;
const fmt = n => n.toLocaleString('en-US');

async function get(name) {
  const response = await fetch(name, {redirect:'error'});
  if (!response.ok || !response.body) throw Error('Unavailable file ' + name);
  return response;
}

async function range(name, start, count, total, signal) {
  const span = start + '-' + (start + count - 1);
  const result = await fetch('data/' + name, {signal, redirect:'error', headers:{Range:'bytes=' + span}});
  if (result.status !== 206 || result.headers.get('Content-Range') !== 'bytes ' + span + '/' + total ||
      Number(result.headers.get('Content-Length')) !== count) throw Error('Invalid range response');
  return new Uint8Array(await result.arrayBuffer());
}

async function atlas(bytes, spec) {
  if (spec.layout?.codec === 'avif-rows-v1') {
    const {decodeBands} = await import('./detail-stream.mjs');
    const {pixels} = await decodeBands(bytes,spec.layout);
    const texture = new THREE.DataTexture(new Uint8Array(pixels.data.buffer),pixels.width,pixels.height);
    texture.minFilter = texture.magFilter = THREE.LinearFilter;
    texture.colorSpace = THREE.SRGBColorSpace;
    texture.generateMipmaps = texture.flipY = false;
    texture.needsUpdate = true;
    return texture;
  }
  const bitmap = await createImageBitmap(new Blob([bytes], {type:spec.compactCharts?'image/avif':'image/webp'}),
    {imageOrientation:'none', premultiplyAlpha:'none', colorSpaceConversion:'none'});
  if (bitmap.width !== spec.width || bitmap.height !== spec.height) {
    bitmap.close();
    throw Error('Atlas dimensions disagree');
  }
  const map = new THREE.Texture(bitmap);
  map.minFilter = map.magFilter = THREE.LinearFilter;
  map.colorSpace = THREE.SRGBColorSpace;
  map.generateMipmaps = map.flipY = false;
  map.needsUpdate = true;
  map.onUpdate = () => { bitmap.close(); map.onUpdate = null; };
  map.addEventListener('dispose', () => bitmap.close());
  return map;
}

// Expand only the base corners. An index can hide whole triples without
// disturbing the atlas UVs or the light field's original corner addresses.
function basePage(header, decoded, layout, first, map, fields) {
  const {triangles:n, width:w, height:h} = layout;
  const position = new Uint16Array(n*9), uv = new Uint16Array(n*6);
  const pitch=layout.compactCharts?4:6, border=(pitch-3)/2;
  // Quarter-texel units keep both corners and midpoint samples exactly
  // centered in charts without a guard border.
  if (layout.compactCharts) map.repeat.set(65535/(4*w),65535/(4*h));
  for (let i=0; i<n; i++) {
    const x = (i % (w/pitch))*pitch, y = Math.floor(i/(w/pitch))*pitch;
    for (let k=0; k<3; k++) {
      const v = i*3+k;
      const id = decoded.getUint32(header.vertices*6+((first+i)*3+k)*4, true);
      for (let j=0; j<3; j++) position[3*v+j] = decoded.getUint16(6*id+2*j, true);
      uv[v*2] = Math.round((x+border+(k===1?3:0))*(layout.compactCharts?4:65535/w));
      uv[v*2+1] = Math.round((y+border+(k===2?3:0))*(layout.compactCharts?4:65535/h));
    }
  }
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.BufferAttribute(position,3,true));
  geometry.setAttribute('uv', new THREE.BufferAttribute(uv,2,true));
  const material = new THREE.MeshBasicMaterial({map, side:THREE.DoubleSide, toneMapped:false});
  material.onBeforeCompile = shader => {
    Object.assign(shader.uniforms, {levels:style.enabled, baseTint:{value:style.colors[0]}});
    shader.fragmentShader = 'uniform float levels; uniform vec3 baseTint;\n' +
      shader.fragmentShader.replace('#include <map_fragment>',
        '#include <map_fragment>\n// MVD_FRAGMENT_BEFORE_TINT\n' +
        'if(levels>.5) diffuseColor.rgb=baseTint*(.42+.58*sqrt(dot(diffuseColor.rgb,vec3(.2126,.7152,.0722))));');
  };
  const page = new THREE.Mesh(geometry,material);
  page.userData.mvdLayout = layout;
  if (fields) page.userData.lightField = lightPage(THREE,fields,decoded,header.vertices,first,n);
  const owners = new Uint32Array(n);
  const index = new THREE.BufferAttribute(new Uint32Array(n*3),1).setUsage(THREE.DynamicDrawUsage);
  geometry.setIndex(index);
  let dirty = true;
  page.cover = (parents, id, visible) => {
    if (parents.some(p => p>=n || owners[p] !== (visible ? 0 : id+1))) throw Error('Conflicting parent IDs');
    for (const p of parents) owners[p] = visible ? id+1 : 0;
    dirty = true;
  };
  page.flush = () => {
    if (dirty) {
      let p = 0;
      for (let i=0; i<n; i++) if (!owners[i]) {
        index.array[p++] = 3*i;
        index.array[p++] = 3*i+1;
        index.array[p++] = 3*i+2;
      }
      geometry.setDrawRange(0,p);
      index.needsUpdate = true;
      dirty = false;
    }
    return geometry.drawRange.count/3;
  };
  return page;
}

function orbit(camera, renderer, radius, changed) {
  const canvas = renderer.domElement;
  const pointers = new Map();
  let yaw, pitch, distance;
  function update() {
    pitch = THREE.MathUtils.clamp(pitch,-1.55,1.55);
    distance = THREE.MathUtils.clamp(distance,radius*.05,radius*40);
    camera.position.setFromSphericalCoords(distance,Math.PI/2-pitch,yaw);
    camera.lookAt(0,0,0);
    changed();
  }
  function reset() {
    yaw = .45; pitch = .32;
    const halfFov = Math.atan(Math.tan(camera.fov*Math.PI/360)*Math.min(1,camera.aspect));
    distance = radius * 1.02/Math.sin(halfFov);
    update();
  }
  function resize() {
    renderer.setPixelRatio(Math.min(devicePixelRatio || 1,2));
    renderer.setSize(canvas.clientWidth,canvas.clientHeight,false);
    camera.aspect = canvas.clientWidth/canvas.clientHeight;
    camera.updateProjectionMatrix();
    changed();
  }
  canvas.addEventListener('pointerdown', e => {
    if (pointers.size>=2 || e.button!==0) return;
    canvas.setPointerCapture(e.pointerId);
    pointers.set(e.pointerId,e);
  });
  canvas.addEventListener('lostpointercapture', e => pointers.delete(e.pointerId));
  function span() {
    const [a,b] = pointers.values();
    return Math.max(4,Math.hypot(a.clientX-b.clientX,a.clientY-b.clientY));
  }
  canvas.addEventListener('pointermove', e => {
    const prev = pointers.get(e.pointerId);
    if (!prev) return;
    const before = pointers.size===2 && span();
    pointers.set(e.pointerId,e);
    if (before) distance *= before/span();
    else {
      yaw -= (e.clientX-prev.clientX)*.008;
      pitch += (e.clientY-prev.clientY)*.008;
    }
    update();
  });
  canvas.addEventListener('wheel', e => {
    e.preventDefault();
    distance *= Math.exp(e.deltaY*(e.deltaMode ? .04 : .001));
    update();
  }, {passive:false});
  canvas.addEventListener('keydown', e => {
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    switch (e.key) {
      case 'ArrowLeft': yaw -= .08; break;
      case 'ArrowRight': yaw += .08; break;
      case 'ArrowUp': pitch += .08; break;
      case 'ArrowDown': pitch -= .08; break;
      case '+': case '=': distance /= 1.15; break;
      case '-': distance *= 1.15; break;
      case 'Home': reset(); break;
      default: return;
    }
    e.preventDefault();
    update();
  });
  $('home').onclick = reset;
  window.addEventListener('resize',resize);
  resize();
  reset();
}

function controls(rig,showConfidence) {
  $('surface').disabled = false;
  $('position').oninput = () => { $('phase').textContent = Number($('position').value).toFixed(2); };
  function overlay(e) {
    const colors = ['area','levels','editColors'];
    if (e.target.checked && colors.includes(e.target.id)) {
      for (const id of colors) if (id !== e.target.id) $(id).checked = false;
    }
    style.area.value = Number($('area').checked);
    style.wire.value = $('wire').checked ? (style.area.value ? .42 : .78) : 0;
    style.displaced.value = Number($('moved').checked);
    style.enabled.value = Number($('levels').checked);
    $('legend').hidden = !$('area').checked;
    showConfidence.value = Number($('editColors').checked);
    $('editKey').hidden = !$('editColors').checked;
  }
  for (const id of ['wire','moved','area','levels','editColors']) $(id).onchange = overlay;
  if (!rig) {
    if (!$('notice').textContent) $('notice').textContent = 'Load an MVL1 field to relight this mesh.';
    return;
  }
  $('light').disabled = false;
  function apply(input) {
    rig.set(input);
    const s = rig.snapshot();
    $('mode').value = s.mode;
    $('angles').hidden = s.mode !== 'relit';
    for (const [id,label] of [['azimuth','az'], ['elevation','el']]) {
      $(id).value = s[id];
      $(label).textContent = Math.round(s[id]) + '°';
    }
  }
  $('mode').onchange = () => apply({mode:$('mode').value});
  for (const id of ['azimuth','elevation']) $(id).oninput = () => apply({[id]:Number($(id).value)});
  $('reset').onclick = () => apply({azimuth:null,elevation:null});
  apply({mode:'relit'});
  rig.setVisible(true);
}

async function loadBasis({parent, child, links, stream}) {
  let header;
  for await (const chunk of readBase((await get('parent.mvm')).body,stream,{timeSliceMs:3})) {
    if (chunk.type==='header') header=chunk.header;
    if (chunk.type==='geometry') {
      const bytes=new Uint8Array(await (await get('ancestry.bin')).arrayBuffer());
      return prepareBasis(bytes,links,child,parent,chunk.source,header,{timeSliceMs:3});
    }
  }
  throw Error('Missing overview geometry');
}

async function start() {
  const renderer = new THREE.WebGLRenderer({canvas:$('view'), antialias:true});
  if (!supportsGpuPatches(THREE,renderer)) throw Error('High-precision WebGL2 is required');
  const scene = new THREE.Scene(), group = new THREE.Group();
  scene.background = new THREE.Color('#18242c');
  scene.add(group);
  const cfg = await (await get('config.json')).json();
  const index = await readIndex((await get('index.json')).body,cfg.index);
  const pages = [];
  let header, source, decoded, fields, profile, roots, first=0;
  const overview = new MeshTransition(reduced ? 0 : 500);
  const baseAmount = {value:1};
  let basis;
  if (cfg.hierarchy) {
    $('position').min = '-1';
    $('overviewHint').hidden = false;
    basis = await loadBasis(cfg.hierarchy);
  } else overview.position=1;
  for await (const chunk of readBase((await get('scene.mvm')).body,cfg.base,{basis,timeSliceMs:3})) {
    if (chunk.type === 'header') {
      header = chunk.header;
      group.scale.fromArray(header.extent);
      group.position.copy(group.scale).multiplyScalar(-.5);
      if (cfg.lighting) {
        try {
          profile = lightProfile(cfg.lighting.profile);
          fields = await fetchLightField('scene.mvl',cfg.lighting,
            {sha256:cfg.base.sha256,vertices:header.vertices}, {signal:AbortSignal.timeout(10000)});
        } catch (e) { $('notice').textContent = e.message; }
      }
    } else if (chunk.type === 'geometry') {
      source = chunk.source;
      roots = chunk.roots;
      basis = undefined;
      decoded = new DataView(source);
    } else {
      const layout = header.pages[chunk.page];
      const page = basePage(header,decoded,layout,first,await atlas(chunk.bytes,layout),fields);
      if (roots) {
        const coarse=expandParent(source,roots,first,layout.triangles);
        page.geometry.setAttribute('mvhParent',new THREE.BufferAttribute(coarse,3,true));
        // A page may move outside its fine bounding sphere during collapse.
        page.frustumCulled=false;
      }
      pages.push(page);
      group.add(page);
      first += layout.triangles;
    }
  }
  roots = undefined;
  // Keep compressed geometry only for active tiles. Re-entering L2 can
  // replay the small ranges through the same authentication and decoder
  // after the renderer has released the larger L2 buffers.
  const archives = new WeakMap();
  async function read(name,start,count,total,signal) {
    const archive = archives.get(signal);
    const key = [name,start,count].join('/');
    if (!archive?.has(key)) return range(name,start,count,total,signal);
    const bytes = archive.get(key) ?? await range(name,start,count,total,signal);
    if (!signal.aborted) archive.set(key,bytes);
    return bytes;
  }
  const client = openDetail(header,source,cfg.base,index,read);
  const showConfidence = {value:0};
  let topology, editBytes=0;
  if (cfg.topology) {
    $('edits').hidden=false;
    $('editPhase').oninput=()=>{ $('editPercent').textContent=$('editPhase').value+'%'; };
  }
  // Only open the optional package once the first L2 surface is visible.
  async function openTopology() {
    const {createEditView} = await import('./multiview-edit-view.mjs');
    const bytes = new Uint8Array(await (await get('edits.json')).arrayBuffer());
    const stream = await client.openEdits(bytes,cfg.topology,async (name,...args)=>{
      const data=await range('topology/'+name,...args);
      editBytes+=data.byteLength;
      return data;
    });
    editBytes+=bytes.byteLength;
    return {createEditView,stream};
  }
  const rig = createLighting(THREE,renderer,group,profile,{shadowSize:1536});
  for (const page of pages) {
    installLighting(page.material,rig,page,'base');
    installBaseWire(page.material,style);
    if (cfg.hierarchy) installParentMorph(page.material,baseAmount);
  }
  controls(rig,showConfidence);

  const radius = group.scale.length()*.5;
  const center = new THREE.Vector3().fromArray(header.min).addScaledVector(group.scale,.5);
  const camera = new THREE.PerspectiveCamera(46,1,radius*.001,radius*60);
  const active = new Map();
  let changed=true, plan, pending=0, last=performance.now();
  orbit(camera, renderer, radius, () => { changed=true; });

  // Keep a per-tile iterator so L2 reuses the decoded parent. Load only
  // requested rungs. A reversal changes the draw clock, not this iterator.
  function create(tile) {
    const abort = new AbortController(), signal = abort.signal;
    const archived = new Map();
    for (const row of tile.levels) {
      archived.set([index.bundles[row.bundle].url,row.offset,row.bytes].join('/'),null);
    }
    archives.set(signal,archived);
    let it;
    const page = pages[tile.page], clock = new MeshTransition(reduced ? 0 : 210);
    const parts = [], images = new PatchPhotos(tile.levels,bindMaps);
    const photos = images.slots;
    function bindMaps() {
      // Both rungs carry the same tile-local chart IDs and base barycentrics.
      // Use the atlas's own layout even when the slider or a delayed transfer
      // has left the visible geometry at a different level.
      const [coarse,fine] = photos;
      const base = {kind:'base',map:page.material.map};
      const lower = coarse ? {kind:'fallback',map:coarse.map} : base;
      const source = fine ? {kind:'detail',map:fine.map} : lower;
      const prior = fine && fine!==coarse ? lower : base;
      for (const p of parts) p.setMaps(source,prior);
    }
    function blendMaps(uniforms, phase) {
      // The shader mixes base → coarse → fine. Divide out the share already
      // taken by the final mix so simultaneous fades don't leak base color.
      // Only the base ↔ L1 transition needs to expose the base photograph.
      const [coarse,fine] = photos;
      const overlap = coarse && fine && fine!==coarse;
      const prior = overlap ? coarse.blend : 0;
      const source = (fine ?? coarse)?.blend ?? 0;
      const scale = phase/Math.max(1,source+prior);
      const weight = source*scale;
      uniforms.photoBlend.value = fine || coarse ? weight : 1;
      uniforms.mvdParentBlend.value = overlap && weight<1 ? Math.min(1,prior*scale/(1-weight)) : 1;
    }
    let shown=0, parents, geometryError='';
    const photoErrors = ['',''];
    const entry = {goal:0, photo:0, busy:false};
    let editIt, editRow, editError='', editAbort, editDone=false, editCount=0, updates=0;
    const edits=[];
    function clearEdits() {
      editAbort?.abort();
      void editIt?.return();
      editAbort=editIt=editRow=undefined;
      for (const {view} of edits) view.dispose();
      edits.length=editCount=updates=0;
      editDone=false;
    }
    async function nextEdit() {
      editAbort ??= new AbortController();
      const local=editAbort.signal;
      pending++;
      entry.busy=true;
      try {
        const {stream,createEditView}=await (topology ??= openTopology());
        if (local.aborted) return;
        editIt ??= stream.edits(tile.id,{signal:local,parentIndices:canonicalIndices(parts[1]),onRow(row) {
          editRow=row;
          editCount=row.batches.length;
        }});
        const {value,done}=await editIt.next();
        if (local.aborted) return;
        if (done) { editDone=true; return; }
        const {batch,index,step,fine}=value;
        if (fine) {
          const state=edits[index];
          state.view.installPrecision(batch,step);
          state.ready=true;
          renderer.initTexture(state.view.records);
        } else {
          const view=createEditView(THREE,parts[1],batch,{step,extent:header.extent,
            precision:!!editRow.batches[index].fine,showConfidence,
            maxTextureSize:renderer.capabilities.maxTextureSize});
          // The parent remains intact until the first replacement program
          // has linked. A camera reversal can dispose the tile while waiting.
          try {
            renderer.initTexture(view.records);
            await view.prepare(renderer,camera,scene);
            if (local.aborted) return;
            edits.push({view,ready:false});
          } finally {
            if (edits.at(-1)?.view!==view) view.dispose();
          }
        }
        updates++;
      } catch (error) {
        if (!local.aborted) editError=error.message || 'Edit unavailable';
      } finally { entry.busy=false; pending--; }
    }
    entry.editReady=()=>cfg.topology && !editError && !editDone && !entry.busy &&
      entry.goal===2 && clock.position===2 && Number($('position').value)===2 &&
      Number($('editPhase').value)>0 &&
      (!editCount || edits.length < Math.ceil(editCount*Number($('editPhase').value)/100) ||
       edits.length===editCount && $('editPhase').value==='100');
    entry.edit=nextEdit;
    function wantedPhoto() {
      const n = entry.photo;
      if (!n || !photoErrors[n-1]) return n;
      // A failed fine image may still have a useful, cheaper coarse version.
      // Never retry a failed range on every animation frame.
      const coarse = tile.levels[0].texture, fine = tile.levels[1]?.texture;
      return n===2 && coarse && !photoErrors[0] &&
        coarse.width*coarse.height<=fine.width*fine.height ? 1 : 0;
    }
    const needsGeometry = () => parts.length<entry.goal && !geometryError;
    entry.needsData = () => {
      if (entry.busy || !entry.goal) return false;
      const n = wantedPhoto();
      return needsGeometry() || Boolean(parts.length && n && !photos[n-1]);
    };
    entry.load = async () => {
      pending++;
      entry.busy = true;
      const n = needsGeometry() ? 0 : wantedPhoto();
      try {
        if (!n) {
          if (!it) {
            it = client.refinements(tile.id,{gpu:true,gpuCompact:!cfg.topology,signal});
            if (parts.length) await it.next(); // L1 is still on the GPU.
          }
          const {value:data,done} = await it.next();
          if (signal.aborted) return;
          if (done || data.level !== parts.length+1 || data.page !== tile.page ||
              data.parents.length !== tile.baseTriangles ||
              parents && parents.some((p,i)=>p!==data.parents[i])) throw Error('Invalid detail ownership');
          parents = data.parents;
          const part = createGpuPatch(THREE,data,{page, style, level:data.level,
            texture:tile.levels[1]?.texture, fallback:tile.levels[0].texture});
          installLighting(part.mesh.material,rig,page,'gpu');
          parts.push(part);
          group.add(part.mesh);
          bindMaps();
          if (parts.length === tile.levels.length) {
            await it.return();
            it = null;
          }
        } else {
          const picture = await client.photo(tile.id,n,signal);
          if (signal.aborted) return;
          if (!picture || picture.level !== n) throw Error('Missing detail chart');
          const map = await atlas(picture.bytes,picture);
          if (signal.aborted) { map.dispose(); return; }
          images.install(n,map);
        }
      } catch (error) {
        if (!signal.aborted) {
          const message = error.message || 'Unable to load detail';
          if (!n) geometryError = message;
          else if (images.shared) photoErrors.fill(message);
          else photoErrors[n-1] = message;
        }
      } finally { entry.busy = false; pending--; }
    };
    entry.frame = dt => {
      const ceiling=overview.position===1 ? Math.max(0,Number($('position').value)) : 0;
      const target=entry.goal===2 && clock.position===2 && ceiling===2 ?
        editCount*Number($('editPhase').value)/100 : 0;
      let held=false, transitioning=false, extra=0;
      const speed=reduced ? 1 : Math.min(.25,dt/210);
      const approach=(a,b)=>a+Math.max(-speed,Math.min(speed,b-a));
      const holdBackground=edits.some(e=>e.view.removal && e.view.amount>0);
      let prefixReady=true, background=false, pastCut=false;
      for (const [i,{view,ready}] of edits.entries()) {
        let goal=Math.min(1,Math.max(0,target-i));
        if (view.removal) {
          pastCut=true;
          if (!prefixReady || !background) goal=0;
        } else if (!pastCut) {
          background=true;
          if (holdBackground) goal=1;
        }
        prefixReady &&= view.amount===1;
        view.setAmount(approach(view.amount,goal));
        if (ready) view.setPrecision(approach(view.precisionAmount,goal));
        held ||= view.amount>0;
        transitioning ||= view.amount!==goal || (ready && view.precisionAmount!==goal);
        extra+=view.deltaTriangles;
      }
      const {level,amount,active:moving} = clock.advance(held?2:entry.goal,parts.length,dt,held?2:ceiling);
      if (shown !== level) {
        if (!shown || !level) page.cover(parents,tile.id,Boolean(level));
        if (shown) parts[shown-1].mesh.visible = false;
        if (level) parts[level-1].mesh.visible = true;
        shown = level;
      }
      images.advance(wantedPhoto(),dt,!reduced);
      const current = parts[level-1];
      if (current) {
        current.uniforms.splitAmount.value = amount;
        blendMaps(current.uniforms,level===1 ? amount : 1);
      }
      // The inspection slider only changes level. Camera movement can
      // also change the selected goal and release the fine GPU buffers.
      // A pending image belongs to the tile and can still bind to L1.
      if (entry.goal===1 && level<=1 && parts.length===2) { clearEdits(); parts.pop().dispose(); }
      const problem = (parts.length<entry.goal && geometryError) || photoErrors[entry.photo-1] || editError;
      const fading = photos.some(photo=>photo && photo.blend<1);
      return {level, moving:moving || fading || transitioning, count:(current?.triangles ?? 0)+extra,
        problem,updates};
    };
    entry.dispose = () => {
      abort.abort();
      clearEdits();
      void it?.return();
      archives.delete(signal);
      for (const p of parts) p.dispose();
      images.dispose();
    };
    return entry;
  }

  function frame(now) {
    const dt = Math.max(0,now-last);
    last = now;
    if (changed) {
      changed = false;
      plan = selectDetail(index,{eye:camera.position.clone().add(center).toArray(),
        focalPixels:renderer.domElement.height/(2*Math.tan(camera.fov*Math.PI/360)),
        pixelsPerEdge:2.5, maxTiles:32, maxTriangles:800000, maxPhotoBytes:32<<20, previous:plan});
      for (const t of active.values()) t.goal = t.photo = 0;
      for (const wanted of plan.patches) {
        if (!active.has(wanted.id)) active.set(wanted.id,create(index.tiles[wanted.id]));
        const t = active.get(wanted.id);
        t.goal = wanted.level;
        t.photo = wanted.photoLevel;
      }
    }
    const count = [0,0,0];
    let moving = 0, problem = '', updates=0;
    for (const [id,t] of active) {
      const v = t.frame(dt);
      updates+=v.updates;
      count[v.level] += v.count;
      moving += Number(v.moving);
      if (v.problem) problem ||= v.problem;
      if (!t.goal && !v.level) { t.dispose(); active.delete(id); }
    }
    for (const page of pages) count[0] += page.flush();
    if (cfg.hierarchy) {
      // Move the shared base only when every visible patch has rejoined it.
      // In the opposite direction, hold all patches at zero until the base
      // reaches its exact endpoint, including mid-transition reversals.
      const limit = count[1]+count[2] ? 1 : Math.min(1,1+Number($('position').value));
      const state = overview.advance(1,1,dt,limit);
      baseAmount.value = state.level ? state.amount : 0;
      moving += Number(state.active);
    }
    for (const p of plan.patches) {
      if (pending>=2) break;
      const t = active.get(p.id);
      if (t.needsData()) void t.load();
    }
    if (cfg.topology) {
      if (!pending) {
        const near=plan.patches.map(p=>active.get(p.id)).find(t=>t.editReady());
        if (near) void near.edit();
      }
      const info=fmt(updates)+' resident ranges · '+fmt(editBytes)+' bytes read';
      if ($('editStats').textContent!==info) $('editStats').textContent=info;
    }
    renderer.render(scene,camera);
    const stats = fmt(count[0]+count[1]+count[2])+' triangles\nBase '+fmt(count[0])+
      '  ·  L1 '+fmt(count[1])+'  ·  L2 '+fmt(count[2]);
    if ($('stats').textContent !== stats) $('stats').textContent = stats;
    const message = problem || (pending ? 'Streaming nearby detail…' : moving ? 'Refining…' : 'Ready');
    if (status.textContent !== message) status.textContent=message;
    if (problem) status.dataset.error = '';
    else if ('error' in status.dataset) delete status.dataset.error;
    if (rig) {
      const notice = rig.snapshot().shadowError ? 'Cast shadows unavailable' : '';
      if ($('notice').textContent !== notice) $('notice').textContent = notice;
    }
    requestAnimationFrame(frame);
  }
  requestAnimationFrame(frame);
}

start().catch(error => {
  status.textContent = error.message;
  status.dataset.error = '';
});
