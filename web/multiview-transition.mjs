// A patch traverses one parent/child edge at a time. Its cursor never
// advances beyond authenticated geometry and can reverse on any frame.
export class MeshTransition {
  constructor(durationMs=210) {
    if(!Number.isFinite(durationMs)||durationMs<0)throw new RangeError('Invalid transition duration');
    this.durationMs=durationMs;
    this.position=0;
  }
  advance(requested,available,elapsedMs,ceiling=2) {
    if(![0,1,2].includes(requested)||![0,1,2].includes(available)||
       !Number.isFinite(ceiling)||ceiling<0||ceiling>2||
       !Number.isFinite(elapsedMs)||elapsedMs<0)throw new RangeError('Invalid mesh transition');
    // A diagnostic slider may stop between authenticated rungs, without
    // changing residency, requesting new data or moving beyond the plan.
    const goal=Math.min(available,requested,ceiling);
    // Avoid skipping an entire transition after a suspended tab or long decode.
    const step=this.durationMs===0?2:Math.min(elapsedMs/this.durationMs,.25);
    const current=Math.min(available,this.position);
    let next=current+Math.min(step,Math.max(-step,goal-current));
    // A variable frame interval must not skip over the shared surface.
    // Land on it in either direction before changing the active topology.
    if (this.durationMs && (current<1 && next>1 || current>1 && next<1)) next=1;
    if (Math.abs(next-1)<1e-9 && goal!==next && Math.abs(goal-1)>=1e-9) next=1;
    this.position=Math.abs(next-goal)<1e-9?goal:next;
    // An entering child is drawn on its exact parent surface on frame zero.
    const level=this.position===0&&goal>0?1:Math.ceil(this.position);
    const t=level?this.position-level+1:0;
    return {level,amount:t*t*(3-2*t),active:this.position!==goal};
  }
}

// One fade clock belongs to each resident photo, including a parent that is
// hidden by a finer draw. Use the same object when two levels share an atlas.
export function advancePhoto(photo, elapsedMs, animate=true, visible=true) {
  if (!Number.isFinite(elapsedMs) || elapsedMs < 0) throw new RangeError('Invalid photo interval');
  const age = photo.ageMs ?? 0;
  if (!Number.isFinite(age) || age < 0) throw new RangeError('Invalid photo age');
  const step = Math.min(50,elapsedMs);
  photo.ageMs = animate ? Math.min(165,Math.max(0,age+(visible?step:-step))) : (visible?165:0);
  const t = photo.ageMs / 165;
  photo.blend = t*t*(3-2*t);
}

// Two levels of a validated MVD1 tile can refer to the same range.
// Keep one fade and texture per range. A new photo budget can change
// while a patch stays visible or while an older request is in flight.
export class PatchPhotos {
  constructor(levels, rebind) {
    const [a,b] = levels.map(level=>level.texture);
    this.shared = Boolean(a && b && a.bundle===b.bundle && a.offset===b.offset);
    this.slots = [null,null];
    this.rebind = rebind;
  }
  install(level, map) {
    if ((level!==1 && level!==2) || !map || this.slots[level-1]) {
      throw new Error('Invalid or duplicate photo');
    }
    const photo = {map,blend:0};
    if (this.shared) this.slots.fill(photo);
    else this.slots[level-1] = photo;
    this.rebind();
  }
  advance(wanted, elapsedMs, animate=true) {
    const selected = this.slots[wanted-1];
    for (let i=0; i<(this.shared?1:2); i++) {
      const photo = this.slots[i];
      if (!photo) continue;
      // Keep the previous image as a fallback until its successor arrives.
      const keep = wanted!==0 && (!selected || selected===photo);
      if (keep && photo.blend===1) continue;
      advancePhoto(photo,elapsedMs,animate,keep);
      if (!keep && photo.blend===0) {
        if (this.shared) this.slots.fill(null);
        else this.slots[i] = null;
        this.rebind();
        photo.map.dispose();
      }
    }
  }
  dispose() {
    for (const photo of new Set(this.slots)) photo?.map.dispose();
    this.slots.fill(null);
  }
}

// Shader order: mix(mix(base, parent, parentBlend), detail, photoBlend).
// For an aliased or absent fine image, show exactly the parent's current
// exposure. Once a shared image settles, skip both extra texture lookups.
export function blendPhotos(uniforms, detail, parent) {
  const inherited = parent?.blend ?? 1;
  uniforms.mvdParentBlend.value = inherited;
  uniforms.photoBlend.value = !detail || detail === parent
    ? (inherited === 1 ? 1 : 0)
    : Math.min(uniforms.splitAmount.value, detail.blend);
}
