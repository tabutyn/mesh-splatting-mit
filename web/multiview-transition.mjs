// A patch traverses one parent/child edge at a time. Its cursor never
// advances beyond authenticated geometry and can reverse on any frame.
export class MeshTransition {
  constructor(durationMs=210) {
    if(!Number.isFinite(durationMs)||durationMs<0)throw new RangeError('Invalid transition duration');
    this.durationMs=durationMs;
    this.position=0;
  }
  advance(requested,available,elapsedMs) {
    if(![0,1,2].includes(requested)||![0,1,2].includes(available)||
       !Number.isFinite(elapsedMs)||elapsedMs<0)throw new RangeError('Invalid mesh transition');
    const goal=Math.min(available,requested);
    // Avoid skipping an entire transition after a suspended tab or long decode.
    const step=this.durationMs===0?2:Math.min(elapsedMs/this.durationMs,.25);
    const current=Math.min(available,this.position);
    const next=current+Math.min(step,Math.max(-step,goal-current));
    this.position=Math.abs(next-goal)<1e-9?goal:next;
    // An entering child is drawn on its exact parent surface on frame zero.
    const level=this.position===0&&goal>0?1:Math.ceil(this.position);
    const t=level?this.position-level+1:0;
    return {level,amount:t*t*(3-2*t),active:this.position!==goal};
  }
}
