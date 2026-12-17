// Populate static vertex buffers while the *previous* level remains visible.
// COPY_WRITE_BUFFER leaves the current draw's VAO and ARRAY_BUFFER bindings
// untouched. An index buffer must first be identified as an element buffer.
function withIndex(gl,buffer,work){
  const bound=gl.getParameter(gl.ELEMENT_ARRAY_BUFFER_BINDING);
  try{gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,buffer);work();}
  finally{gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,bound);}
}

// Preserve the BufferAttribute range-update API used by patch coverage.
// The renderer can bind the completed element buffer without first copying
// every face again. The CPU copy is also available after a context reset.
function stagedIndex(THREE,gl,item){
  const {attribute,buffer,record}=item;
  const index=new THREE.GLBufferAttribute(buffer,gl.UNSIGNED_INT,1,4,attribute.count,false);
  index.array=attribute.array;
  index.updateRanges=[];
  index.addUpdateRange=(start,count)=>{
    if(!Number.isSafeInteger(start)||!Number.isSafeInteger(count)||
       start<0||count<=0||start+count>index.count)throw RangeError('Invalid mesh index update');
    index.updateRanges.push({start,count});
  };
  index.clearUpdateRanges=()=>{index.updateRanges.length=0;};
  Object.defineProperty(index,'needsUpdate',{set(value){
    if(!value)return;
    if(record.handles.has('index')){
      withIndex(gl,buffer,()=>{
        if(!index.updateRanges.length)gl.bufferSubData(gl.ELEMENT_ARRAY_BUFFER,0,index.array);
        else for(const {start,count} of index.updateRanges)
          gl.bufferSubData(gl.ELEMENT_ARRAY_BUFFER,start*4,index.array,start,count);
      });
      index.version++;
    }else attribute.needsUpdate=true;
    index.clearUpdateRanges();
  }});
  return index;
}

// Queue an unrendered page. Finish before its first draw. Retain the
// compressed asset for reload after a WebGL context loss.
export function stagedAttributes(THREE,renderer,load={},signal,
  {rowUploads=true,indices=false,bytesPerFrame=2304*1024,minVertices=65536}={}){
  if(!Number.isSafeInteger(bytesPerFrame)||bytesPerFrame<4||
     !Number.isSafeInteger(minVertices)||minVertices<0)throw RangeError('Invalid mesh upload budget');
  signal?.throwIfAborted();
  const gl=renderer?.getContext?.();
  if(!THREE.GLBufferAttribute||!gl?.COPY_WRITE_BUFFER||!gl.bufferSubData)return;
  const rows=Boolean(rowUploads&&THREE.DataTexture&&renderer.initTexture&&renderer.copyTextureToTexture);
  const queue=[],owned=new Set(),seen=new WeakSet();
  const atlases=new Set();
  let frame,resolve,stopped=false,sealed=false;
  const done=new Promise(accept=>resolve=accept);
  load.uploadSteps=load.uploadBytes=load.uploadMaxMs=0;
  load.atlasUploadBytes=load.atlasUploadSteps=load.maxWaitingAtlases=0;
  function resident(item,fallback=false){
    const {texture,source}=item;
    if(fallback){
      texture.image.data=source.image.data;
      texture.source.dataReady=true;
      texture.needsUpdate=true;
      texture.onUpdate=()=>{texture.image.data=null;texture.onUpdate=null;};
    }
    source.image.data=null;
    source.dispose();
    atlases.delete(item);
    item.resolve();
  }
  function stop(reason){
    if(stopped)return;
    stopped=true;
    if(reason)load.uploadFallback=String(reason);
    cancelAnimationFrame(frame);
    for(const item of atlases)resident(item,true);
    queue.length=0;
    signal?.removeEventListener('abort',abort);
    for(const record of owned)record.restore();
    resolve();
  }
  function tick(){
    frame=0;
    if(stopped)return;
    if(signal?.aborted||gl.isContextLost()){stop('interrupted');return;}
    const start=performance.now(),previous=gl.getParameter(gl.COPY_WRITE_BUFFER_BINDING);
    let left=bytesPerFrame;
    try{
      while(queue.length&&left>0){
        const item=queue[0];
        if(item.texture){
          const {texture,source}=item;
          const {width,height}=source.image;
          const n=Math.min(height-item.y,Math.floor(left/(width*4)));
          if(!n)break;
          if(!item.y){
            texture.source.dataReady=false;
            renderer.initTexture(texture);
          }
          const region={min:{x:0,y:item.y},max:{x:width,y:item.y+n}};
          renderer.copyTextureToTexture(source,texture,region,{x:0,y:item.y},0,0);
          item.y+=n;left-=width*n*4;
          load.atlasUploadBytes+=width*n*4;
          load.atlasUploadSteps++;
          if(item.y===height){queue.shift();resident(item);}
          if(performance.now()-start>2.5)break;
          continue;
        }
        const {array,geometry,name,attribute,record}=item;
        if(!item.buffer){
          item.buffer=gl.createBuffer();
          if(!item.buffer)throw Error('No vertex buffer');
          record.handles.set(name,item);
          if(name==='index')withIndex(gl,item.buffer,()=>{});
          gl.bindBuffer(gl.COPY_WRITE_BUFFER,item.buffer);
          gl.bufferData(gl.COPY_WRITE_BUFFER,array.byteLength,name==='index'?gl.DYNAMIC_DRAW:gl.STATIC_DRAW);
        }else gl.bindBuffer(gl.COPY_WRITE_BUFFER,item.buffer);
        const n=Math.min(left,array.byteLength-item.offset);
        gl.bufferSubData(gl.COPY_WRITE_BUFFER,item.offset,array,item.offset,n);
        item.offset+=n;left-=n;load.uploadBytes+=n;
        if(item.offset===array.byteLength){
          if(name==='index')geometry.setIndex(stagedIndex(THREE,gl,item));
          else{
            const attr=new THREE.GLBufferAttribute(item.buffer,gl.UNSIGNED_SHORT,attribute.itemSize,
              2,attribute.count,attribute.normalized);
            attr.array=attribute.array;
            geometry.setAttribute(name,attr);
          }
          queue.shift();
        }
        if(performance.now()-start>2.5)break;
      }
    }catch(error){stop(error.message);}
    finally{gl.bindBuffer(gl.COPY_WRITE_BUFFER,previous);}
    load.uploadSteps++;
    load.uploadMaxMs=Math.max(load.uploadMaxMs,performance.now()-start);
    if(queue.length)frame=requestAnimationFrame(tick);
    else if(sealed)resolve();
  }
  function add(geometry){
    if(sealed)throw Error('Mesh uploads already sealed');
    if(stopped||!geometry||seen.has(geometry)||!geometry.attributes.position||
       geometry.attributes.position.count<minVertices)return;
    seen.add(geometry);
    const handles=new Map();
    const contextLost=()=>stop('context lost');
    const record={handles,restore(){
      for(const [name,item] of handles){
        if(name==='index')geometry.setIndex(item.attribute);
        else geometry.setAttribute(name,item.attribute);
        gl.deleteBuffer(item.buffer);
      }
      handles.clear();
      if(record.released)geometry.setAttribute('mvhParent',geometry.attributes.position);
      geometry.removeEventListener('dispose',dispose);
      gl.canvas.removeEventListener('webglcontextlost',contextLost);
      owned.delete(record);
      delete geometry.userData.releaseParent;
    }};
    const dispose=()=>{
      if(queue.some(item=>item.record===record))stop('disposed while uploading');
      else record.restore();
    };
    geometry.addEventListener('dispose',dispose);
    gl.canvas.addEventListener('webglcontextlost',contextLost);
    owned.add(record);
    geometry.userData.releaseParent=()=>{
      if(!sealed||queue.length)return 0;
      const parent=handles.get('mvhParent');
      if(!parent)return 0;
      geometry.setAttribute('mvhParent',geometry.attributes.position);
      gl.deleteBuffer(parent.buffer);
      handles.delete('mvhParent');record.released=true;
      return parent.array.byteLength;
    };
    for(const name of ['position','uv','mvhParent']){
      const attribute=geometry.attributes[name];
      if(!(attribute?.array instanceof Uint16Array)||!attribute.normalized)continue;
      const data=attribute.array;
      const array=new Uint8Array(data.buffer,data.byteOffset,data.byteLength);
      queue.push({name,attribute,geometry,record,array,offset:0,buffer:null});
    }
    const attribute=geometry.index,data=attribute?.array;
    if(indices&&data instanceof Uint32Array&&data.length&&attribute.itemSize===1&&!attribute.normalized){
      const array=new Uint8Array(data.buffer,data.byteOffset,data.byteLength);
      queue.push({name:'index',attribute,geometry,record,array,offset:0,buffer:null});
    }
    if(queue.length&&!frame)frame=requestAnimationFrame(tick);
  }

  const abort=()=>stop('aborted');
  signal?.addEventListener('abort',abort,{once:true});
  return {add,rows,async atlas(texture,data){
    if(sealed)throw Error('Mesh uploads already sealed');
    const {width,height}=texture.image;
    if(!rows||!texture.isDataTexture||texture.image.data!=null||texture.format!==THREE.RGBAFormat||
      texture.type!==THREE.UnsignedByteType||texture.generateMipmaps||texture.flipY||
      !Number.isSafeInteger(width)||!Number.isSafeInteger(height)||width<1||height<1||
      !(data instanceof Uint8Array)||data.byteLength!==width*height*4||width*4>bytesPerFrame)
      throw Error('Expected a fresh tightly packed RGBA8 atlas fitting at least one row per frame');
    texture.needsUpdate=true;
    const source=new THREE.DataTexture(data,width,height);
    let resolve;
    const done=new Promise(accept=>resolve=accept);
    const entry={texture,source,y:0,resolve,done};
    if(stopped){resident(entry,true);signal?.throwIfAborted();return;}
    queue.push(entry);
    atlases.add(entry);
    load.maxWaitingAtlases=Math.max(load.maxWaitingAtlases,atlases.size);
    if(!frame)frame=requestAnimationFrame(tick);
    // Limit decoded photos to two pending atlases, even on slow GPUs.
    if(atlases.size>=2)await atlases.values().next().value.done;
    signal?.throwIfAborted();
  },async finish(){
    sealed=true;
    if(queue.length)await done;
    signal?.removeEventListener('abort',abort);
    signal?.throwIfAborted();
  },cancel(){
    signal?.removeEventListener('abort',abort);
    stop('cancelled');
  }};
}
