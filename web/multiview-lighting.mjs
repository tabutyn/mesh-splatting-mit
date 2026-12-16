// The three representations (expanded base, expanded CPU detail and GPU
// triangle pulling) share a single light field in the original mesh frame.
export const LIGHT_MODES=['original','neutral','relit'];
export const LIGHT_DEFAULTS=Object.freeze({mode:'relit',azimuth:null,elevation:null,strength:1,power:1});
const clamp=(x,a,b)=>Math.max(a,Math.min(b,x));

export function lightingSettings(change={},previous=LIGHT_DEFAULTS){
  if(!change||typeof change!=='object'||Array.isArray(change))throw Error('Invalid lighting settings');
  const next={...previous,...change};
  if(!LIGHT_MODES.includes(next.mode))throw Error('Invalid lighting mode');
  for(const name of Object.keys(next))if(!Object.hasOwn(LIGHT_DEFAULTS,name))throw Error('Unknown lighting setting');
  for(const [name,min,max] of [['azimuth',0,360],['elevation',2,90],['strength',0,1],['power',0,2]]){
    const n=next[name];
    if(n===null&&(name==='azimuth'||name==='elevation'))continue;
    if(!Number.isFinite(n)||n<min||n>max)throw Error('Invalid lighting '+name);
  }
  return next;
}

export function sunDirection(azimuth,elevation){
  const az=azimuth*Math.PI/180,el=elevation*Math.PI/180;
  return [Math.sin(az)*Math.cos(el),Math.sin(el),-Math.cos(az)*Math.cos(el)];
}

// Near the measured sun, the baked colors are a second observation of
// irradiance. Preserve half the residual at that direction, fading it away
// as the light moves. Work on the sphere to avoid an azimuth seam or a
// discontinuity when the sun passes directly overhead.
export function captureWeight(a,b){
  const dot=a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
  const t=clamp((dot-Math.SQRT1_2)/(1-Math.SQRT1_2),0,1);
  return .5*t*t*(3-2*t);
}

export function lightProfile(profile={}){
  const p={ambient:.42,sky:.21,direct:.37,reference:.74,cast:.6,azimuth:195,elevation:38,...profile};
  if(![p.ambient,p.sky,p.direct,p.cast,p.reference].every(x=>Number.isFinite(x)&&x>=0&&x<=1)
      ||p.reference<.2||Math.abs(p.ambient+p.sky+p.direct-1)>.01||
      !Number.isFinite(p.azimuth)||!Number.isFinite(p.elevation))throw Error('Invalid lighting profile');
  lightingSettings({azimuth:p.azimuth,elevation:p.elevation});
  for(const key of ['gainChroma','skyChroma']){
    const values=p[key]===undefined?[0,0]:p[key];
    if(!Array.isArray(values)||values.length!==2||
       ![values[0],values[1]].every(v=>Number.isFinite(v)&&Math.abs(v)<=.25))
      throw Error('Invalid lighting profile chroma');
    p[key]=Object.freeze(values.slice());
  }
  return p;
}

const vertexDeclarations=`
uniform highp sampler2D mvlField;
uniform vec3 mvlExtent;
varying highp vec3 mvlPosition;
varying highp vec3 mvlNormal;
varying highp vec2 mvlExposure;
vec4 mvlRead(int i){
  int stride=textureSize(mvlField,0).x;
  return texelFetch(mvlField,ivec2(i % stride,i / stride),0);
}
vec3 mvlDecode(vec2 code){
  vec2 uv=code*2.-1.;
  vec3 n=vec3(uv.x,1.-abs(uv.x)-abs(uv.y),uv.y);
  n.xz+=mix(vec2(1.),vec2(-1.),greaterThanEqual(n.xz,vec2(0.)))*max(-n.y,0.);
  return normalize(n);
}
`;
const fragmentDeclarations=`
uniform highp sampler2D mvlShadowMap;
uniform mat4 mvlShadowTransform;
uniform vec3 mvlShadowPixel;
uniform vec3 mvlSun;
uniform vec3 mvlSunColor;
uniform vec4 mvlIrradiance;
uniform vec4 mvlSettings;
uniform float mvlCapture;
uniform float mvlChromaRecovery;
uniform vec4 mvlChroma;
varying highp vec3 mvlPosition;
varying highp vec3 mvlNormal;
varying highp vec2 mvlExposure;

float mvlShadow(vec3 pos,float cosine){
  // Receiver-plane correction shifts each tap according to the local
  // gradient. Only unresolved sub-texel bias is left to the slope term.
  vec3 q=(mvlShadowTransform*vec4(pos,1.)).xyz;
  vec3 plane=cross(dFdx(q),dFdy(q));
  if(mvlSettings.w<=0.||cosine<=0.)return 1.;
  vec2 slope=abs(plane.z)>1.e-15?-plane.xy/plane.z:vec2(0.);
  if(any(lessThan(q,vec3(0.)))||any(greaterThan(q,vec3(1.))))return 1.;
  vec2 p=q.xy/mvlShadowPixel.xy-.5;
  vec2 base=floor(p+.5);
  vec2 f=p-base;
  float bias=max(2.e-6,mvlShadowPixel.z*(.16+.32*(1.-cosine)));
  float sum=0.,weight=0.;
  for(int j=-1;j<=1;j++)for(int i=-1;i<=1;i++){
    vec2 delta=vec2(float(i),float(j))-f;
    vec2 tap=max(vec2(0.),1.5-abs(delta));
    float w=tap.x*tap.y;
    float z=texture2D(mvlShadowMap,q.xy+delta*mvlShadowPixel.xy).r;
    float offset=clamp(dot(delta*mvlShadowPixel.xy,slope),-3.*mvlShadowPixel.z,3.*mvlShadowPixel.z);
    sum+=w*smoothstep(-bias,bias,z-q.z-offset+bias);
    weight+=w;
  }
  return mix(1.,sum/weight,mvlSettings.w);
}

// Roll off only the extra light. Keep existing whites, chromaticity and
// exact original mode intact, including the zero-strength endpoint.
vec3 mvlShoulder(vec3 source,vec3 lit){
  float peak=max(lit.r,max(lit.g,lit.b));
  float start=max(.86,max(source.r,max(source.g,source.b)));
  if(peak<=start)return lit;
  float extra=peak-start,room=max(0.,1.-start);
  return lit*((start+extra*room/max(.000001,extra+room))/peak);
}

// The two ratios are learned from matched imagery. Limit the adjustment
// near black and white and renormalize to the original linear luminance.
vec3 mvlBalance(vec3 color,float stops,float amount){
  if(all(equal(mvlChroma,vec4(0.))))return color;
  const vec3 luma=vec3(.2126,.7152,.0722);
  float y=dot(color,luma);
  vec2 ratios=mvlChroma.xy*clamp(stops,-.8,.8)+mvlChroma.zw*(mvlExposure.y-.7);
  ratios=clamp(ratios,vec2(-.16),vec2(.16))*smoothstep(.001,.006,y)*(1.-smoothstep(.65,.90,y));
  vec3 corrected=color*exp2(vec3(ratios.x,0.,ratios.y));
  return mix(color,corrected*(y/max(dot(corrected,luma),1.e-8)),amount);
}

vec3 mvlShade(vec3 color){
  if(mvlSettings.x<.5||mvlSettings.y<=0.)return color;
  float stops=(mvlExposure.x*255.-96.)/80.;
  float gain=exp2(stops);
  float strength=mvlSettings.y;
  if(mvlSettings.x>1.5){
    vec3 geo=cross(dFdx(mvlPosition),dFdy(mvlPosition));
    float n2=dot(mvlNormal,mvlNormal);
    vec3 n=n2>1.e-8?mvlNormal*inversesqrt(n2):vec3(0.,1.,0.);
    geo*=inversesqrt(max(dot(geo,geo),1.e-20));
    if(dot(geo,n)<0.)geo=-geo;
    // Detail is evaluated in the actual interpolated shape, not in
    // separately quantized per-level normals. Reject inconsistent slivers.
    vec3 normal=normalize(mix(n,geo,.13*smoothstep(.24,.78,dot(n,geo))));
    float cosine=max(0.,dot(normal,mvlSun));
    float light=mvlIrradiance.x+mvlIrradiance.y*mvlExposure.y;
    vec3 beam=cosine*mvlShadow(mvlPosition,cosine)*mvlSunColor;
    vec3 illumination=(vec3(light)+beam*mvlSettings.z)/mvlIrradiance.w;
    // Calibrate at unit power, so lowering the sun intensity still darkens
    // every lit surface monotonically. Reuse the same filtered occlusion.
    vec3 estimated=(vec3(light)+beam*mvlIrradiance.z)/mvlIrradiance.w;
    vec3 correction=mix(vec3(gain),1./max(estimated,vec3(.125)),mvlCapture);
    vec3 factor=mix(vec3(1.),correction*illumination,strength);
    // At the original sun, retain the photographed warm/cool relationship.
    // As the sun rotates, progressively remove the original shadow tint.
    vec3 lit=mvlBalance(color,stops,strength*(1.-2.*mvlCapture))*factor;
    // Photographs averaged across views can lose chroma even where
    // luminance is well estimated. Preserve neutral colors and linear Y.
    float y=dot(lit,vec3(.2126,.7152,.0722));
    float lo=min(lit.r,min(lit.g,lit.b)),hi=max(lit.r,max(lit.g,lit.b));
    float gate=smoothstep(.005,.03,y)*(1.-smoothstep(.65,.84,hi))
              *smoothstep(.06,.30,lo/max(y,1.e-6));
    lit+=(lit-vec3(y))*(mvlChromaRecovery*strength*gate);
    return mvlShoulder(color,lit);
  }
  return mvlShoulder(color,mvlBalance(color,stops,strength)*mix(1.,gain,strength));
}
`;

// CPU child fallback retains the base chart's original UV for the full
// lifetime of the patch, even when a higher-resolution photo arrives.
const fallbackChart=`
vec2 mvlTexel=mvlChartUv*mvlLayout.xy;
vec2 ij=floor(mvlTexel/mvlLayout.z);
int mvdBaseFace=int(ij.x+ij.y*mvlLayout.w);
vec2 st=round((mvlTexel-ij*mvlLayout.z-vec2((mvlLayout.z-3.)*.5))*(4./3.))*.25;
vec3 mvdBaseBary=vec3(1.-st.x-st.y,st);
`;

const fieldRead=`
int mvlFirst=mvdBaseFace*3;
vec4 mvlA=mvlRead(mvlFirst),mvlB=mvlRead(mvlFirst+1),mvlC=mvlRead(mvlFirst+2);
mvlNormal=mat3(mvlDecode(mvlA.rg),mvlDecode(mvlB.rg),mvlDecode(mvlC.rg))*mvdBaseBary;
mvlExposure=mvlA.ba*mvdBaseBary.x+mvlB.ba*mvdBaseBary.y+mvlC.ba*mvdBaseBary.z;
`;
const baseRead=`
vec4 mvlValue=mvlRead(gl_VertexID);
mvlNormal=mvlDecode(mvlValue.rg);
mvlExposure=mvlValue.ba;
`;
function inject(source,mark,body){
  if(!source.includes(mark))throw Error('Missing mesh lighting hook '+mark);
  return source.replace(mark,body);
}

export function installLighting(material,rig,page,kind='base'){
  const tex=page.userData?.lightField;
  if(!rig||!tex)return;
  if(!['base','gpu','attribute'].includes(kind))throw Error('Unknown mesh representation');
  const prev=material.onBeforeCompile,key=material.customProgramCacheKey?.()??'';
  const extra={mvlField:{value:tex}};
  if(kind==='attribute'){
    const layout=page.userData.mvdLayout,pitch=layout.compactCharts?4:6;
    const scale=layout.compactCharts?65535/4:0;
    extra.mvlLayout={value:[scale||layout.width,scale||layout.height,pitch,Math.floor(layout.width/pitch)]};
  }
  material.onBeforeCompile=function(shader,renderer){
    prev?.call(this,shader,renderer);
    Object.assign(shader.uniforms,rig.uniforms,extra);
    const position=kind==='gpu'?'// MVD_VERTEX_AFTER_POSITION':'#include <project_vertex>';
    const fragment='// MVD_FRAGMENT_BEFORE_TINT';
    const read=kind==='base'?baseRead:(kind==='attribute'?fallbackChart:'')+fieldRead;
    const declarations=vertexDeclarations+(kind==='attribute'?'attribute vec2 mvlChartUv; uniform vec4 mvlLayout;\n':'');
    shader.vertexShader=declarations+inject(shader.vertexShader,position,
      read+'\n mvlPosition=(transformed-.5)*mvlExtent;\n'+position);
    shader.fragmentShader=fragmentDeclarations+inject(shader.fragmentShader,fragment,
      'diffuseColor.rgb=mvlShade(diffuseColor.rgb);\n'+fragment);
  };
  material.customProgramCacheKey=()=>key+'|mvl-1-'+kind;
  material.needsUpdate=true;
}

// Work in the joint metric frame, centered at the mesh bounds. This keeps
// the light consistent as the viewer changes the active camera's frame.
// Only changes to sun direction require a new shadow draw. Use the intact
// base surface for casters so streaming a patch never opens a hole in it.
export function createLighting(THREE,renderer,group,profile,options={}){
  const pages=[...group.children];
  if(!pages.length||!pages.every(page=>page.userData?.lightField))return null;
  const p=lightProfile(profile);
  const recovery=options.chromaRecovery??0;
  if(!Number.isFinite(recovery)||recovery<0||recovery>.05)throw Error('Invalid chroma recovery');
  const extent=group.scale.clone();
  const light=new THREE.DirectionalLight(0xffffff,p.direct);
  light.name='Multiview sun';
  const casters=new THREE.Scene();
  casters.name='Multiview sunlight';
  casters.add(light,light.target);
  const sun=new THREE.Vector3(),shadowMatrix=new THREE.Matrix4();
  const capture=sunDirection(p.azimuth,p.elevation);
  const uniforms={
    mvlExtent:{value:extent},mvlSun:{value:sun},mvlSunColor:{value:light.color},
    mvlCapture:{value:0},mvlChromaRecovery:{value:recovery},
    mvlChroma:{value:new THREE.Vector4(...p.gainChroma,...p.skyChroma)},
    mvlIrradiance:{value:new THREE.Vector4(p.ambient,p.sky,light.intensity,p.reference)},
    mvlSettings:{value:new THREE.Vector4(0,0,0,0)},mvlShadowMap:{value:null},
    mvlShadowTransform:{value:shadowMatrix},mvlShadowPixel:{value:new THREE.Vector3()},
  };
  const settings=uniforms.mvlSettings.value;
  const camera=new THREE.OrthographicCamera();
  const axes=[new THREE.Vector3(),new THREE.Vector3()];
  const shadowMaterial=new THREE.MeshBasicMaterial({side:THREE.DoubleSide,colorWrite:false,
    depthTest:true,depthWrite:true,toneMapped:false});
  const geometry=[];
  const maxSize=Math.min(renderer.capabilities.maxTextureSize,options.shadowSize??3072);
  const fadeMs=globalThis.matchMedia?.('(prefers-reduced-motion: reduce)')?.matches?0:
    (options.shadowFadeMs??140);
  let limit=maxSize, retries=0,fade=null;
  let target=null,requested='',drawn='',pending=null,disposed=false,visible=false;
  let values=LIGHT_DEFAULTS,angles={},draws=0,lastMs=0,shadowError=null;
  const shadowEnabled=()=>visible&&values.mode==='relit'&&values.strength>0&&
    maxSize>=256&&p.cast>0&&p.direct>0&&(values.power>0||uniforms.mvlCapture.value>0);
  function stopFade(){
    if(fade!==null)cancelAnimationFrame(fade);
    fade=null;
  }
  function reveal(){
    stopFade();
    if(draws===1||!(fadeMs>0)||!globalThis.requestAnimationFrame){settings.w=p.cast;return;}
    // A new map follows the current sun only. Ease it in after a drag, so
    // completing the offscreen pass does not add an abrupt dark frame.
    const begin=performance.now();
    const update=now=>{
      fade=null;
      if(disposed||!shadowEnabled()||drawn!==requested)return;
      const t=clamp((now-begin)/fadeMs,0,1);
      settings.w=p.cast*t*t*(3-2*t);
      if(t<1)fade=requestAnimationFrame(update);
    };
    fade=requestAnimationFrame(update);
  }
  function releaseTarget(){
    target?.dispose();target=null;
    uniforms.mvlShadowMap.value=null;
  }
  function depthMap(width,height){
    if(target&&target.width===width&&target.height===height)return;
    releaseTarget();
    const depth=new THREE.DepthTexture(width,height,THREE.UnsignedIntType);
    depth.minFilter=depth.magFilter=THREE.NearestFilter;
    depth.generateMipmaps=false;
    target=new THREE.WebGLRenderTarget(width,height,{format:THREE.RedFormat,
      minFilter:THREE.NearestFilter,magFilter:THREE.NearestFilter,depthBuffer:true,
      stencilBuffer:false,depthTexture:depth,generateMipmaps:false});
    target.texture.name='Multiview shadow mask';
    target.depthTexture.name='Multiview sun depth';
    uniforms.mvlShadowMap.value=target.depthTexture;
  }
  function cast(){
    pending=null;
    if(disposed||!shadowEnabled())return;
    const begin=performance.now();
    const previous=renderer.getRenderTarget(),cube=renderer.getActiveCubeFace?.(),mip=renderer.getActiveMipmapLevel?.();
    const auto=renderer.autoClear;
    try{
      if(!geometry.length){
        for(const page of pages){
          const g=new THREE.BufferGeometry();
          // Borrow the immutable base buffer. Do not borrow the changing
          // coverage index or its draw range.
          g.setAttribute('position',page.geometry.getAttribute('position'));
          const part=new THREE.Mesh(g,shadowMaterial);
          part.frustumCulled=false;part.scale.copy(extent);
          part.position.copy(extent).multiplyScalar(-.5);
          casters.add(part);geometry.push(g);
        }
      }
      const up=Math.abs(sun.y)>.999?new THREE.Vector3(0,0,-1):new THREE.Vector3(0,1,0);
      const right=axes[0].crossVectors(up,sun).normalize();
      const vertical=axes[1].crossVectors(sun,right).normalize();
      const span=axis=>Math.max(.01,Math.abs(axis.x)*extent.x+Math.abs(axis.y)*extent.y+Math.abs(axis.z)*extent.z)*1.012;
      const w=span(right),h=span(vertical),d=span(sun);
      const gl=renderer.getContext?.();
      let width,height;
      for(;;){
        const scale=limit/Math.max(w,h);
        const resolution=s=>Math.min(limit,Math.max(256,Math.ceil(s*scale/64)*64));
        width=resolution(w);height=resolution(h);
        try{
          depthMap(width,height);
          renderer.setRenderTarget(target);
          if(gl?.checkFramebufferStatus&&gl.checkFramebufferStatus(gl.FRAMEBUFFER)!==gl.FRAMEBUFFER_COMPLETE)
            throw Error('Incomplete shadow framebuffer');
          break;
        }catch(error){
          renderer.setRenderTarget(previous,cube,mip);
          releaseTarget();
          if(gl?.isContextLost?.()||limit<=256)throw error;
          limit=Math.max(256,Math.floor(limit/2));retries++;
        }
      }
      camera.position.copy(sun).multiplyScalar(.5*d+1);
      camera.up.copy(vertical);camera.lookAt(0,0,0);
      Object.assign(camera,{left:-w/2,right:w/2,top:h/2,bottom:-h/2,near:1,far:1+d});
      camera.updateProjectionMatrix();camera.updateMatrixWorld(true);
      shadowMatrix.set(.5,0,0,.5, 0,.5,0,.5, 0,0,.5,.5, 0,0,0,1)
        .multiply(camera.projectionMatrix).multiply(camera.matrixWorldInverse);
      uniforms.mvlShadowPixel.value.set(1/width,1/height,Math.max(w/width,h/height)/d);
      renderer.autoClear=false;
      renderer.clear(false,true,false);
      renderer.render(casters,camera);
      drawn=requested;draws++;lastMs=performance.now()-begin;shadowError=null;
      reveal();
    }catch(error){
      shadowError=String(error?.message??error);drawn='';settings.w=0;
    }finally{
      renderer.setRenderTarget(previous,cube,mip);renderer.autoClear=auto;
      if(shadowError)releaseTarget();
    }
  }
  function schedule(){
    if(pending!==null){clearTimeout(pending);pending=null;}
    stopFade();
    settings.w=0;
    if(!shadowEnabled())return;
    if(drawn===requested){settings.w=p.cast;return;}
    // During continuous interaction the sun follows the slider immediately;
    // the new shadow map follows the last position, never the previous one.
    pending=setTimeout(cast,draws?85:0);
  }
  function set(next){
    values=lightingSettings(next,values);
    angles={azimuth:values.azimuth??p.azimuth,elevation:values.elevation??p.elevation};
    requested=angles.azimuth+','+angles.elevation;
    light.position.fromArray(sunDirection(angles.azimuth,angles.elevation));
    sun.subVectors(light.position,light.target.position).normalize();
    uniforms.mvlCapture.value=captureWeight(capture,sun.toArray());
    light.intensity=p.direct*values.power;
    settings.set(LIGHT_MODES.indexOf(values.mode),values.strength,light.intensity,0);
    schedule();
  }
  function setVisible(value){
    if(visible===value)return;
    visible=value;
    schedule();
  }
  function dispose(){
    if(disposed)return;
    disposed=true;
    stopFade();
    if(pending!==null)clearTimeout(pending);
    for(const g of geometry){g.deleteAttribute('position');g.dispose();}
    geometry.length=0;shadowMaterial.dispose();releaseTarget();
    casters.clear();light.dispose?.();
    group.removeEventListener('removed',dispose);
  }
  function snapshot(){
    return {...values,...angles,field:true,sun:sun.toArray(),profile:{...p},captureWeight:uniforms.mvlCapture.value,
      shadowReady:!shadowEnabled()||drawn===requested&&fade===null,shadowError,shadowDraws:draws,
      shadowWeight:settings.w,shadowRetries:retries,
      shadowSize:target?[target.width,target.height]:null,shadowSubmitMs:lastMs,
      shadowBytes:target?target.width*target.height*5:0};
  }
  group.addEventListener('removed',dispose);
  set(options.settings??{});
  return {uniforms,light,set,setVisible,dispose,snapshot};
}
