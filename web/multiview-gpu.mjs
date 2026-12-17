// Renderer adapter for the compact MVD1 worker result. Three.js is supplied
// by the host, so the ordinary stream reader has no rendering dependency.
import {gpuPatchInfo} from './multiview-gpu-data.mjs';
export {gpuPatchInfo,gpuTransfers,pullCorner} from './multiview-gpu-data.mjs';

export function supportsGpuPatches(THREE,renderer) {
  const caps=renderer?.capabilities;
  return Boolean(THREE?.DataTexture && THREE.RGBAIntegerFormat && THREE.UnsignedIntType &&
    renderer?.isWebGLRenderer && caps?.isWebGL2 && caps.maxVertexTextures>=1 &&
    caps.maxTextures>=3 && caps.maxTextureSize>=1024 && caps.precision==='highp');
}

function replace(source,chunk,body) {
  const mark='#include <'+chunk+'>';
  if (!source.includes(mark)) throw new Error('Expected Three.js shader chunk '+chunk);
  return source.replace(mark,body);
}

const wireVertex = `
varying highp vec3 mvdWireBary;
varying highp vec3 mvdParentWire;
flat out highp uint mvdMarked;
`;
const wireFragment = `
uniform float mvdWire;
uniform float mvdWireWidth;
uniform vec3 mvdWireColor;
uniform float mvdWirePhase;
uniform float mvdArea;
uniform float mvdDisplaced;
uniform float mvdDisplacedRadius;
uniform vec3 mvdDisplacedColor;
varying highp vec3 mvdWireBary;
varying highp vec3 mvdParentWire;
flat in highp uint mvdMarked;

vec4 mvdTrace(vec3 bary, uint marked) {
  // Multiplying by reciprocal clip W produces three linear functions
  // of screen position. Their zero sets are the three projected edges.
  vec3 b = bary * gl_FragCoord.w;
  vec3 dx = dFdx(b), dy = dFdy(b);
  vec4 ink = vec4(0.);
  if (mvdArea > 0.) {
    // With affine screen coordinates L and reciprocal corner depths r,
    // b[i] = L[i]*r[i]. Normalizing the derivative cross product by
    // dot(c,b) recovers 1/r[i]. This cancels perspective foreshortening
    // within a face, giving a single projected area for the triangle.
    vec3 c = cross(dx,dy);
    float det = abs(dot(c,b));
    vec3 a = max(abs(c),vec3(1.e-30));
    float pixels = .5 * (det/a.x) * (det/a.y) / a.z;
    ink.w = log2(clamp(pixels, .25, 1024.));
  }
  if (mvdWire > 0. && mvdWireWidth > 0.) {
    vec3 scale = inversesqrt(max(dx*dx + dy*dy, vec3(1e-30)));
    vec3 distancePx = b * scale;
    vec3 halfWidth = vec3(0.5 * mvdWireWidth);
    vec3 line = vec3(1.) - smoothstep(halfWidth-0.5, halfWidth+0.5, distancePx);
    // A triangle thinner than a line would otherwise be solid wire.
    float width = max(0.8, mvdWireWidth);
    line *= smoothstep(vec3(width), vec3(3.*width), gl_FragCoord.w * scale);
    ink.x = max(line.x, max(line.y, line.z));
  }
  if (mvdDisplaced > 0. && marked != 0u && mvdDisplacedRadius > 0.) {
    // Intersect edge pairs in screen space. This stays circular under
    // perspective projection and needs no extra draw or point buffer.
    vec3 u = cross(b,dy), v = cross(dx,b);
    vec3 area = cross(dx,dy);
    vec3 radius = sqrt(u*u+v*v) / max(abs(area),vec3(1e-30));
    radius = mix(vec3(1.e8),radius,notEqual(marked & uvec3(1u,2u,4u),uvec3(0u)));
    // Measure local projected size from the barycentric Jacobian. Otherwise
    // thousands of distant, individually subpixel splits form a solid sheet.
    float invW = gl_FragCoord.w;
    float span = sqrt(invW*invW*invW / max(abs(dot(area,b)),1.e-30));
    float visible = smoothstep(1.5,5.,span);
    float size = min(.19*span,mvdDisplacedRadius);
    float border = min(radius.x,min(radius.y,radius.z)) - size;
    ink.y = visible * (1. - smoothstep(-.5,.5,border));
    // A dark keyline keeps the gold markers visible on sunlit rock and
    // the amber fine-level overlay. No extra points or geometry are drawn.
    ink.z = visible * (1. - smoothstep(.25,1.25,border));
  }
  return ink;
}
`;
const wireBlend = `
if (mvdWire > 0. || mvdDisplaced > 0. || mvdArea > 0.) {
  vec4 ink = mvdTrace(mvdWireBary, mvdMarked & 7u);
  if (mvdWirePhase < 1.) {
    vec4 oldInk = mvdTrace(mvdParentWire, mvdMarked >> 3u);
    // Retained edges stay solid. A new edge grows from both endpoints
    // along the moving surface. Never draw a second translucent mesh.
    float corner = max(mvdWireBary.x,max(mvdWireBary.y,mvdWireBary.z));
    float reach = 2.*(1.-corner);
    float aa = max(fwidth(reach),1.e-6);
    float reveal = mvdWirePhase<=0. ? 0. :
      smoothstep(reach-aa,reach+aa,mvdWirePhase);
    ink.x = max(oldInk.x,ink.x*reveal);
    ink.yzw = mix(oldInk.yzw,ink.yzw,mvdWirePhase);
  }
  if (mvdArea > 0.) {
    vec3 scale = mix(vec3(.68,.13,.12),vec3(.72,.43,.09),smoothstep(0.,2.,ink.w));
    scale = mix(scale,vec3(.08,.51,.32),smoothstep(2.,4.,ink.w));
    scale = mix(scale,vec3(.11,.23,.66),smoothstep(4.,8.,ink.w));
    outgoingLight = mix(outgoingLight,scale,clamp(mvdArea,0.,1.));
  }
  outgoingLight = mix(outgoingLight, mvdWireColor, ink.x * clamp(mvdWire, 0., 1.));
  outgoingLight *= 1. - .86 * clamp(mvdDisplaced, 0., 1.) * max(0., ink.z-ink.y);
  outgoingLight = mix(outgoingLight, mvdDisplacedColor, ink.y * clamp(mvdDisplaced, 0., 1.));
}
#include <opaque_fragment>
`;

function wireUniforms(style) {
  return {
    mvdWire:style.wire??{value:0},
    mvdWireWidth:style.wireWidth??{value:1.2},
    mvdWireColor:style.wireColor??{value:[.88,.95,1]},
    mvdWirePhase:{value:1},
    mvdArea:style.area??{value:0},
    mvdDisplaced:style.displaced??{value:0},
    mvdDisplacedRadius:style.displacedRadius??{value:2.5},
    mvdDisplacedColor:style.displacedColor??{value:[1,.38,.015]},
  };
}

function wireShader(shader,child,wire) {
  shader.vertexShader=wireVertex+replace(shader.vertexShader,'project_vertex',`
    #include <project_vertex>
    mvdWireBary = vec3(0.);
    mvdWireBary[gl_VertexID % 3] = 1.;
    mvdParentWire = mvdWireBary;
    mvdMarked = 0u;
    ${wire??(child?`
      mvdMarked = ((mvdTri.y >> 29u) << 3u) | ((mvdTri.z >> 27u) & 7u);
      if ((mvdCorner & 0x3ffffu) >= uint(mvdParentVertices)) {
        // Two inherited sides meet at the fixed parent corner. On the
        // central and bridge triangles, midpoints follow AB, BC, CA order.
        uint edges = (mvdTri.z >> 24u) & 7u;
        vec3 anchor = edges < 2u ? mvdWireBary.zxy :
          mix(vec3(0.),vec3(1.),equal(uvec3(edges),uvec3(6u,5u,3u)));
        mvdParentWire = (mvdWireBary + anchor) * 0.5;
      }
    `:'')}
  `);
  shader.fragmentShader=wireFragment+replace(shader.fragmentShader,'opaque_fragment',wireBlend);
}

const installed=new WeakMap();
// Render targets select different Three.js colour-space programs. Remember
// which pass draws this scene, including when an earlier LOD is on screen.
const scenePasses=new WeakMap();

export function patchRenderTarget(renderer,scene) {
  const pass=scenePasses.get(scene);
  return pass?.renderer===renderer?pass.target:renderer.getRenderTarget();
}

function rememberPass(renderer,scene) {
  const target=renderer.getRenderTarget(),pass=scenePasses.get(scene);
  if(pass?.renderer!==renderer||pass.target!==target)scenePasses.set(scene,{renderer,target});
}

/** Install once on a chart-expanded base or preview material, after its
 * other style hooks. An index may reorder whole triples for page coverage. */
export function installBaseWire(material,style={}) {
  if (installed.has(material)) return installed.get(material);
  const uniforms=wireUniforms(style);
  const previous=material.onBeforeCompile, key=material.customProgramCacheKey?.()??'';
  material.onBeforeCompile=function(shader,renderer) {
    previous?.call(this,shader,renderer);
    Object.assign(shader.uniforms,uniforms);
    wireShader(shader,false);
  };
  material.customProgramCacheKey=()=>key+'|mvd-wire-4';
  material.needsUpdate=true;
  installed.set(material,uniforms);
  return uniforms;
}

const pullVertex = `
uniform highp usampler2D mvdRecords;
uniform highp int mvdRowBits;
uniform highp int mvdTriangles;
uniform highp int mvdParentVertices;
uniform vec4 mvdMapLayout;
uniform vec4 mvdPreviousLayout;
uniform vec4 mvdBaseLayout;
uniform float splitAmount;
varying vec2 mvdPreviousUv;
varying vec2 mvdBaseUv;

uvec4 mvdRead(int i) {
  int mask = (1 << mvdRowBits) - 1;
  return texelFetch(mvdRecords, ivec2(i & mask, i >> mvdRowBits), 0);
}

vec3 mvdPosition(int id) {
  uvec4 record = mvdRead(mvdTriangles + id);
  if (id < mvdParentVertices) return uintBitsToFloat(record.xyz);
  vec3 a = uintBitsToFloat(mvdRead(mvdTriangles + int(record.x)).xyz);
  vec3 b = uintBitsToFloat(mvdRead(mvdTriangles + int(record.y)).xyz);
  vec3 offset = record.z == 0u ? vec3(0.) : uintBitsToFloat(mvdRead(int(record.z)).xyz);
  return (a+b)*0.5 + offset*splitAmount;
}

// Layout = width, height, resolution, kind (0=ordinary base, 1=packed
// base, 2=local photograph). All positions are integer quarter texels.
vec2 mvdChart(vec4 spec, int baseFace, int chart, uvec2 quarter) {
  uvec2 size = uvec2(spec.xy);
  uint pitch = spec.w == 1. ? 4u : uint(spec.z)+2u;
  uint columns = size.x / pitch;
  uint face = uint(spec.w == 2. ? chart : baseFace);
  uvec2 p = uvec2(face % columns, face / columns)*(4u*pitch);
  p += uvec2(spec.w == 1. ? 2u : 6u);
  if (spec.w == 0.) {
    // Interpolate the rounded base corners, so omitting linear midpoints
    // cannot change the texture field on a non-power-of-two page.
    uvec2 low = (p*65535u + 2u*size) / (4u*size);
    uvec2 high = ((p+12u)*65535u + 2u*size) / (4u*size);
    return mix(vec2(low),vec2(high),vec2(quarter)*0.25)/65535.;
  }
  p += quarter*(uint(spec.z)-1u);
  return vec2(p) / (4.*vec2(size));
}
`;

const beginVertex = `
uvec4 mvdTri = mvdRead(gl_VertexID / 3);
uint mvdCorner = mvdTri[gl_VertexID % 3];
int mvdChartIndex = int((mvdTri.x >> 24u) | (((mvdTri.y >> 24u) & 31u) << 8u));
int mvdBaseFace = int(mvdTri.w);
uvec2 mvdQuarter = uvec2(mvdCorner >> 18u, mvdCorner >> 21u) & 7u;
vec2 mvdST = vec2(mvdQuarter)*0.25;
vec3 mvdBaseBary = vec3(1. - mvdST.x - mvdST.y, mvdST);
vec3 transformed = mvdPosition(int(mvdCorner & 0x3ffffu));
vMapUv = mvdChart(mvdMapLayout, mvdBaseFace, mvdChartIndex, mvdQuarter);
mvdPreviousUv = mvdChart(mvdPreviousLayout, mvdBaseFace, mvdChartIndex, mvdQuarter);
mvdBaseUv = mvdChart(mvdBaseLayout, mvdBaseFace, mvdChartIndex, mvdQuarter);
// MVD_VERTEX_AFTER_POSITION
`;

const pullFragment = `
uniform float splitAmount;
uniform float photoBlend;
uniform sampler2D previousMap;
uniform sampler2D mvdBaseMap;
uniform float mvdParentBlend;
uniform float showMeshLevels;
uniform vec3 levelColor;
uniform vec3 coarseColor;
varying vec2 mvdPreviousUv;
varying vec2 mvdBaseUv;
`;
const blendFragment = `
#include <map_fragment>
// Incomplete photo bands are transparent. The mesh itself stays opaque.
float mvdAvailable = photoBlend * diffuseColor.a;
if (mvdAvailable < 1.) {
  vec4 mvdPrevious = texture2D(previousMap,mvdPreviousUv);
  vec3 inherited = mvdPrevious.rgb;
  // L1 photos can finish downloading while the finer patch is visible.
  // Follow that same fade when travelling back through the L1 surface.
  if (mvdParentBlend * mvdPrevious.a < 1.) {
    inherited = mix(texture2D(mvdBaseMap,mvdBaseUv).rgb,inherited,mvdParentBlend * mvdPrevious.a);
  }
  diffuseColor.rgb = mix(inherited,diffuseColor.rgb,mvdAvailable);
}
diffuseColor.a = 1.;
// MVD_FRAGMENT_BEFORE_TINT
if (showMeshLevels > 0.5) {
  vec3 tint = mix(coarseColor,levelColor,splitAmount);
  float luma = dot(diffuseColor.rgb, vec3(0.2126,0.7152,0.0722));
  diffuseColor.rgb = tint * (0.42 + 0.58 * sqrt(max(0.,luma)));
}
`;

// An edit draw uses the same chart, photo-fade and diagnostic shaders as
// its parent. Only vertex addressing and the inherited wire field change.
export function compilePullShader(shader,uniforms,{
  vertex='',begin=beginVertex,fragment='',shade='',wire,
}={}) {
  Object.assign(shader.uniforms,uniforms);
  const source=replace(shader.vertexShader,'uv_vertex','');
  shader.vertexShader=pullVertex+vertex+replace(source,'begin_vertex',begin);
  const blend=shade?blendFragment.replace('// MVD_FRAGMENT_BEFORE_TINT',shade):blendFragment;
  shader.fragmentShader=pullFragment+fragment+replace(shader.fragmentShader,'map_fragment',blend);
  wireShader(shader,true,wire);
}

function layout(spec,base,count) {
  const {width:w,height:h,resolution:r}=spec;
  const packed=base && spec.compactCharts, pitch=packed ? 4 : r+2;
  if (![w,h,r].every(Number.isInteger) || w<1 || h<1 || w>16383 || h>16383 ||
      r<4 || r>32 || (base && r!==4) || w%pitch || h%pitch ||
      w*h<count*pitch*pitch) throw new Error('Invalid GPU chart layout');
  return [w,h,r,base ? (packed ? 1 : 0) : 2];
}

/** Build a single non-indexed WebGL2 draw. The caller owns all color
 * maps, shared visibility state, base coverage, and the transition clock. */
export function createGpuPatch(THREE,data,{page,level,texture,fallback,style={}}) {
  const info=gpuPatchInfo(data);
  const {triangles,vertices,width,height,bytes}=info;
  const base=page.userData?.mvdLayout, map=page.material?.map;
  if (level!==info.level || !base || !map || !Number.isInteger(base.triangles) ||
      data.parents.at(-1)>=base.triangles) throw new Error('GPU patch does not match page');
  const layouts={
    base:layout(base,true,base.triangles),
    detail:texture && layout(texture,false,data.parents.length),
    fallback:fallback && layout(fallback,false,data.parents.length),
  };
  const records=new THREE.DataTexture(data.pull,width,height,THREE.RGBAIntegerFormat,THREE.UnsignedIntType);
  records.internalFormat='RGBA32UI';
  records.minFilter=records.magFilter=THREE.NearestFilter;
  records.generateMipmaps=records.flipY=false;
  records.needsUpdate=true;
  const geometry=new THREE.BufferGeometry();
  geometry.setDrawRange(0,triangles*3);
  geometry.boundingSphere=page.geometry?.boundingSphere?.clone()??null;
  const material=new THREE.MeshBasicMaterial({map,side:THREE.DoubleSide,toneMapped:false});
  const mesh=new THREE.Mesh(geometry,material);
  mesh.onBeforeRender=rememberPass;
  mesh.frustumCulled=false;
  mesh.visible=false;
  const uniforms={
    mvdRecords:{value:records},mvdRowBits:{value:Math.log2(width)},
    mvdTriangles:{value:triangles},mvdParentVertices:{value:vertices},
    mvdMapLayout:{value:layouts.base},mvdPreviousLayout:{value:layouts.base},
    mvdBaseLayout:{value:layouts.base},mvdBaseMap:{value:map},mvdParentBlend:{value:1},
    splitAmount:{value:0},photoBlend:{value:1},previousMap:{value:map},
    showMeshLevels:style.enabled??{value:0},
    levelColor:{value:style.colors?.[level]??[1,1,1]},
    coarseColor:{value:style.colors?.[level-1]??[1,1,1]},
    ...wireUniforms(style),
  };
  uniforms.mvdWirePhase=uniforms.splitAmount;
  material.customProgramCacheKey=()=> 'mvd-pull-4';
  material.onBeforeCompile=shader=>compilePullShader(shader,uniforms);
  let disposed=false;
  function setMaps(source,previous) {
    if (disposed || !source?.map || !previous?.map ||
        !Array.isArray(layouts[source.kind]) || !Array.isArray(layouts[previous.kind])) {
      throw new Error('Invalid GPU patch map binding');
    }
    material.map=source.map;
    uniforms.previousMap.value=previous.map;
    uniforms.mvdMapLayout.value=layouts[source.kind];
    uniforms.mvdPreviousLayout.value=layouts[previous.kind];
  }
  function dispose() {
    if (disposed) return;
    disposed=true;
    mesh.removeFromParent();
    geometry.dispose();
    material.dispose();
    records.dispose();
  }
  return {mesh,uniforms,setMaps,dispose,bytes,triangles,
    sourceTriangles:info.sourceTriangles,omittedEdges:info.omittedEdges};
}

/** Copy just the canonical index buffer for a parent-derived correction.
 * Use a new buffer so a worker transfer never detaches the drawable. */
export function canonicalIndices(gpu) {
  const {triangles:n,sourceTriangles}=gpu, pull=gpu.uniforms.mvdRecords.value.image.data;
  if (n!==sourceTriangles || !(pull instanceof Uint32Array) || pull.length<4*n)
    throw new Error('A complete canonical parent is required');
  const out=new Uint32Array(3*n);
  for(let i=0;i<n;i++)for(let j=0;j<3;j++)out[3*i+j]=pull[4*i+j]&0x3ffff;
  return out;
}
