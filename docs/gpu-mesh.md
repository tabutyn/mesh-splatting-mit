# Drawing progressive meshes with WebGL2

The optional [Three.js adapter](../web/multiview-gpu.mjs) draws a patch
with one triangle draw and one integer texture. The vertex shader builds
each new point from its two parent positions and a signed offset. It also
computes the base and photo coordinates for each corner. No expanded
child position, UV, normal or morph attribute is uploaded.

The [base and refinement files](streaming.md) are unchanged. The worker
still authenticates the requested ranges, reconstructs the indexed
topology, checks bounds and validates moved triangles in metric space.
GPU rendering saves transfer and draw resources. It does not move
validation or the original photo matching into the vertex shader.

## Choose a path before decoding

Serve `stream.mjs`, `detail-stream.mjs`, `multiview-refinement-codec.mjs` and
`multiview-gpu-data.mjs` together in the worker. The render thread needs
`multiview-gpu.mjs`, `multiview-gpu-data.mjs` and, for animation,
`multiview-transition.mjs`. Supply your own Three.js instance. The
WebGL2 test uses Three.js r180 and its `MeshBasicMaterial` shader chunks.

```js
import {supportsGpuPatches} from "./web/multiview-gpu.mjs";

const gpu = supportsGpuPatches(THREE, renderer);
const options = gpu ? {gpu: true, gpuCompact: true} : {morph: true};
```

The capability check covers high-precision WebGL2 shaders, the record
texture and the adapter's sampler slots. Check image dimensions against
`renderer.capabilities.maxTextureSize` separately. Account for extra
samplers used by lighting or other material extensions. On a constrained
device, use the [expanded worker result](streaming.md#smooth-level-changes)
or stay on the preview. Keep a working representation visible until its
replacement has been decoded and uploaded successfully.

## Transfer a patch

Use the worker's [verified reader](streaming.md#browser-worker). With
`gpu: true`, the iterator yields `level`, `page`, `parents`, `pull` and
`info`. Passing `morph` as well has no effect. Keep the base buffer in
the worker. Transfer only the arrays returned for the current patch.

```js
import {gpuTransfers} from "./web/multiview-gpu-data.mjs";

async function sendPatch(client, id, level, signal) {
  const options = {level, signal, gpu: true, gpuCompact: true};
  for await (const data of client.refinements(id, options)) {
    self.postMessage({id, data}, gpuTransfers(data));
  }
}
```

Tag requests with a scene or generation ID when switching models. Drop
late arrivals. The transfer detaches its three buffers in the worker.
The iterator keeps an independent intermediate mesh for the next level.
These in-process arrays are not a network format. `gpuPatchInfo` checks
the transfer envelope and expects output from the trusted decoder.

## Display one representation at a time

Use one base mesh per page. Its positions are normalized by the base
bounds. Put all children in the same transformed group with
`world = min + local * extent` per component. Give the base mesh a
color map and store its page layout in `page.userData.mvdLayout`.
Use a chart-expanded base with three consecutive vertices per face.
An index may select or reorder complete triples for coverage.

```js
import {createGpuPatch, gpuPatchInfo, installBaseWire} from "./web/multiview-gpu.mjs";
import {MeshTransition} from "./web/multiview-transition.mjs";

const style = {
  wire: {value: 0}, displaced: {value: 0}, enabled: {value: 0}, area: {value: 0},
  colors: [0x396789, 0x48834a, 0xc27a31].map(c => new THREE.Color(c)),
};
page.userData.mvdLayout = header.pages[tile.page];
installBaseWire(page.material, style);
const parts = [];
const clock = new MeshTransition(reducedMotion ? 0 : 210);

function accept(data) {
  const info = gpuPatchInfo(data);
  const spec = tile.levels[data.level - 1];
  if (data.page !== tile.page || data.level !== parts.length + 1 ||
      info.sourceTriangles !== spec.triangles || info.sourceEdges !== spec.edges ||
      info.moved !== spec.movedEdges || data.parents.length !== tile.baseTriangles ||
      (parts.length && data.parents.some((id, i) => id !== parts[0].ids[i]))) {
    throw new Error("Unexpected patch");
  }
  const part = createGpuPatch(THREE, data, {
    page, level: data.level, style, texture: spec.texture,
    fallback: data.level === 2 ? tile.levels[0].texture : undefined,
  });
  group.add(part.mesh);
  parts.push({...part, ids: data.parents});
}

let shown = 0;
function frame(requested, elapsedMs, levelCeiling = 2) {
  const state = clock.advance(requested, parts.length, elapsedMs, levelCeiling);
  const {level, amount} = state;
  if (shown !== level) {
    if (!shown) coverage.cover(parts[0].ids);
    if (!level) coverage.uncover(parts[0].ids);
    if (shown) parts[shown - 1].mesh.visible = false;
    if (level) parts[level - 1].mesh.visible = true;
    shown = level;
  }
  if (level) parts[level - 1].uniforms.splitAmount.value = amount;
  while (parts.length > Math.max(requested, level)) parts.pop().dispose();
  return state.active;
}
```

Here `coverage` is the host's page-index manager. `cover(ids)` excludes
exactly those page-local base faces. `uncover(ids)` restores them without
disturbing other tiles. Update visibility and coverage in the same frame.
Keep the intermediate level available during a reversal. The shader
starts every new vertex at the midpoint of its parent edge, while all
existing vertices stay fixed. Edges incident to fewer or more than two
faces within a patch stay unsplit. Neighboring patches can therefore use
different clocks. The host handles culling from the tile bounds.

For an inspection slider, leave the normal request plan and residency
budget in effect. Pass values between 0 and 2 as the fourth argument.
With both levels requested and available, `1.5` holds the fine patch at
half displacement. The ceiling limits the target, so a distant patch may
remain at its base. Restore 2 to resume automatic transitions. Avoid
evicting a level merely because the slider has hidden it. Use a duration
of zero for reduced motion. Photo fades run on the clocks of their
resident atlases and can finish even while the geometry is held.

For a filtered base, exclude the same parent IDs on every level as
described in the [visibility guide](occlusion.md). For a directional
light, [attach the shared field](browser-lighting.md) before the first
draw. Both features retain the original chart IDs.

The encoder and both animated decoders check the entire transition.
They project each moving child onto its immediate parent's plane in
metric space. Its signed area is quadratic in the split amount. Checking
the endpoints and any interior minimum catches temporary folds, even
when the final triangle faces the right way. The minimum allowed area
is `1e-5` times the parent's area. The test works in either direction
and is independent of the camera and easing curve. It does not detect
intersections with other faces or prevent a triangle from turning
edge-on in the camera view. GPU rounding can affect very small faces.

Static decoding still accepts older ranges with valid endpoints. To
check their motion in Python, call `split.check_codes(codes, step, swept=True)`.
If an animated decode fails, retain the last usable parent and its maps.

The GPU mesh has no `position` attribute. Use the base surface or
`pullCorner(data, cornerIndex, amount)` to implement picking or CPU
inspection. The latter returns a normalized position, a local vertex ID,
the local photo chart, page-local parent face, base barycentrics and the
wire and displacement flags. A GPU vertex ID is local to one draw.

## Bind photographs and lighting

The base atlas remains usable while a photo is in flight. When a texture
becomes ready, give the patch the image and the appropriate chart layout.
The previous image can use a different layout.

```js
import {advancePhoto, blendPhotos} from "./web/multiview-transition.mjs";

// Each resident photo is an object with a map. Share it for aliased ranges.
function updatePhotos(level, coarse, fine, elapsedMs, animate) {
  for (const photo of new Set([coarse, fine])) {
    if (photo) advancePhoto(photo, elapsedMs, animate);
  }
  if (!level) return;
  const part = parts[level - 1];
  const parent = level === 2 ? coarse : undefined;
  const detail = level === 2 ? fine : coarse;
  const base = {map: page.material.map, kind: "base"};
  const previous = parent ? {map: parent.map, kind: "fallback"} : base;
  const current = detail ? {map: detail.map, kind: "detail"} : previous;
  part.setMaps(current, previous);
  blendPhotos(part.uniforms, detail, parent);
}
```

Call this after setting `splitAmount` each frame. Advance each photo
exactly once per frame, including a parent hidden by a finer level.
When photos are shared across tiles, advance them centrally instead.
Keep drawing until the visible fades finish, even when the geometry is
stationary. A late parent image fades in over the base before the shader
blends the fine image. A missing or aliased fine image follows the parent
fade. Keep the previous map resident as long as it can be sampled during
a reversal. Bind the fallback or base before evicting an image. Match
decoded dimensions to the verified texture specification. Color maps
use a top-left origin, `flipY = false`, sRGB color space and linear
filtering without mipmaps. The shader computes UVs from the declared
layout and ignores map transforms. It supports ordinary base charts and
base pages repacked by the host into four-texel charts with
`compactCharts: true`. In the latter case supply the repacked dimensions.

`dispose()` detaches the mesh and releases its geometry, material and
integer texture. The host owns all color maps, the base mesh and any
lighting resources. A texture shared by two levels must remain available
until both have released it.

Use `PatchPhotos` from `multiview-transition.mjs` to manage a single tile
with a one-photo budget.
Pass the validated tile's levels and a callback that rebinds every
resident draw using `slots[0]` and `slots[1]`. Install decoded color maps
with `install(level, map)`. Call `advance(photoLevel, elapsedMs, animate)`
once per frame, even when the new selection is zero. If the two levels
share a range, loading either fills both slots. On a budget reduction
the old image fades out, the callback rebinds the remaining images and
then the old texture is disposed. Call `dispose()` after removing the
draws. This helper takes ownership of installed maps and assumes a map
is never shared between different tiles.

For [lighting](illumination.md), chain the material's existing
`onBeforeCompile` and program cache key. The vertex hook
`// MVD_VERTEX_AFTER_POSITION` follows the computation of `transformed`
(normalized local position), `mvdBaseFace` (page-local integer) and
`mvdBaseBary` (three weights summing to one). The fragment hook
`// MVD_FRAGMENT_BEFORE_TINT` exposes linear `diffuseColor` after the
photo blend. Wire and marker overlays are applied after shading and tint.

## Wireframe and displaced vertices

The style fields below are shared uniform objects. Change their `.value`
without recompiling materials.

| Field | Meaning | Default |
| --- | --- | --- |
| `wire` | Opacity of analytical triangle edges | 0 |
| `wireWidth` | Line width in drawing-buffer pixels | 1.2 |
| `wireColor` | Linear RGB or a Three.js color | Pale blue |
| `area` | Opacity of the projected triangle area view | 0 |
| `displaced` | Opacity of markers at nonzero encoded splits | 0 |
| `displacedRadius` | Marker radius in drawing-buffer pixels | 2.5 |
| `displacedColor` | Linear RGB or a Three.js color | Amber |
| `enabled` | Tint the visible GPU level when above 0.5 | 0 |

`colors` is an array of three linear colors for the base and two
refinements. The base material owns its own level tint.
`installBaseWire` preserves existing material hooks. Set the transition
duration to zero when the application disables animation.

Each child stores which sides are inherited. The fragment shader traces
the immediate parent's projected edges and the new triangle's edges,
then blends them with the geometry phase. It fades lines on very thin
triangles to preserve the photograph. Reversing the clock also reverses
the wire reveal. The marker overlay can be used without the wireframe.

**A marker means that the signed residual code is nonzero.** It can be
smaller than a pixel or floating-point rounding at the display scale.
MVD1 records a count of observed edges, including measured zeros, but
does not identify individual zero-valued measurements. An unmarked edge
can be unobserved, measured near zero, or suppressed by a fold guard.
Markers cannot distinguish these cases or certify capture quality.

**Triangle area** measures how much screen space each submitted face
covers in drawing-buffer pixels. Red means at most one square pixel,
amber means four, green means sixteen and blue means 256 or more. The
colors interpolate on a logarithmic scale. This can reveal excessive
subdivision where a wire overlay would collapse to a solid color. The
size overlay is applied after LOD tint and before edge and vertex marks.

For an unclipped triangle let `b` be the interpolated barycentrics
multiplied by `gl_FragCoord.w`, and `c = cross(dFdx(b), dFdy(b))`.
Each component of `b` varies linearly on the screen. The projected area
is `0.5 * dot(b,c)^2 / abs(c.x*c.y*c.z)`, evaluated as ratios to
avoid small products. This removes perspective variation across a face.
During a transition the shader blends parent and child sizes. A partially
occluded face retains its original size. The overlay does not measure
how many fragments survived the depth test. Use care with triangles
crossing the camera plane or clipped by the near plane.

## Compact final draws and memory

The default GPU path draws the complete decoded topology. Optional
`gpuCompact: true` changes only the second-level draw. It retains every
split of a parent triangle touched by a nonzero code. A single shared
edge table keeps matching midpoints on its planar neighbors. It
retriangulates only untouched planar regions, preserving the base chart
and the immediate parent plane throughout the transition. The first
level and the validated source counts stay canonical. Compact draws can
show fewer linear wire edges and can differ by floating-point or
rasterization rounding. Disable compaction for topology inspection.

Use `gpuPatchInfo(data).sourceTriangles` and `sourceEdges` to validate
against the manifest. Use `triangles` and `edges` for the actual draw.
`omittedEdges` counts redundant linear midpoints. Each removes two
triangles. `compact` is true when the patch actually omitted edges.
`moved` counts the current level's nonzero codes.

The RGBA32UI record texture costs 16 bytes per texel, with one texel
per drawn triangle, parent vertex, retained split and nonzero residual,
plus final row padding. `bytes` reports the actual texture size. The
worker transfer also contains 4 bytes per replaced base face and a
40-byte envelope. Allow for the retained host texture data, colors,
intermediate topology and renderer overhead separately. The material
uses one vertex sampler and up to three fragment samplers before lighting.
At most 131,072 triangles are issued per draw. The record texture is
bounded by 512 × 1024 texels.

## Reversible MVD2 edits

Load the [edit view](../web/multiview-edit-view.mjs) only when the host
advertises [MVD2 batches](edit-codec.md) for a nearby tile. The renderer
requires WebGL2 and two vertex texture samplers. Decode the parent with
`gpu: true, gpuCompact: false`. Edit IDs refer to the original L2 face
ordinals. A compact draw can omit some of those faces.

Use the authenticated MVD1 client to open the optional index. The host
supplies its exact bytes, its trusted descriptor and a separate range
reader for the edit directory. The reader accepts a file name, offset,
byte count, total file length and abort signal, and returns a
`Uint8Array`. The example assumes `parts[1]` is the live L2 patch above.

```js
const {createEditView} = await import("./web/multiview-edit-view.mjs");
const source = await client.openEdits(indexBytes, descriptor, readEditRange);
const row = source.index.tiles.find(item => item.id === tile.id);
const views = new Map();
const showConfidence = {value: 0};

for await (const item of source.edits(tile.id, {signal})) {
  signal.throwIfAborted();
  if (item.fine) {
    const view = views.get(item.index);
    view.installPrecision(item.batch, item.step);
    renderer.initTexture(view.records);
    // The frame loop can now advance view.setPrecision(t) from 0 to 1.
    continue;
  }
  const view = createEditView(THREE, parts[1], item.batch, {
    step: item.step, extent: header.extent, showConfidence,
    precision: Boolean(row.batches[item.index].fine),
    maxTextureSize: renderer.capabilities.maxTextureSize,
  });
  try {
    await view.prepare(renderer, camera, scene);
    signal.throwIfAborted();
    renderer.initTexture(view.records);
    views.set(item.index, view);
  } catch (error) {
    view.dispose();
    throw error;
  }
}
```

Calling `prepare` compiles each shader while the parent stays visible.
Pass the scene used for the parent draw so the renderer can select its
color space even if the application composites through a render target.
The host can continue rendering while the shader compiles. A later
opening uses a separate shader and also needs preparation.

Advance each view with `view.setAmount(t)` in the frame loop as it
becomes available. Hold the original patch at its completed L2 position
while any edit amount is positive. At zero, the parent owns the entire
original draw. At positive amounts the view synchronously removes the
affected face IDs and draws the new shape from its barycentric anchors.
For a removal without replacement, the old triangles shrink around their
centroids and disappear at one. Multiple edits can reverse independently
as long as they remove disjoint faces. The host's existing mask still
applies to the source face for each emitted triangle.

Use a smooth clock such as `t = u*u*(3 - 2*u)` for a linear cursor
`u` between zero and one. On retreat, reverse from the current cursor,
return every edit to zero and then move the L2 clock toward L1. Dispose
each view before dropping the parent. Abort stale range requests when
changing tiles. An invalid or late enhancement can be dropped while the
last complete draw remains visible.

The shader samples the original photo charts and blends measured sRGB
colors in linear space by confidence. Stationary corners keep their
original texture. The optional `photoWeight` scales the measured color
contribution from zero to one. The **Edit coverage** overlay retains
the existing `showConfidence.value = 1` switch. Cyan marks geometry-only
edits, green marks edits carrying sampled color, and pink marks triangles
as they collapse to open a gap. Unedited faces remain untinted. The color
weight does not measure geometric accuracy. Wireframe, displaced-vertex
and area controls share the parent's uniforms.

Each new face and each shared vertex use two RGBA32UI texels, or 32
bytes each, plus final row padding. The optional precision layer stores
two bits per axis in a spare word of the vertex record. The shader
interpolates the signed corrections at one quarter of the coarse step.
It needs no second position buffer. A standalone removal stores four
face IDs per texel. Sum `view.bytes` across batches and add
`view.sharedBytes` once per parent for the original and filtered draw
indices. Add `view.deltaTriangles` to the original submitted face count
to track the current draw. These estimates exclude host-side arrays,
material overhead and driver allocations.

## Validate locally

Run `pytest tests/test_browser_stream.py tests/test_gpu_mesh.py` with
Node 22 or later. The tests cover base decoding, all edge split
patterns, transfer detachment, folds, shared boundaries and compact
equivalence. The edit tests cover disjoint claims, masked faces, exact
rollback and the packed precision layer. The optional WebGL2 test also needs `MESHSPLAT_CHROME`
pointing to a Chromium executable and `MESHSPLAT_THREE` pointing to a
local Three.js directory containing `three.module.js` and
`three.core.js`. It uses a temporary profile, loopback fixture server
and software WebGL2 to compare rendered pixels, shadows and reversals.
It does not measure native GPU throughput.

For example, on Windows with Chrome installed, run these commands from the
repository root in the virtual environment used for the quick start.

```powershell
npm ci --prefix tests/browser --ignore-scripts --no-audit --no-fund
$env:MESHSPLAT_CHROME = Join-Path $env:ProgramFiles 'Google/Chrome/Application/chrome.exe'
$env:MESHSPLAT_THREE = (Resolve-Path tests/browser/node_modules/three/build).Path
python -m pytest -q tests/test_gpu_mesh.py::test_webgl_vertex_pulling
```
