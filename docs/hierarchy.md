# A parent mesh and progressive detail

The overview is a subset of the base vertices on the same quantization
grid. The finer file can omit those coordinates. A link stream records
how to reconstruct the coarse endpoint of each finer vertex. This gives
the renderer a continuous path between meshes, including when the camera
reverses direction.

## Build a hierarchy

Start with a [baked four-sample-per-edge mesh](baking.md#compact-browser-delivery).
Install the AVIF and optional CPU acceleration extras for an offline build.
Each command writes to a new output path.

```sh
python -m pip install -e ".[stream,cpu]"
meshsplat-hierarchy scene.mvm --parent runs/parent.mvm --links runs/ancestry.bin \
    --preview runs/preview.bin --ratio 0.125 --passes 2
meshsplat-compact scene.mvm --out runs/base.mvm --parent runs/parent.mvm \
    --links runs/ancestry.bin --passes 2
```

Keep the JSON returned by both commands. The first provides the parent
transfer index and optional palette descriptor. The second provides the
final child transfer index and the **updated** ancestry descriptor bound
to its byte hash. Keep all three dependencies beside the child. The CLI
uses local filenames and verifies both dependencies before decoding.

For an independent base without a parent, use the command below.
It also flattens a dependent package when its siblings are available.

```sh
meshsplat-compact runs/base.mvm --out runs/standalone.mvm --passes 2
```

The full-resolution geometry retains the original quantized positions,
vertex IDs, triangle order, winding and chart associations. By default,
the compactor copies the base photo pages unchanged. The smaller overview
has its own resampled charts. To permit lossy base charts, add
`--min-psnr 38 --min-p01 34 --speed 6` to the compactor. A candidate
must be smaller and meet both RGB thresholds after decoding. A global
score can hide localized damage, so the second threshold checks the
first percentile of per-triangle chart quality. Neither score is a bound
on every pixel or every face.

Generate the optional [near-field refinements](lod.md) against the
**finished** base. Add the photo tiles before searching their encodings.
Regenerate any edit indexes or light fields against the resulting package.
Changing a file changes its content hash even when the geometry is equivalent.

```sh
meshsplat-lod encode runs/base.mvm data/scene runs/depths --edge-range --out runs/detail
meshsplat-lod verify runs/base.mvm runs/detail/manifest.json
```

## Where the bits go

* **MVM3 geometry.** The encoder compares predictors on sampled blocks.
  Connectivity contexts use visited vertex degree, recent indices and
  unmatched fan edges. The decoder can reproduce predictions from earlier
  corners without a global half-edge mesh. A reference that misses can
  still send an explicit residual. The original ordering is preserved
  even for disconnected or nonmanifold input.
* **Position residuals.** The high bits and magnitude class form an
  entropy-coded symbol. Only the required low bits follow. Optional
  coordinate dictionaries capture repeated grid values. Inherited rows
  advance predictor state from parent values with no residual tokens.
  Raw fallback blocks can include those rows and are checked on decode.
* **Block costs.** A shared model precedes blocks of up to 65,536
  vertices or faces. Each block has its own rANS stream, tail bit count
  and decoded CRC. If the coded body would expand, the encoder writes a
  literal block. Extra `--passes` search equivalent corner references
  offline. For each predictor and width the encoder also tests coding
  parity together with up to six leading bits. The middle bits remain
  packed. An extra table survives only if it pays for itself.
  `--exhaustive` compares all 18 traversal profiles on the complete
  mesh. With `--passes` enabled, it then revisits the winning traversal
  using measured costs for the sign and leading bits of each residual.
  It also tries coordinate peaks relative to nearby values, then mixes
  promising dictionaries across axes. Each change has to reduce the
  complete byte count including tables. This can take hours on large
  inputs. The decoder reads only the winner.
* **MVH1 links.** The encoder groups vertices by their surviving representative
  and records local neighbor ordinals along connected paths to it. Roots
  mark existing values in canonical order. After decoding the finer mesh,
  the reader follows the paths, drops collapsed faces and verifies the
  reconstructed parent geometry by SHA-256. A mismatched parent, a cycle
  or a cross-component link invalidates the refinement. The encoder prefers
  a consistent winding among valid links that decrease distance to the
  root or, at equal distance, decrease vertex ID. It compares gzip with
  zero- and first-order rANS (`FAN1`) on those ordinal bytes.
* **MVR1 and MVD2.** The optional edge range coder spends a presence bit
  decision on a zero displacement and skips its sign and magnitude.
  [Same-face edits](edit-codec.md) can infer all corner indices from
  the parent, pack only active coordinate planes, and refine precision
  with a separate range.

An overview can be larger than the bits it saves in the child.
Compare the cost of the whole path to the viewing goal. For first draw,
use `parent.preview.baseBytes` (palette, header and overview geometry).
For the complete photographic overview, use `parent.preview.bytes`,
which **already includes** the parent file. Add
`child.ancestry.bytes + child.bytes` for the full base after the overview.
Count shared detail ranges once by bundle and offset. Include all manifests,
indexes and optional layers when comparing complete published packages.

## Decode and morph

Use the descriptors returned by the two commands above. In this example
`getBody(name)` returns a checked fetch response's readable byte stream.
`getBytes(name)` returns a `Uint8Array`. Resolve asset names against a
trusted root and authenticate the descriptors themselves.

```js
import {previewPages} from './web/preview.mjs';
import {prepareBasis, expandParent, installParentMorph} from './web/ancestry.mjs';
import {readBase} from './web/stream.mjs';

let basis;
for await (const step of previewPages(
  await getBody('parent.mvm'), await getBody('preview.bin'),
  parent.preview, parent, {signal, retainBasis: true}
)) {
  if (step.type === 'page') displayOverview(step.page, step.pass);
  if (step.type === 'base') {
    basis = await prepareBasis(await getBytes('ancestry.bin'), child.ancestry,
      child, parent, step.source, step.grid, {signal});
  }
}

const amount = {value: 0};
let header, source, roots, first = 0;
for await (const step of readBase(await getBody('base.mvm'), child.stream,
                                  {signal, basis})) {
  if (step.type === 'header') header = step.header;
  if (step.type === 'geometry') ({source, roots} = step);
  if (step.type === 'page') {
    const count = header.pages[step.page].triangles;
    const mesh = await buildFinePage(header, source, first, step);
    mesh.geometry.setAttribute('mvhParent', new THREE.BufferAttribute(
      expandParent(source, roots, first, count), 3, true));
    installParentMorph(mesh.material, amount);
    mesh.frustumCulled = false; // or bound the union of both endpoints
    queueForUpload(mesh);
    first += count;
  }
}
```

The host supplies the drawing and upload functions. Use a normalized
unsigned 16-bit child position attribute with one triple per corner.
The [local inspector](inspector.md) shows a complete Three.js integration.
For large models, decode in a worker, bound the number of waiting pages,
and stage GPU uploads across frames. A decoded block is a progress event.
Wait for the complete verified geometry before transferring surface ownership.

For a direct upgrade after discarding the overview, use
`fetchGeometryPrefix(parentUrl, parent.stream, {signal})` from
[`web/stream.mjs`](../web/stream.mjs). Pass its `source` and `header`
to `prepareBasis`. This requests the header and geometry in one HTTP range,
checks each digest and verifies the exact extent of a 206 response. If a
server ignores the range, the reader cancels the full transfer after
geometry. A partial parent can supply coordinates but cannot open detail
tiles. Keep a resident basis across the upgrade to avoid this request.

If a module worker is unavailable, pass `timeSliceMs: 3` to both
`prepareBasis` and `readBase` with a block-indexed stream. The decoder
can yield within a block and resume with the same entropy state and
prediction history. The time slice is a scheduling target. Browser work,
GPU uploads and a single decoding step can still take longer.

### Stage WebGL2 uploads

The optional [upload queue](../web/multiview-upload.mjs) targets
Three.js r180. It accepts normalized unsigned 16-bit attributes and
optional unsigned 32-bit draw indices. For each large RGBA8 atlas,
create a fresh `THREE.DataTexture(null, width, height)` with no mipmaps
or vertical flip. Set filtering and color space before queuing it.
The queue sends complete rows and keeps at most two pending atlases
when the caller awaits each addition.

```js
import {stagedAttributes} from './web/multiview-upload.mjs';

const stats = {};
const uploads = stagedAttributes(THREE, renderer, stats, signal, {
  indices: true, bytesPerFrame: 2304 * 1024
});
try {
  for await (const {mesh, pixels} of readyPages) {
    const atlas = mesh.material.map;
    uploads?.add(mesh.geometry);
    if (uploads?.rows) await uploads.atlas(atlas, pixels);
    else {
      atlas.image.data = pixels;
      atlas.needsUpdate = true;
      renderer.initTexture(atlas);
    }
  }
  await uploads?.finish();
} catch (error) {
  uploads?.cancel();
  throw error;
}
```

Calculate bounds before queuing a page. Leave the new mesh offscreen
until the queue finishes. The host owns geometry and material disposal,
and must retain the source for a texture reload on context restoration.
For a one-way upgrade, call `geometry.userData.releaseParent?.()` once
the morph reaches 1 to free its extra position buffer. Keep that buffer
if the same mesh must reverse later.

### Animate one surface

Once the new page set is ready, replace the overview with the child at
`amount.value = 0`. Each new face starts at zero area or on an exact
parent face. Advance the uniform to 1 with a smoothstep easing curve.
Use one opaque surface throughout. Reverse the same clock on retreat.
Rejoin the full base before switching to the next topology. The finer
MVD1 levels use their own parent edge records and measured displacements.
A photo can arrive later independently of geometry.

The simplifier uses endpoint quadric costs with an orientation check
over the continuous trajectory. `--ratio` is a target. Degenerate input,
disconnected surfaces, boundary constraints or rejected folds can prevent
it from being reached. Use `--preserve-boundary` to keep open rims.
The orientation test does not prove global absence of self-intersections.

## Further reading

The implementation draws on the [mesh compression survey by Peng, Kim
and Kuo](https://mcl.usc.edu/wp-content/uploads/2014/01/200503-Technologies-for-3D-triangular-mesh-compression-a-survey1.pdf),
[Alliez and Desbrun's valence-driven connectivity encoding](https://researchportal.ip-paris.fr/fr/publications/valence-driven-connectivity-encoding-for-3d-meshes/),
[Hoppe's progressive meshes](https://courses.cms.caltech.edu/cs175/cs175-01/resources/hoppe.pdf)
and [Garland and Heckbert's quadric error metrics](https://www.cs.cmu.edu/afs/cs.cmu.edu/user/garland/www/quadrics/index.html).
The formats here use their own predictors, ordering and integrity checks.
