# Progressive geometry for MVM1, MVM2 and MVM3

MVD1 adds local geometry to an existing [base mesh](baking.md#compact-browser-delivery).
The viewer can keep the distant mesh and request two successive refinement
levels near the camera. Each request covers a spatial patch within a single
base texture page. Neighboring patches can use different levels.

## Build and verify

Start with a full-resolution MVM1, MVM2 or [MVM3](hierarchy.md) base, the calibrated pinhole scene and
its multiview depth maps. Supply the same scale and offset used to move the
source mesh from the camera solution to the exported coordinates. All
distances below use meters.

```sh
python -m meshsplat.lod encode scene.mvm data/scene runs/depths \
    --out runs/detail --backend cuda --cache runs/scratch \
    --scale 1 --offset 0 0 0
python -m meshsplat.lod verify scene.mvm runs/detail/manifest.json
```

Add `--edge-range` to compare MVR1 against the default gzip representation
for each range. The range coder predicts activity from recent nonzero
edges. A nonzero edge also carries sign and significant magnitude bits.
Decoding restores exactly the same edge codes and parent patch IDs.
Use the current Python and browser readers for this option.

Use a fresh output directory. Omit `--backend cuda` to evaluate the image
matches on CPU. `--camera-mib` sets the GPU camera cache budget, with a
default of 320 MiB. `--max-views` controls how many candidate cameras the
matcher considers per edge. It defaults to seven and needs at least three.
The optional `--fallback-views 13` permits up to thirteen cameras in total
when the first pass lacks support. The matcher keeps all measured zeros
and displacements from the first pass. With this option, use
`--fallback-weight 0.5` to halve the newly recovered offsets if a check
on held-out imagery supports doing so. The default weight is one. The
[extra camera statistics](detail.md#trying-extra-cameras) distinguish
additional attempted baselines and accepted measurements. This setting
changes only how the encoder obtains its estimates. The file format and
decoding cost per triangle stay the same.
`--photo-root` can supply higher-resolution versions of the same undistorted
images and masks. Keep the original framing, camera names and relative paths.
`--cache` places temporary camera buffers in memory-mapped
files. This is useful when the collection of images and depth maps is larger
than available RAM. Geometry is processed one patch at a time after the
base mesh loads.

To test additional measured relief, first keep the standard photo scale
and enable the [paired curvature pass](detail.md#comparing-curvature-within-each-camera-pair).
If a second, higher-resolution set of the same calibrated images and masks
is available, a separate search can try the remaining unresolved edges.

```sh
python -m meshsplat.lod encode scene.mvm data/scene runs/depths \
    --out runs/detail-extra --backend cuda --cache runs/scratch \
    --max-views 7 --fallback-views 13 --fallback-weight 0.5 \
    --paired-curvature --fallback-photo-root data/originals \
    --fallback-image-size 2560 --scale 1 --offset 0 0 0
python -m meshsplat.lod verify scene.mvm runs/detail-extra/manifest.json
```

Omit both fallback photo options when only one scale is available.
The two scales draw from the same GPU camera budget. Processing time
and disk space can increase substantially. Compare held-out measurements
before using these options for a new capture.

To test a blurred or partially obstructed reference, add
[`--alternate-primary`](detail.md#retrying-from-a-different-reference).
For visible midpoints with unreliable endpoints, try
[`--midpoint-consensus`](midpoint.md). Both options are off by default.
They can be used independently. When combined, all full-profile estimates
take precedence over direct midpoint proposals, including estimates of
zero displacement. Compare each option on the same decoded parents and
use held-out views to decide whether the new offsets improve agreement.

The encoder reports which edges have calibrated support, how many actually
moved, and how many corrections were suppressed to prevent inverted faces.
It gives the cumulative triangle count and incremental compressed bytes for
each level. These byte counts exclude the original base, JSON manifest and
any separate photo bundles. Compare both geometric error and support rates
alongside file size. A low count of measured offsets can produce a very small
file even when many more triangles are displayed.

In the level summaries, `interpolatedEdges` have no measured correction.
`observedUnmovedEdges` include measured zeros, corrections rounded to zero
and corrections suppressed by the triangle guard. `observedFraction` and
`movedFraction` divide the corresponding counts by all split edges in
emitted records at that level. The provider statistics also include
queries on patches ultimately omitted from the stream. These summaries
do not change the MVD1 bytes or the browser decoder.

### Try both levels without a dataset

Run the following in an empty output directory with the test or multiview
extra installed. The synthetic scene is rendered at 384 pixels across. The
depth pass uses a smaller image, leaving the photo pass finer samples than
the base mesh provides.

```sh
meshsplat demo --width 384 --steps 0 --out demo
meshsplat-depth demo/scene --out depths --max-side 96 --planes 48
meshsplat-fuse demo/scene depths --out fused --voxel-size 0.05
meshsplat-bake demo/scene fused/mesh.npz --out textured
meshsplat-webmesh fused/mesh.npz textured --predict --out scene.mvm
meshsplat-lod encode scene.mvm demo/scene depths --out detail --target 512
meshsplat-photos fit scene.mvm demo/scene --out samples --resolution 16
meshsplat-photos pack scene.mvm detail/manifest.json samples --out stream
meshsplat-photos verify stream/manifest.json
meshsplat-lod verify scene.mvm stream/manifest.json
```

Use `stream/manifest.json` with the [progressive reader](streaming.md).
It describes both the geometry ranges and the [photo tiles](photos.md).
This small example exercises the file formats and decoder. It uses all
nine views, so it cannot measure accuracy on an unseen camera.

## Geometry and chart ownership

The default target is 4096 base triangles per patch. Within each material,
split face centroids along their longest axis and separate distant islands.
Original triangle IDs break ties. Sort each leaf by increasing source ID.
Faces touching globally nonmanifold edges are isolated in base-only patches.
The remaining patches preserve their original perimeter, including holes.
A patch without any nonzero measured correction at either level stays at
base resolution. Sometimes a feature appears only at the quarter points
of an edge. In that case the encoder retains a linear L1 parent solely
to predict the measured L2 surface. The summary counts these patches in
`linearParents`. The last available level always moves at least one edge.

A separate offline partition is useful for fitting high-resolution textures
in parallel with the geometry. The vertex and triangle ordering of the base
must stay fixed until both passes are complete.

```sh
python -m meshsplat.lod partition scene.mvm --target 4096 --out runs/patches.npz
```

For tile `i`, use `face_ids[offsets[i]:offsets[i+1]]` to recover the ordered
global base triangle IDs. The file also contains the base SHA-256, target,
page indices and original bounds. Neither this sidecar nor the source
photographs are required by the viewer.

```python
from meshsplat.lod import Reader

reader = Reader("scene.mvm", "runs/detail/manifest.json")
tile = reader.decode(0, level=2)
xyz = tile.vertices[tile.faces]
source_face = tile.face_ids[tile.parents]
uv = tile.uv
```

`xyz` contains one XYZ triple per triangle corner. `uv` contains the two
barycentric components for corners B and C of each source face. Evaluate the
material using its original chart coordinates, or map to a finer chart in
the same tile-local base order. The local vertex array remains indexed
across texture seams. Expand corners only if required for display.

## Load a patch progressively

`Reader.refinements` returns a lazy iterator. The first request for an
active patch reads and validates only L1. Requesting the next item reuses
the decoded parent to build L2. Leave the iterator paused while deciding
whether the camera is close enough to justify another request.

```python
stream = reader.refinements(0)
level, visible = next(stream)

# Later, when the camera approaches this patch
try:
    level, visible = next(stream, (level, visible))
finally:
    stream.close()
```

If the second request fails, the first patch remains usable. Treat its
arrays as read-only until the iterator is closed. Pass `level=1` to stop
after the first refinement. A base-only patch or an explicit `level=0`
yields one pair with level zero and performs no range reads. Pass
`charts=False` to omit parent IDs and chart coordinates when only geometry
is needed. The convenience method `decode` consumes the iterator and
returns the last available patch.

The default reader uses local bundle files. See the
[HTTPS streaming example](streaming.md#stop-after-one-patch-level) for
remote geometry, compressed range caching and optional photo requests.
A transport can subclass
`Reader` and implement `_range(self, entry)` to return the requested
compressed bytes. Verify the transport's byte interval and total bundle
size before handing the response to the reader. The reader checks the
byte count and hash, bounds decompression, and validates the topology,
displacements and spatial bounds before yielding each patch. The offline
`verify()` also reads full local bundles and checks the face partition.

## Choose detail from a perspective camera

The [selection helper](../web/select.mjs) works with a validated MVD1 index
and the [browser reader](streaming.md#browser-worker). Supply the eye in
the exported coordinate frame and the vertical field of view in radians.
Use the physical framebuffer height for a threshold in device pixels.

```js
import {selectDetail} from "./web/select.mjs";

let previous;
function update(index, eye, height, fovY, intersectsFrustum) {
  previous = selectDetail(index, {
    eye, focalPixels:height / (2 * Math.tan(fovY / 2)),
    visible:bounds => intersectsFrustum(bounds.slice(0,3), bounds.slice(3)),
    pixelsPerEdge:4, maxTiles:48, maxTriangles:1_500_000,
    maxPhotoBytes:64 * 1024 * 1024, previous,
  });
  return previous;
}
```

For each visible box, the helper estimates the typical edge size on screen
from its median edge length and the distance to the nearest point on the
box. It requests the first level at four pixels and the second at eight
by default. These thresholds approximate visual benefit. They do not bound
projection error. A previous selection keeps its level down to 85% of the
entry threshold to limit changes during small camera motions. Reset
`previous` when changing assets.

Each item in `patches` gives the `id`, requested geometry `level` and
`photoLevel` in priority order. Use `client.refinements(id, {level, signal})`
to display each parent before its child. A photo level of zero means the
base atlas suffices. If a coarse photo is selected with fine geometry, use
`fallbackUv` when present and `detailUv` otherwise. Cancel requests for
patches that leave the plan, restore their base faces and release them.
Keep a displayed parent during upgrades. Use a bounded queue so navigation
can interrupt work before the entire plan has been downloaded.

`triangles` counts both retained levels, even when only the finest is
visible. `photoBytes` allows one decoded RGBA texture per selected patch.
`geometryBytes` and `photoTransferBytes` count compressed ranges from an
empty cache. Allow additional space for the base, decoder scratch buffers,
uploads, index buffers, and any overlapping old and new textures.

## Predicting each refinement

Use the decoded base coordinates as float64 during both prediction passes.
Compute each decoded component as `q * extent / 65535 + min`. Preserve the
original vertex index equivalence even if quantization maps two distinct
vertices to the same point.

Visit the patch's triangles in order. Within ABC visit AB, BC, CA in that
order. Group edges by unordered endpoint IDs. Split exactly those with two
incident faces in this patch, in order of first occurrence. Excluding all
perimeter edges keeps exactly the same endpoints and segments across
mixed-level boundaries, without skirts or T-junctions. A face with `k` split
edges gains `k` additional triangles. With `F` parent faces and `E` eligible
edges, the child count is `F + 2E`. Closed regular regions approach 4×
and 16× relative to the base. Open boundaries and unavailable measurements
reduce the totals.

For each eligible edge, sum the two unnormalized, oriented face vectors
`cross(B - A, C - A)` and normalize the sum. A norm of at most `1e-20`
gives the zero vector. The shared child position is

```text
midpoint = (A + B) / 2 + normal * (code * step)
```

The camera matcher sees two endpoints and a normal in the exported frame.
It estimates the middle sample's displacement relative to the measured
endpoint trend. The encoder uses zero for unsupported edges and for edges
touching a collapsed face. It clips measurements to 35% of edge length
before quantization. Each patch uses a symmetric signed-byte code with
`step = max(precision / level, peakAbsoluteOffset / 127)`. The default
precision is 0.002 m. The encoder rejects corrections that would invert a
child in its parent's tangent plane. This local check cannot rule out
intersections with unrelated surfaces. The next level is measured against
the reconstructed parent, including its quantization.

Let M, N, P be the midpoints of AB, BC, CA. Rotate the parent cyclically
for the one- and two-edge cases. Emit each parent's children consecutively
in the exact order below.

| Split edges after rotation | Children |
|---|---|
| None | ABC |
| AB | AMC, MBC |
| AB and BC | AMC, MNC, MBN |
| All three | AMP, MBN, PNC, MNP |

Apply the same templates to per-corner UVs, always using the arithmetic
mean for midpoint UVs. Two charts sharing a vertex can have different UVs.

## Range transport

`manifest.json` contains `format` = `MVD1`, `baseSha256`, `baseTriangles`,
`target`, `bundles` and `tiles`. Tile IDs and bundle indices start at zero.
The manifest must come from a trusted release. Hashes bind byte ranges to
that manifest and the manifest to its exact base package.

- Each bundle has `url`, `bytes` and `sha256`. The offline verifier expects
  sibling filenames. Geometry bundles are written in spatial order,
  separately per level, and capped at 96,000,000 bytes by default.
- Each tile has `id`, `page`, `baseTriangles`, `edgeMeters`, `bounds`
  and `levels`. Bounds are XYZ minimum followed by XYZ maximum over all
  vertices including displaced children. The median positive base edge
  length provides a camera-independent scale for projected-size selection.
- Zero, one or two ordered level records give `bundle`, `offset`, `bytes`,
  `rawBytes`, `sha256`, `triangles`, `step`, `edges`, `observedEdges`,
  `movedEdges` and `guardedEdges`. Optional `indices` = `runs` on L1 selects
  consecutive face runs. Optional `coding` = `gaps` on either level selects
  sparse displacement ordinals. Texture records reference separate photo
  bundles. Use `python -m meshsplat.photos verify` to check the images.

Fetch bytes `offset` through `offset + bytes - 1` inclusive. Configure storage
for byte ranges with no content transformation. Check HTTP 206 and the
returned interval and total size. A coalesced response can be sliced into
its constituent ranges. Verify each compressed range's SHA-256 before
decoding it. Each is a single independent gzip member. Limit inflation to
`rawBytes`, reject trailing bytes, and enforce topology counts.

All integers in the 24-byte header are little-endian.

| Offset | Width | Field |
|---|---|---|
| 0 | 4 | ASCII MVD1 |
| 4 | 4 | Level, 1 or 2 |
| 8 | 4 | Tile ID |
| 12 | 4 | Base triangle count |
| 16 | 4 | Number of eligible edges at this level |
| 20 | 4 | Byte length of the base triangle index stream |

Immediately after the header, L1 stores page-relative triangle ordinals as
unsigned LEB128 gaps, each equal to `current - previous - 1`, starting with
`previous = -1`. L2 stores zero index bytes and uses the L1 mesh. Bound each
unsigned value to five bytes and reject overlong encodings or indices
outside the relevant page.

With `indices` = `runs`, L1 stores interleaved unsigned LEB128 pairs
`skip, runLengthMinusOne`. Starting from `previous = -1`, emit the first
ordinal at `previous + 1 + skip` and the following `runLengthMinusOne`
consecutive ordinals. Set `previous` to the last emitted ordinal. Only the
first pair can have a zero skip. For example, `0, 2, 4, 1` expands to
page-relative ordinals `0, 1, 2, 7, 8`. Require complete pairs, check
their total against the patch's base face count before allocating, and
reject adjacent runs, excess ordinals or any L2 index coding. L1 index
bytes range from two (run coding) or the face count (ordinary gaps) to
five times the face count. Every integer must have the shortest possible
encoding and fit in a uint32.

Dense coding stores one signed byte per eligible edge in the prescribed
order. With sparse coding, read a little-endian uint32 gap-stream byte
count, then that many bytes of LEB128 gaps for nonzero edge ordinals, then
one signed nonzero byte per listed ordinal. Use zero for every unlisted
edge. The number of selected ordinals equals `movedEdges`. The value
`-128` is reserved. The encoder tries alternatives only when their
uncompressed representation is shorter. It compares actual compressed
range sizes including the extra manifest labels. Face index compression
and displacement compression are independent.

The base remains visible during loading and on failed requests. Replace
only the confirmed set of parent faces once their new geometry is decoded.
Evict fine patches independently. A level-two patch needs only its own
level-one range, its level-two range and the preexisting base.

## Compare transfer and decoding costs

```sh
python -m meshsplat.lod_benchmark scene.mvm runs/detail/manifest.json \
    --scratch runs/scratch --repeats 3
```

The benchmark compares incremental geometry reads with one gzip file of
pre-expanded graphics buffers per detail level. It uses the decoded mesh
from the same manifest for both paths. Each triangle has three corners,
each with float32 XYZ and two normalized uint16 base-atlas coordinates.
The temporary gzip file is written in the requested scratch directory
and verified against the original expanded bytes before timing.

The range test starts at the patch with the most displaced edges and adds
neighbors in order of distance between bounding-box centers. A patch with
only one available refinement contributes that level even in the finest
comparison. Each sample includes all required ancestors, SHA-256 checks,
inflation, geometry reconstruction and expansion. For L2, the nested
`fromResidentParent` report counts and times only the additional range
and work after L1 has been decoded. It uses the same iterator and the same
observations as the full two-level measurement. Timings accumulate one
patch at a time to keep memory bounded. A patch with no L2 range adds
zero upgrade bytes and zero upgrade time.

The whole-file test inflates the entire
pre-expanded stream into a reusable 1 MiB buffer, giving a lower bound on
assembly cost. At large visible fractions, directly inflating precomputed
geometry may be faster. The range path can transfer much less data when
few close patches are needed.

The distant base mesh and its atlas are assumed resident. The benchmark reports
manifest bytes separately. Local warm-cache CPU timings exclude network
latency, photo delivery, graphics upload and drawing. Measure those in the
target viewer before choosing distance thresholds.
