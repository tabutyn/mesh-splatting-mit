# Local multiview surface proposals

Use `meshsplat.adaptive_surface.AdaptiveSurface` to find additional opaque
surfaces and evidence for openings in an indexed mesh. It runs offline on
the CPU. It does not modify the input, train a model or assume an up axis.
The same code works on a vertical wall, a canopy or an overhang.

## Inputs and units

Provide undistorted pinhole cameras and images in the COLMAP layout and
named camera-Z depth maps from `meshsplat-depth`. An optional `photo_root`
contains higher-resolution versions of the same undistorted views under
`images/`, plus the corresponding `masks/` when masking is enabled.
The crop and field of view must remain the same. The loader scales both
focal lengths and principal-point coordinates to the actual photo size.
Matching is by image name, including its relative directory.

Pass a local patch as indexed vertices and triangles. The coordinates obey
`mesh_xyz = scale * colmap_xyz + offset`. All distances below use the mesh's
units. When using an exported mesh, use the scale and offset from its bake.

```python
from meshsplat.adaptive_surface import AdaptiveSurface

field = AdaptiveSurface.from_scene(
    scene, depths, scale=scale, offset=offset,
    photo_root=high_resolution_scene, exclude=held_out_image_names,
)
proposal = field.propose(
    patch.vertices, patch.faces, max_views=8, max_samples=12_000, min_views=3,
)
print(proposal.stats)
```

Reuse the field across patches to share the bounded image cache. Only the
selected views are used for matching. Sparse photo patches are evaluated
in batches of at most 512 rays. There is no dense high-resolution cost volume.

## Choosing measurements

1. Rank cameras by projected coverage, resolution, incidence and available
   stereo partners. Every counted view must be separated from the other
   counted views by at least two degrees at the measured point. Nearly
   opposite collinear rays are rejected too.
2. Probe each parent face at its center and three interior points. For a
   free-space vote, even the minimum in the surrounding 3 by 3 depth
   neighborhood must lie beyond every probe's uncertainty band. Reproject
   the background point into other views and check its depth independently.
   A depth consistent with the parent vetoes opening that face. Invalid,
   masked and occluded observations provide no positive free-space evidence.
3. Run a minimum cut on the eligible faces' adjacency graph. Opening a face
   earns a benefit proportional to support. Exposed perimeter costs scale
   with edge length. All other faces stay fixed, so smoothing cannot create
   an opening where the measurements failed.
4. Draw area-stratified samples, allocating more rays where depth disagrees
   with a parent. Warp a 13-pixel diamond into the other full-resolution
   images at 17 candidate depths around each prior. Use zero-mean normalized
   cross-correlation (ZNCC) with masked bilinear samples and fit a sub-step
   peak. Require texture, a distinct interior peak, agreement with each
   voting camera's own peak, and independent support. A clear line of sight
   through the proposed surface vetoes it. The existing parent depth is
   sampled separately to quantify the photometric gain.
5. Triangulate the measured points in each reference image using Delaunay
   triangulation. Reject triangles spanning a foreground/background change,
   excessive depth or distance, or missing common camera support. Check the
   three edge midpoints and centroid against the reference depth and mask.
   Drop tiny disconnected groups and unreferenced vertices. Newly measured
   islands can have different connectivity from their parent triangles.

The automatic `pitch` is the larger of 55% of the median parent edge and
two native photo pixels at the patch's estimated range in the best-resolved
selected view. A finite positive override is allowed. The search rejects
near-coplanar duplicates. Foreground displacements are capped at ten pitches.
Background also defaults to ten pitches and can be adjusted independently
with `max_background`. A larger limit only applies behind verified openings.
Beyond five pitches, stronger photometric agreement is required in either
direction. Increasing `max_samples` raises the sampling budget, never the
number of views credited to an observation.

## Reading a proposal

| Field | Meaning |
| --- | --- |
| `vertices`, `faces` | Independent world-space points and triangles indexed only into those points. Empty arrays have shape `(0, 3)`. |
| `anchors`, `vertex_parents` | Each point's original position on a local input triangle and its index. These can seed an edit's transition. |
| `parents` | One local owner per new face, selected by proximity of an anchor to the three anchors' barycenter. A new face can span several original triangles. |
| `displacement`, `foreground` | Euclidean anchor distance and whether the point lies closer to its reference camera than its anchor. |
| `reference`, `colors` | Reference image name and its sampled sRGB bytes per point. These include the original lighting. |
| `support`, `confidence` | Independent camera count including the reference, and the weakest ZNCC among the required supporting matches. |
| `primary_consistent` | The reference depth residual improves over the parent by at least half a depth pixel or 0.3 pitches, whichever is larger. |
| `photo_gain` | ZNCC improvement over the parent, taking the weakest of the required strongest independent comparisons. Zero if too few comparisons are possible. |
| `gaps`, `gap_support`, `gap_veto` | Per-input-face graph-cut decision, clear-view count and number of contradictory depth observations. |
| `stats` | JSON-compatible camera names, filtering counts, gaps and final sizes. `measured` counts supported samples before triangulation. |

## Validation and limits

For a reproducible held-out run, build the priors directly from training views.
The reference list limits which depth maps are written. All other training
photos remain available as stereo support. Both files accept relative image
names, one per line, or a `.json` list of strings or mapping with names as
its values. Unknown names, an empty reference set and a reference also
listed as excluded are rejected. Output filenames and neighbor indices
retain the scene's original sorted camera ordinals.

```sh
meshsplat-depth scene --out train-depths --max-side 1024 --planes 256 \
    --supports 4 --backend cuda --reference-file references.txt \
    --exclude-file holdout.txt
```

Use `--backend cpu` on systems without CUDA. The generated `depths.json`
records excluded names, training camera count, and the actual supporting
photo names for each map. The manifest and image names can identify private
datasets. Keep them alongside the source photographs.

Use `exclude` for held-out names. By default, an excluded camera can never
provide pixels, depth, or a vote. Depth maps listing such a camera among
their stereo neighbors, or lacking neighbor provenance, are skipped. An
otherwise eligible image with a skipped depth map can still provide
**photo-only** support using a stronger, independently isolated correlation
peak. These images are recorded in `stats["photo_only"]` and cannot seed a
surface or justify a deletion. Setting `strict_exclude=False` allows priors
that may depend on held-out images and weakens the independence of a test.
The field cannot change which photographs were used to make an existing
base mesh or estimate the calibration.

Treat these results as candidates. A gap can extend farther than the
configured background budget. Multiple islands can overlap, and matching
can fail on waving foliage, view-dependent highlights or repetitive texture.
Before replacing geometry, compare the candidate and the original against
unused cameras, check connectivity and patch boundaries, and keep the
original where a change makes the result worse. ZNCC, displacement and
triangle count alone do not establish visual improvement.

## Correcting the existing surface

Where there is one continuous surface, existing vertices can also move to
better agree with the measured depths. Run this on the same patch used to
construct the field's coordinate transform.

```python
from meshsplat.surface_fit import fit_surface

delta = fit_surface(field, patch, max_views=12)
candidate_vertices = patch.vertices + delta
```

The result is a float64 XYZ displacement per input vertex. Boundary vertices,
unpaired edges, non-manifold edges, degenerate faces and unsupported vertices
stay fixed. This step uses only cameras with eligible depth maps. It
interpolates within a coherent depth layer, backprojects camera-Z residuals
onto local surface normals, and rejects distant occluders, grazing angles
and low-confidence samples. At least three independent cameras must agree
on the direction. A median and median absolute deviation set robust weights
and an uncertainty threshold. Two local smoothing passes respect sharp
normal and displacement changes. Every surviving vertex must reduce the
depth residual after reprojection in at least three independent views and
at least 60% of the original eligible views.

The returned array is an estimate before fold checks and quantization.
Check the encoded, decoded geometry against held-out cameras. Keep the
original when the evidence is inconclusive. The fitting routine does not
create new connectivity, so it complements the separate island and opening
proposals above.

### Resolving a measured depth step

Use `fit_surface(field, patch, multiscale=True)` to test a wider range of
displacements after the initial fit. This optional pass searches 25 positions
along a locally averaged normal, with denser samples near the parent. Its
range is limited by local edge length, camera distance and depth resolution.
Each hypothesis projects into the individual calibrated depth maps. Sampling
one depth layer at a time avoids averaging the two sides of a silhouette.
Nearer occluders and contradictory free-space observations are treated
differently.

The search aggregates **scores** across one and two rings of neighboring
triangles. It then refines the best depth and reprojects it. At least three
independent views must agree with the measured layer and show a gain over
both the parent and the initial fit. Isolated changes are discarded, and the
perimeter remains fixed. The result is still a displacement array, with no
new vertices or generated texture.

Wider searches can resolve more depth steps and can also fit an unrelated
layer. Compare depth error, silhouette agreement and missed rays against
unused views. The narrower fit is the default.

### Encoding tree crowns

Begin with an existing MVM base mesh, its two-level MVD1 package, the
calibration used to produce it and masked depth maps. For a clean evaluation,
exclude the same test images from both stereo and fitting. Supply a JSON list
of image names relative to the calibrated scene. Omit both exclusion flags
for a run that uses every camera.

```sh
meshsplat-depth scene --out runs/depth-fine --max-side 1024 --planes 256 --supports 4 --exclude-file test-views.json
python -m meshsplat.canopy runs/scene.mvm runs/stream/manifest.json scene runs/depth-fine --transform runs/textured/bake.json --out runs/crowns --exclude-file test-views.json
```

The transform carries the scale and offset of the baked mesh. Omit it if
the scene and mesh already share coordinates. For the first command the
CPU is the default. A CUDA installation can also use `--backend cuda`.
The geometric fit consumes the validity mask in the depth archives and
does not need to reopen the original RGB frames. Use depth maps that
already exclude masked pixels.

By default the encoder prioritizes L2 tiles where at least 75% of sampled
chart pixels pass an excess-green test. The chart helps choose where to
spend computation. Color never determines a point's location or height.
This heuristic can miss leafless trees and select grass or moss. Use
`--minimum-green 0` for all eligible tiles, including untextured data.
`--minimum-observations` sets a lower bound on observed L2 edges.

After the multiscale fit, motions below `--min-motion` times the original
tile edge scale are discarded. For two stationary faces, the edge fitter
checks their shared midpoint and both new slopes in at least three
independent cameras. The two faces split together and reuse their own
photo coordinates. Each accepted split adds one sample and two triangles.
It needs a measured improvement over interpolation. No operation in this
encoder removes a layer, invents a branch or synthesizes a texture.
The mesh can still bridge gaps smaller than the observed depth footprint.

`--step` sets fine precision in mesh units, by default 0.006. A coarse record
uses four times that step. Subsequent ranges refine its coordinates. The
fold check tests the entire transition, including reversals. If a local
fold persists, it pins just the affected corners and rechecks adjacent faces.

The command verifies the local package and prints a descriptor for
`index.json`. Serve that file, `edit-pages.bin` and the listed edit bundles
with HTTP range support. Keep `manifest.json` for offline verification and
compare the decoded result with your source before publishing. The default
12-row pages are independent, so the viewer can request nearby changes
without decoding all preceding tiles.

Run `python -m pytest -q tests/test_canopy.py tests/test_adaptive_surface.py tests/test_surface_fit.py tests/test_multiview.py`
for synthetic checks including biased depths, separate layers, occlusion,
camera exclusion, graph cuts, normal correction and boundary preservation.
