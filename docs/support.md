# Filter a fused mesh with camera evidence

Use this optional step after depth fusion and before gap recovery or texturing.
It removes triangles from an existing surface. It preserves original positions,
colors, normals and face order for the retained geometry.

```sh
python -m meshsplat.support data/scene runs/fused/mesh.npz runs/depths \
  --out runs/selected
```

The scene must use the same undistorted COLMAP cameras and coordinates as the
depth maps and fused mesh. Use the original masked camera-Z maps with confidence
values in [0, 1]. The voxel size comes from `fusion.json` next to the source NPZ.
Pass `--voxel-size` in calibration units if that metadata is unavailable.
The filter rejects repeated indices within a triangle, zero-area triangles
and repeated index triples in any corner order. Repeated faces could otherwise
inflate the apparent size of a component.

By default, tracks with identical XYZ coordinates count as one landmark.
If a source intentionally stores independently solved tracks at identical
coordinates, use `--keep-duplicate-tracks` to count each record separately.
This also reproduces the former density calculation. It can overstate the
evidence when several records describe the same feature. Neither mode
increases the number of camera-center votes.

By default, independently supported components with at least 64 faces survive.
For an acquisition of a single continuous surface, add `--dominant` to keep only
the supported component with the most faces. That choice can remove legitimate
detached objects, islands, or surfaces split by an occlusion. Review the mask
before using it for a different type of capture.

## Recovering supported boundary regions

Photographs near the end of a survey may show a surface from only a narrow
range of angles. The density and parallax checks can cut off a continuous
part of that surface. To reconsider such cuts, run the optional second pass
on the same fused input and depth maps.

```sh
python -m meshsplat.support data/scene runs/fused/mesh.npz runs/depths \
  --out runs/with-edges --recover-edges
```

This pass runs after component selection. It can only restore original
triangles connected to a retained surface. No coordinates are estimated
or moved. It works with or without `--dominant`.

1. Group excluded triangles along edges shared by exactly two excluded
   faces and no retained faces. Count a boundary attachment only where
   one excluded and one retained face share an edge. A single common
   vertex cannot join components. At least three boundary edges are required.
2. Count each distinct vertex in a component once, excluding vertices
   already used by the retained mesh. At least half of these new vertices,
   and at least six in total, must have three or more agreeing optical
   centers, at least three times as many agreements as free-space votes,
   and angular spread of at least one degree. Their smallest pixel footprint
   must be at most one voxel pitch. The footprint must also fit within
   24 pitches times the sine of the spread angle. This permits greater
   depth uncertainty than the initial filter on a well-supported region.
3. Treat a vertex as contradicted when at least two centers see free space
   and their count equals or exceeds the agreements. Reject components
   with more than 10% contradicted new vertices. Exclude individual faces
   with two or more contradicted corners.
4. A strong face has at least two new corners that pass step 2. A weaker
   local check accepts two new corners with at least two agreeing centers
   each, no free-space votes, at least half a degree of angular spread and
   pixel footprints within one pitch. Keep only faces within eight
   face-to-face steps of either type, without traversing excluded faces
   from step 3. Recheck each surviving fragment for at least three rim
   edges, three strong faces and `--min-component` faces in total.

The depth maps supply all camera votes. This stage does not compare
image intensities again. A connected, consistently misestimated background
can still pass. Check the recovered faces in several views, especially near
sky, vegetation and occlusion boundaries. Also compare against views or
surveys where the initial filter correctly suppressed distant clutter.

## Outputs

The output directory must be empty. Each run writes these files.

| File | Contents |
| --- | --- |
| `keep.npy` | Boolean mask aligned with the input faces. |
| `edge_faces.npy` | Boolean subset of `keep.npy` restored by `--recover-edges`, written only with that option. |
| `support.npz` | Evidence aligned with the original vertices, plus the scene scales. |
| `support.json` | Input and output counts, voxel size, parameters and camera count. |
| `mesh.npz` | Compact indexed mesh, omitted with `--mask-only`. |

The report lists the original track count in `input_landmarks`, the number of
distinct positions in `unique_landmarks`, and the number used by the filter in
`landmarks`. The `keep_duplicate_tracks` field records the selected mode.
`recover_edges` records whether the optional pass ran. `recovered_faces`
counts the restored triangles. The original `score` and `smoothed` fields
continue to describe the initial selection.

To apply the mask to another per-face attribute, index the original array
with `np.load('runs/selected/keep.npy')`. The compact mesh renumbers the retained
vertices in original index order. It includes `colors` and `normals` if supplied.

## How the evidence works

* Each optical center contributes at most one vote per vertex across all its
  maps. Coordinates are rounded to one millionth of a voxel pitch to account
  for floating-point error when a camera rotates in place. If one map agrees
  and another from the same center contradicts it, agreement takes priority.
  The camera-Z tolerance is the greater of two voxel pitches
  and 1.2% of the projected depth. An earlier hit can hide the vertex and is
  ignored. A later hit is a free-space contradiction. Missing or low-confidence
  values do not vote. The default `--min-confidence` is 0.1.
* `spread_deg` is the arccosine of the magnitude of the mean unit direction to
  the agreeing cameras. `pixel_size` records their smallest estimated world
  distance per pixel. A direct stereo vote requires four agreeing camera
  centers, or all centers in a two- or three-view capture. It also requires at
  least 5 degrees of angular spread and enough parallax to limit the estimated
  depth uncertainty to three pitches per pixel of disparity error. Free-space
  votes can exceed the number of agreements by at most one.
* With at least eight sparse landmarks, an alternative test requires two
  agreeing camera centers separated sufficiently to give one degree of spread,
  a nearby landmark and a dense local neighborhood. The reference radius is
  the median distance to the eighth other landmark, clamped to 2–12 pitches.
  For exactly eight landmarks it is two pitches. The nearest and eighth
  distances must be below 1.5 and 2.25 radii. Free-space votes may number at
  most twice the agreements plus one. Sparse points alone cannot start a patch.
* A third test protects coherent surfaces at the edge of sparse landmark
  coverage. It requires at least three agreeing centers, at least three times
  as many agreements as contradictions, and at least three degrees of spread.
  The estimated depth uncertainty may reach six pitches per pixel of disparity
  error. The nearest and eighth landmarks must be within 2.5 and 5 radii.
* The saved binary `score` marks vertices passing any test. Diffusion averages
  each vertex with its graph neighbors over `--smooth-steps` iterations (36 by
  default). The first two tests share one field and require 40% local support.
  The third test has its own field and requires 50%. The saved `smoothed`
  value is the maximum of the first field and 0.8 times the second. This
  keeps the acceptance threshold at 0.40 without adding weak votes to
  isolated direct observations. The resulting core can grow up to
  24 edges through neighborhoods where the locally averaged eighth-landmark
  distance is below three radii. A further ten-edge margin and three-edge
  morphological closing preserve nearby rims and small weak intervals.
* A face survives a two-of-three vertex vote. Each surviving component still
  needs at least three directly supported vertices and `--min-component` faces.
  Selection uses the mesh graph so separate sheets cannot exchange evidence.

This is a visibility and consistency heuristic. It can retain indirectly
supported faces near strong observations, miss thin or weakly observed
surfaces, and leave open cuts. The depth maps and landmarks also contributed
to reconstruction, so their agreement does not establish independent geometric
accuracy. Graph distances assume reasonably uniform triangles from fusion.
Compare calibrated projections and retained landmarks before baking textures.
