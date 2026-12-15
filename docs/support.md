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

## Outputs

The output directory must be empty. Each run writes these files.

| File | Contents |
| --- | --- |
| `keep.npy` | Boolean mask aligned with the input faces. |
| `support.npz` | Evidence aligned with the original vertices, plus the scene scales. |
| `support.json` | Input and output counts, voxel size, parameters and camera count. |
| `mesh.npz` | Compact indexed mesh, omitted with `--mask-only`. |

The report lists the original track count in `input_landmarks`, the number of
distinct positions in `unique_landmarks`, and the number used by the filter in
`landmarks`. The `keep_duplicate_tracks` field records the selected mode.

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
