# Recover missing surfaces from calibrated views

This optional stage runs between fusion and texture baking. It requires a
mesh from multiview reconstruction in the same world frame as the cameras.
It does not require an up axis, an elevation map, or a specified surface
shape. Keep the original fused mesh for comparisons.

## Run a first pass

```sh
meshsplat-complete data/scene runs/fused/mesh.npz --out runs/recovered \
    --planes 128 --max-side 576 --backend cuda
meshsplat-bake data/scene runs/recovered/mesh.npz --out runs/rebaked
```

The CUDA option accelerates visibility. The pair sweeps and sparse solve
run on CPU. Supply a new output directory. The default ranks all views
and accepts one contributing reference view. Set `--limit` to allow more.
When inspecting a small area, use `--reference path/in/images.jpg` once per
candidate view. Only the reference selection changes. The entire camera
collection remains eligible for stereo support.

For an additional pass with accurate foreground masks, add `--silhouettes`.
This permits a larger inferred region where the reference shows texture
but the available stereo cameras see an occluding surface. A silhouette
constraint requires a background-to-foreground transition along the reference
ray in at least three support views. Nearby inferred vertices need not each
have three transitions. A foreground cone supplies an exterior bound.
It cannot measure the distance to the hidden surface or recover the shape
of a hidden concavity.

Use `--photos` for an alternate resolution of the identical undistorted
support images and masks. The reference grid still uses `--max-side`.

## How recovery works

1. Rasterize the current mesh from the input cameras. Score masked gaps
   near visible geometry, downweighting large unbounded backgrounds. Exclude
   clipped regions connected to the image boundary. Use accurate masks to
   exclude sky, reflections and moving subjects whenever possible.
2. Score pairs of cameras using the overlap of their projected footprints
   and their triangulation angle at the gap. Filtering nearly identical
   directions prevents a pan from being treated as many depth observations.
   The best reference for seeing a gap can differ from both members of a
   stereo pair.
3. Warp support images onto a sequence of inverse-depth planes in the
   reference camera. Compare local intensity patterns using normalized
   cross-correlation. Reject insufficient texture and invalid mask pixels.
   Check each supporting image against a depth buffer of the existing
   surface. Require an interior depth peak on comparable samples in at
   least one pair and support from at least two pairs near the fitted
   depth. These pairs can share a camera. A visibility change or a high
   score that stays flat across depths is insufficient.
4. Estimate a continuous depth field with a sparse robust least-squares
   solve. Existing intersections constrain the rim. Silhouette votes limit
   excursions into observed free space. Check pair support again at the
   fitted depths. Reject regions without stereo evidence and depths
   contradicted by a majority of the in-frame masks when at least three
   support views are in frame. By default,
   `--max-span` limits interpolation distance from stereo observations in
   reference pixels. With `--silhouettes` it also permits that distance from
   an accepted silhouette constraint, with an overall cap of eight times
   the radius from stereo support. These checks precede triangulation.
   Zero disables interpolation in both modes.
5. Triangulate along short diagonals and reject steep folds, long edges
   and components with fewer than three stereo-confirmed vertices or two
   distinct rim anchors. Patches meet the current mesh at sampled rim
   positions. They use fresh indices, so manifold closure would require
   remeshing both sides.

## Vertex provenance

`mesh.npz` contains `vertices`, `faces` and `colors`, preserving the input
positions, indices and RGB in their original order before any additions.
Other input arrays are omitted. The sidecar `vertex_provenance.npy` has
one unsigned byte per output vertex in this same order, after triangle
filtering and patch compaction. A pass that adds nothing still writes the
sidecar, with every vertex marked as input.

The `provenance` object in `completion.json` gives the format version,
file name, dtype, flag values and counts. Version 1 assigns exactly one
of the first four roles to each vertex. The last bit qualifies some anchors.

| Bit value | Flag | Meaning |
| ---: | --- | --- |
| 1 | `input` | Supplied to this run, including any output of earlier runs. |
| 2 | `anchor` | A new rim vertex sampled on the mesh visible before this increment. |
| 4 | `stereo_confirmed` | A regularized depth fit that passes the final stereo checks. |
| 8 | `inferred` | A fit without that confirmation, including interpolation and possible silhouette guidance. |
| 16 | `shared_anchor` | A rim vertex used by multiple retained components within one increment. Its stored value is 18. |

Shared anchors count toward both anchor totals. They do not identify
coincident positions across increments. The labels give no per-camera
confidence or separate weights for interpolation and silhouettes. A
triangle can contain vertices with different roles.

```python
import hashlib
import json
from pathlib import Path
import numpy as np
from meshsplat.bake import mesh_fingerprint

out = Path("runs/recovered")
info = json.loads((out / "completion.json").read_text(encoding="utf-8"))["provenance"]
roles = np.load(out / info["file"], allow_pickle=False)
with np.load(out / "mesh.npz", allow_pickle=False) as mesh:
    assert info["version"] == 1 and roles.dtype == np.uint8
    assert roles.shape == (len(mesh["vertices"]),)
    assert hashlib.sha256(roles).hexdigest() == info["flags_sha256"]
    assert mesh_fingerprint(mesh["vertices"], mesh["faces"]) == info["mesh_sha256"]
    inferred = (roles & info["flags"]["inferred"]) != 0
    faces_with_inference = inferred[mesh["faces"]].any(axis=1)
```

The hashes check the raw flag bytes without the NumPy header and the
ordered geometry without RGB. Keep the report with its mesh and sidecar.
The `increments` list gives zero-based `start_vertex` and `start_face`
along with `added_vertices` and `added_faces`. Rejected attempts add zero
rows. Each accepted increment also records its reference, pair indices in
sorted COLMAP order, `observed` (stereo-confirmed fits), `interpolated`
(inferred vertices), `anchors` and `shared_anchors`.

`max_stereo_distance_px` reports the greatest image-plane distance from
an inferred vertex to its nearest retained stereo-confirmed vertex in
the increment. The nearest vertex may belong to a different component.
Losing a confirmed vertex during triangle filtering can increase this
distance beyond the pre-triangulation limit.

## Evaluating the result

Check the added vertices against the original confidence-masked camera
depths. Supply the same voxel size as the fusion run, in calibration units.
Here the example pitch is 0.05.

```sh
meshsplat-audit data/scene runs/recovered runs/depths --voxel-size 0.05
meshsplat-audit data/scene runs/recovered runs/depths --voxel-size 0.05 --exclude-used
```

The command verifies both hashes and prints JSON without modifying the mesh.
It groups added vertices by role. Shared anchors count once as anchors.
Each optical center casts at most one vote per vertex. A match must be within
the larger of two voxels and 1.2% of projected camera depth. A measured depth
farther away is a free-space conflict. A nearer surface may hide the vertex.
Both occlusions and missing depths abstain. The default confidence floor is
0.1. Use `--min-confidence` to match a different fusion setting.

| Field | Count of vertices in the group |
| --- | --- |
| `at_least_two` | At least two centers agree. |
| `no_votes` | No agreement and no free-space conflict. |
| `more_conflicts` | More centers disagree than agree. |
| `strong_conflicts` | At least three more centers disagree than agree. |

Counts can overlap. For example, two matches and five conflicts count in
three rows. Inspect conflicts even when the projected hole disappears.
The stereo label describes the fit to the matching cost volume. It does
not guarantee agreement with the original depth maps.

`--exclude-used` removes the centers of the reference and every stereo
pair in **any accepted increment**, including other rotations at those
centers. Use the same COLMAP model and image names as during completion.
Pair indices refer to the sorted frame list. The report gives the number
of eligible maps, excluded maps and distinct eligible viewpoints. With no
added vertices, no maps are scanned. With additions but no eligible maps,
the command reports an error. Remaining depth maps can still share photos
and calibration with the reconstruction. An independent accuracy test
requires a separate capture or ground truth.

For a coverage comparison, fix the camera resolution, masks and evaluation
region before running recovery. For each view, report the number of
eligible rays and the fraction hitting any triangle separately for the
original and final exported meshes. Include regressions and identify
excluded regions. This measures projected coverage. Nearby training views
can repeatedly sample the same surface and a hit can have the wrong depth.
Test withheld intact regions, inspect novel viewpoints and compare depth
on common rays, especially at occlusion boundaries.

Higher `--planes` increases depth sampling density. Larger `--window` can
stabilize weak detail but mix different surfaces across a sharp boundary.
The score, peak and support volumes use six bytes per depth plane per pixel
of the candidate bounding box, in addition to source and working buffers.
Reduce `--max-side` first on memory-constrained machines. Unobserved backs
of objects, deep occlusions and reflective surfaces can remain open.
