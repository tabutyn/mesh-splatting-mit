# Photometric detail on a subdivided mesh

`meshsplat.detail.PhotoDetail` estimates the signed distance from an edge's
linear midpoint to a locally measured surface. The caller supplies the
endpoints and a unit normal. The return values are one displacement and one
Boolean support flag per edge. If the evidence is inconclusive, the distance
is exactly zero and support is false.

The provider consumes calibrated pinhole photographs, foreground masks when
enabled, and the camera-Z archives from [multiview stereo](multiview.md).
No gravity direction or particular surface orientation is assumed.
See [progressive geometry](lod.md) to encode or verify two detail levels.

## Python API

```python
from meshsplat.detail import PhotoDetail

with PhotoDetail.from_scene(
    scene, depths, scale=scale, offset=offset, backend="cuda",
    cache=private_scratch, camera_budget=320 << 20, max_views=7,
) as detail:
    # endpoints has shape [N, 2, 3]. normals has shape [N, 3].
    delta, support = detail(1, endpoints, normals)
    midpoints = endpoints.mean(axis=1) + normals * delta[:, None]
    report = detail.stats()
    candidates = detail.cameras(midpoints, normals)
    image_names = detail.names
```

The default transform is the identity. For a metric export, pass the
positive uniform scale and translation used by the base mesh. Specifically,
`point_out = point_colmap * scale + offset`. Supply decoded endpoints in
output coordinates. The displacement is in the same units. Normals should
face the observed side.

Set `photo_root` to an alternate directory containing `images/` and
corresponding `masks/` with exactly the calibrated names, framing and
undistortion. Intrinsics scale independently along each pixel axis to
account for rounding. An aspect ratio check catches a changed image shape,
but cannot detect a crop that preserves aspect ratio. The original
calibration and depth archives still supply the poses and visibility.

At each level, submit each shared edge once. Use the endpoints decoded from
the preceding level, including quantization. Reversing the two endpoint
indices gives the same estimate. Optional `ids` has shape `[N,2]` and does
not affect the geometric result. The provider operates on individual edges.
The topology encoder must separately check for inverted or collapsed child
triangles.

## Measurement

1. Test camera frusta, masks, facing direction and agreement with the
   existing stereo depth within 2% of camera Z. By default the coarse depth
   must have confidence at least 0.10. Rank primary cameras by squared
   incidence cosine times projected pixel density. Choose angularly diverse
   supports to avoid counting repeated poses.
2. Require an edge scale of at least two image pixels at the selected
   primary depth. The primary and at least two distinct support cameras must
   see the candidate. For each endpoint and the midpoint, project a
   13-sample tangent patch along fixed primary rays. Use 1.5 primary pixel
   footprints between samples and a Gaussian prefilter of radius 0.8 pixels
   to suppress aliasing. Sweep nine parallel planes across ±0.72 edge
   lengths, then refine the maximum on a grid three times finer.
3. Compare the projected patches by zero-mean normalized cross-correlation.
   Reject masked taps, weak contrast, peaks at the search limit, flat
   responses, and ambiguous repeated matches. For each of the three
   positions, require a majority of at least two valid baseline estimates
   within 0.11 edge lengths of their median. At least one support camera must
   agree at all three positions.
4. Subtract the average of the two endpoint estimates from the midpoint
   estimate. This cancels a shared first-order registration offset or
   slope. Reject corrections above 0.24 edge lengths or with estimated
   standard error above 0.075 edge lengths. A supported estimate smaller
   than 0.025 edge lengths or 1.5 estimated standard errors is recorded as a
   measured zero. For larger offsets, multiply the correction by
   `delta² / (delta² + noise²)`, using that threshold for `noise`.
   These thresholds are conservative heuristics. Views share
   a reference, so the estimated standard error is a consistency test and
   does not establish independent survey accuracy.

## Trying extra cameras

The default uses one pass with up to seven cameras, including the primary.
Set `max_views=7, fallback_views=13` to allow a second pass with up to six
additional supports. The fallback count is the **total**, and must exceed
the initial count. The CPU and CUDA matchers rank angularly distinct views
once. An eligible edge that lacks consensus and has unused cameras keeps
its primary and tests only the remaining baselines. Each baseline contributes
once to the combined consensus. A supported result from the first pass is
final, including a measured zero. Unresolved edges stay at the midpoint.

If measurements recovered on the second pass are less reliable, set
`fallback_weight` in `(0, 1]` to reduce their influence. The default is
`1`. For example, `fallback_weight=0.5` applies half the recovered offset
after the usual uncertainty weighting. It leaves the support decision and
the initial measurements unchanged. Select the weight on held-out views
when the scene has enough independent coverage.

With expansion enabled, each level of `stats()` has a `fallback` breakdown.
`edges` counts retries, `additional_baselines` counts extra camera pairs
tested, and `supported` and `moved` count newly recovered measurements and
nonzero offsets. The main totals already include these measurements. All
baselines for an edge share one primary and can have correlated errors.
For a new capture, validate on spatially dispersed patches with disjoint
camera groups before enabling expansion. Compare new measurements against
the linear midpoint using held-out estimates. More observations can
increase storage and processing time without improving agreement.

## Coverage and validation

`stats()` reports counts for each subdivision level. The categories
`visibility`, `resolution`, `ambiguous`, `disagreement` and `supported` sum
to `edges`. The first four count the `inferred` linear midpoints. The
`moved` count excludes measured zeros. Quantization and the encoder's
orientation checks can further reduce the number of displacements in a
delivered asset. Report both the triangle count and the measured fraction.
Greater tessellation alone does not establish additional surveyed detail.

`cameras(points, normals)` returns an integer array of shape `[N,3]`
containing primary and two support indices into `names`. Missing entries
are `-1`. This ranking is useful for texture selection. When projecting
color onto the final mesh, also check fine occlusions against a rendered
depth buffer. A coarse stereo pixel can straddle a silhouette.

Tests use ray-traced curved and flat surfaces, correlated sensor noise,
outlier views, repeated camera centers, masked and occluded areas, and
identical CUDA results under different cache budgets. Real imagery can
contain moving vegetation, changing light, glare, or registration errors.
Cross-check additional views when assessing a new capture.

## Resource use

The CPU backend is the default. Passing `cache` places temporary decoded
luma and depth arrays in that directory. Leave enough free disk space for
one byte per photo pixel plus four bytes per source depth pixel. The
context manager closes the mappings and removes its own temporary files.
Without a cache, the CPU holds the arrays in memory.

CUDA loads views as needed and limits the resident camera buffers to
`camera_budget` bytes. The default is 320 MiB. Driver context, mesh data and
temporary working arrays are separate. A small cache can require several
passes over the same cameras. The selection still tests every candidate.
Expanding the camera shortlist reduces the edge batch size to limit temporary
storage. It leaves the camera cache budget unchanged.
Using disk-backed scratch avoids decoding images repeatedly after eviction.
For best reuse, submit spatially adjacent patches in sequence. A photo size
limit can reduce memory at the expense of recoverable detail.
