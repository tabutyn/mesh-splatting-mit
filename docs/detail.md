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

## Comparing curvature within each camera pair

Pass `paired_curvature=True` or `--paired-curvature` to reuse previously
rejected profiles. Suppose a particular baseline estimates the three
normal depths as (a,m,b), in edge lengths. Its curvature estimate is
`m - (a + b)/2`. Adding a constant or a linear trend to all three samples
leaves this value unchanged. This can recover relief when two cameras
disagree about registration while observing the same bend.

The estimator runs only after the usual search and any additional
baselines. It retains only **complete triples** of successful photometric
matches from a single baseline. A missing endpoint disqualifies the
entire triple. Each camera pair votes once. At least two complete profiles
and a strict majority of all complete profiles must fall within 0.06 edge
lengths of the median curvature. The absolute inlier mean must be at most
0.22 edge lengths. A mean below 0.035 edge lengths or twice its estimated
standard error gives a measured zero. Otherwise the encoder uses half the
mean, so this pass can move a midpoint by at most 11% of its edge length.
All three original correlation tests, masks, visibility and baseline
separation checks still apply. This pass needs no additional image warps.

The `paired_curvature` statistics show the number of unresolved edges
tested, the subset with `two_complete` or more profiles, the subset
`supported` by the consensus, and how many `moved` before encoding.

## Retrying at a finer image scale

If higher-resolution originals are available, pass
`fallback_photo_root=originals` and optionally `fallback_image_size=2560`.
The higher-resolution directory must have the same calibration, framing,
image names and masks. Each effective image dimension must increase.
The matcher retains every accepted result from the first scale, including
zeros. It repeats the full stereo search at the second scale only for
unresolved edges and applies a further factor of 0.5 to newly recovered
offsets. Two resolutions of one image never count as two camera views.
The factor multiplies any gain from a paired or additional-camera pass.

The top-level counts include each edge once. The `higher_resolution`
breakdown counts edges sent to the second scale, newly supported edges
and new nonzero displacements. The `fallback` and `paired_curvature`
breakdowns describe the first reference at the first scale. For equal input
endpoints the second scale cannot change an existing measurement. Changing level one can
change the positions and normals queried at level two, so always measure
level two again on the decoded parent.

## Retrying from a different reference

With `alternate_primary=True` or `--alternate-primary`, an unresolved edge
can try one new reference at the finest configured image scale. A camera
with a good viewing angle can still have a blurred or obstructed patch.
Simply adding more partners to that reference may leave every match
inconclusive.

The retry requires a previous reference and at least four cameras in the
batch's candidate set. At the edge midpoint it excludes the failed reference
at that scale and all directions with a dot product of 0.9975 or greater
against its viewing ray (about 4.05 degrees of separation or less). This
exclusion applies to the new reference and its partners. It also excludes
other images taken from the same optical center. The matcher ranks cameras
again and applies the usual mask, depth, resolution, angular and matching
tests relative to the new reference. Previously accepted edges, including
measured zeros, are final.

The new consensus never pools observations from different reference
images. The two attempts can share some partner images, so their results
are correlated. The encoder halves newly recovered profile offsets after
the normal confidence weighting. When higher-resolution photos are enabled,
their existing factor of 0.5 also applies to these offsets. The same camera
cache is reused. Extra ranking and image warps can increase runtime.

The `alternate_primary` statistics count edges reranked (`edges`), those
passing the new camera and resolution gates (`eligible`), newly supported
profiles (`supported`) and nonzero corrections before encoding (`moved`).
When a second scale is configured these recoveries are also included in
`higher_resolution`. Do not add overlapping counts.

## When endpoints are obscured

The optional [midpoint consensus](midpoint.md) pass can estimate a center
whose endpoint patches fail. Set `midpoint_consensus=True` or
`--midpoint-consensus`. Each reference and scale proposes a correction
separately. Only edges left unresolved by **all** complete-profile searches
can use these proposals. Prefer the finer scale, then the original reference
within that scale. A direct midpoint proposal already includes its own
attenuation and receives no extra scale or reference discount.

In `midpoint_consensus`, `pending` counts all still-unresolved edges before
this decision, including those with too little evidence for a proposal.
`selected` counts accepted proposals and `moved` counts their nonzero
offsets before quantization. These are included once in the main totals.

## Assessing additional measurements

Before selecting these options, reserve a group of cameras, including
their optical-center aliases, before ranking. Compare the new offsets
with independent, unshrunk stereo curvature measurements from the
reserved views on the same parent edges. Report the number with usable
held-out evidence, signed agreement and physical error against a zero
offset. Repeat across spatially separated regions and both levels.
Camera subsets still share the base reconstruction. This comparison tests
reproducibility and cannot establish a ground-truth error for every edge.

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
Each correction moves an existing shared edge midpoint along its normal.
It can restore surface relief on a canopy. It cannot create a disconnected
branch, a new gap in the silhouette or an additional surface layer.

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
When the cameras do not fit together, CUDA saves one visibility byte per
edge and camera in bounded batches of up to 32 MiB. It can then rank all
baselines without repeatedly paging the same images in for each rank.
The two-scale mode splits the total GPU camera budget in proportion to the
storage per view at each resolution. Each scale needs space for at least
three images and their depth maps. On the host both scales have separate
photo and depth arrays. Budget scratch space for both when using `cache`.
Using disk-backed scratch avoids decoding images repeatedly after eviction.
For best reuse, submit spatially adjacent patches in sequence. A photo size
limit can reduce memory at the expense of recoverable detail.
