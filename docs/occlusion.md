# Detect false foreground surfaces

A reconstructed face can sit in front of the photographed surface and
hide accurate geometry behind it. The optional occlusion filter tests
what becomes visible if that face is hidden. It writes a small, reversible
visibility mask for **one encoded base**. All positions, triangle indices,
refinement codes, photographs and camera poses remain unchanged.

## Build and compare masks

Use the calibrated COLMAP scene, [stereo depth directory](multiview.md)
and encoded MVM1 or MVM2 base. Install the CPU extra with
`python -m pip install ".[cpu]"` for large scenes. The default backend
uses Numba when available. The Python reference runs the same raster loop
and is useful for small fixtures.

```sh
meshsplat-occlusion mesh.mvm scene depths visibility \
  --scale 1 --offset 0 0 0 --preserve-matches --compare-coverage
```

Use the scale and offset from the corresponding bake. The transform is
`base_xyz = calibrated_xyz * scale + offset`. The voxel size defaults to
`../fused/fusion.json` relative to the depth directory. Set
`--voxel-size` explicitly for another layout. Depth values are camera Z
in the same units as the calibrated poses and voxel size. The encoded
coordinates can use different units. The output directory must be empty
or new. The same command is available as `python -m meshsplat.occlusion`.

The command above produces two alternatives, each with its own audit.

* `visibility/occlusion.json` uses `--preserve-matches`. A previously
  matched reliable depth ray must still match after filtering.
* `visibility/coverage/occlusion.json` additionally uses
  `--preserve-coverage`. No previously covered, mask-valid pixel may
  become empty, including pixels with unreliable or missing stereo.
  To produce only this choice, replace `--compare-coverage` with
  `--preserve-coverage`. Comparing both choices shares the first two
  passes and runs the final audit separately for each one.

Without either preservation flag the loss and replacement limits below
still apply. Use the per-camera reports to choose a policy. A conservative
mask can leave a false foreground where other views would expose holes.
Run the filter independently for preview and full bases.

The depth directory contains one NPZ per calibrated reference image with
`name`, `depth` and `confidence`. If `depths.json` is present the set of
names must match. Each name must occur exactly once and resolve to a
calibrated camera. Existing image masks in `scene/masks` are sampled by
nearest neighbor on the stereo grid. Without a mask directory all rays
are eligible. No images are decoded apart from these optional masks.

### Look behind more than one false surface

Use multiple passes only when the renderer can provide the
[stencil fallback](#stencil-fallback-for-uncovered-pixels).

```sh
meshsplat-occlusion mesh.mvm scene depths visibility-stencil \
  --scale 1 --offset 0 0 0 --stencil-layers 3
```

`--stencil-layers` accepts 1 to 8. The default of 1 keeps the ordinary
MVO1 behavior. A larger value writes MVO2, implies `--preserve-matches`
and counts the original pass toward the limit. It cannot be combined
with `--preserve-coverage` or `--compare-coverage`, which test static
removal. In Python pass `stencil_layers=3` to `visibility_mask`.

## What the filter checks

The CPU rasterizer uses the actual quantized base positions. It tests
both sides of triangles with perspective-correct depth at pixel centers.
Unobserved pixels never provide evidence against a face.

1. **Identify disputed faces.** A depth must be positive, inside the mask
   and have confidence at least 0.4. Exclude the outermost pixel border.
   At least three of its four axial neighbors must also have positive,
   mask-valid depth and confidence at least 0.4, within the larger of
   0.75 voxels and 0.5% of the central depth. The threshold for agreement
   with the mesh is the larger of two voxels and 1.2% of the observed
   depth. A mesh hit closer than this interval contradicts the free space
   leading up to the stereo observation. A farther hit might simply be
   occluded. A view votes only on a strict majority of reliable rays
   hitting the face. Flag a face after at least three distinct free-space
   votes and at least twice as many free-space votes as agreements.
2. **Check the replacement.** Temporarily remove all flagged faces in
   the depth buffer. Count a restoration when a ray that contradicted
   free space now matches the observed depth. Count a loss when an old
   match becomes unmatched or empty. At least three distinct viewpoints
   must have a strict majority of restored rays, with at least three
   times as many restoration votes as majority-loss votes. The angular
   spread of those restoring camera directions must reach one degree,
   measured by the arccosine of the length of their mean unit vector
   from the face centroid. Require at least five restored rays per lost
   match and ten per new reliable hole. A prior reliable match must
   never turn into a hole. The two preservation flags tighten these
   limits. Only faces that pass all applicable tests can be hidden.
3. **Audit the actual choice.** Return all unconfirmed faces to the
   scene. They may occlude some proposed replacements. Rasterize again
   and count gains, losses, conflicts and new holes. The command rejects
   an output if a requested preservation guarantee fails.

Optical centers are grouped to a millionth of a voxel. Repeated images
from one center contribute at most one vote for each face. For these
images, a match takes precedence over a free-space vote, and a
majority-loss vote overrides a majority-restoration vote. The trial ray
counters use each center's maximum per category. Final audit totals
count all camera images individually.

### How the stencil passes work

The first pass is exactly the MVO1 `--preserve-matches` decision. Each
additional pass repeats the same voting and replacement tests on the
remaining faces. A newly exposed surface can now accumulate its own
contradictions. Previously excluded faces keep their original IDs
and remain excluded from the main draw.

Where no retained triangle covers a pixel, the closest excluded fragment
restores the original depth. The replacement and audit passes include
this fallback. An empty retained pixel can therefore preserve its old
match, but it cannot supply a new replacement vote for a disputed hit.
The final audit checks **every previously matching reliable ray**, including
matches gained in earlier passes. If another triangle blocks a proposed
replacement, the filter reinstates the affected matching faces and
audits again. After seven partial retries it can discard the entire
proposed layer. No change ends the search early. Each extra pass costs
additional depth renders and another audit.

## Apply the mask

```json
{
  "format": "MVO1",
  "baseSha256": "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
  "baseTriangles": 210,
  "hidden": [0, 27, 158]
}
```

Use a trusted source for the mask bytes or verify their digest against
a trusted manifest. The base digest binds face IDs to the exact file.
It cannot authenticate a mask by itself. Check the format, full SHA-256
of the base and its global triangle count. Require strictly increasing
integer IDs in `[0, baseTriangles)`. An empty array is valid. Ignore a
missing, stale or invalid mask and retain the unfiltered model.

The IDs are **zero-based and global**, in decoded base order before
index filtering or chart expansion. For a page-local face ID add the
sum of all preceding pages' triangle counts. Hide the same faces in all
draws, including their refinement descendants, shadow and picking passes.
Keep the mapping to the original parent face throughout transitions.
Filtering the base index alone lets a hidden face reappear when a child
patch streams in. Leave surface and atlas numbering intact.

An MVO2 mask has two additional required fields. `stencilLayers` counts
the actual passes (2 to 8), including the final pass if it made no
further change.

```json
{
  "format": "MVO2",
  "baseSha256": "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
  "baseTriangles": 210,
  "requiresStencil": true,
  "stencilLayers": 3,
  "hidden": [0, 27, 85, 158]
}
```

### Stencil fallback for uncovered pixels

The [WebGL2 helpers](../web/multiview-visibility.mjs) can use the
excluded faces to cover gaps only where no retained surface is visible.
This is optional for MVO1. Its audit measures static removal before
fallback. **MVO2 requires a working fallback.** Call
`visibilityPages(spec, base, pages, {stencil: true})` only if the caller
provides a cleared stencil attachment, marks coverage for all retained
geometry and draws the sparse fallback. The flag asserts those conditions.
It does not configure them. With no stencil support, keep the unfiltered
base or load a separate trusted MVO1 mask. Ordinary MVO1 calls to
`visibilityPages(spec, base, pages)` still work.

* Split the validated mask by page with `visibilityPages`. On each
  affected page, call `fallbackFaces(mask, positions, uv)` **before**
  `baseDrawIndex(mask, positions)`. The latter flattens rejected
  triples in the expanded shadow-caster copy. Keep the original indexed
  topology intact for decoding. Apply `patchDrawIndex` after every
  refinement decode.
* For the fallback, use the sparse normalized positions and UVs with
  the original page's atlas and texture transform. Leave atlas ownership
  with that page. With [lighting](illumination.md), supply the sparse UV
  attribute as `mvlChartUv` and use the owning page's attribute lighting
  path. A sparse vertex's draw index no longer addresses the original
  lighting field.
* Reserve one bit in a depth-and-stencil target. Clear it before the
  scene pass. Call `coverageStencil(THREE, material)` on every retained
  opaque page and child material. Draw them first. Then draw the sparse
  meshes with `coverageStencil(THREE, spareMaterial, true)` in the same
  render group at a higher render order, with depth tests and depth
  writes enabled. Depth resolves overlap between fallback triangles.
  Keep them out of the shadow-caster pass.
* If a later pass hides the surface behind a known boundary, such as a
  water surface, an optional depth test can release those pixels. Render
  the boundary between the retained and spare meshes in the same opaque
  group, using `coverageBoundary(THREE, dedicatedMaterial)`. This clears
  only the reserved bit where the boundary is closer. It writes neither
  color nor depth. Ordinary depth testing still selects the nearest
  surface for the subsequent composite. This is a viewer choice outside
  the offline ray audit. Validate it with your scene and camera poses.
* Verify a stencil attachment is present in **each** render target
  where the fallback can run. Never draw the spare geometry unconditionally.
  It could cover the corrected surface. If any required target lacks the
  attachment, disable the whole MVO2 mask for that path.

## Read the evidence

`occlusion-audit.json` includes the exact mask SHA-256, base binding,
transform, pitch, decision thresholds, camera count by distinct center,
trial and final triangle counts, and per-image and aggregate ray counts.
Camera indices follow the sorted COLMAP frame order. Counts below are
pixels on the **native stereo grid**, with one ray per pixel per image.

| Field | Interpretation |
| --- | --- |
| `visibleLand` | Mask-valid pixels with an original base hit |
| `reliable` | Those hits with reliable depth evidence |
| `matched`, `afterMatched` | Reliable rays within the depth tolerance before and after filtering |
| `free`, `afterFree` | Reliable rays with a nearer mesh hit violating free space |
| `gained`, `lost` | Originally unmatched rays now matching, and the converse |
| `newHoles` | Originally covered, mask-valid rays now empty |
| `reliableHoles` | New holes with reliable observed depths |
| `lostToHole` | Previously matched rays now empty |

For MVO2, the final totals compare the intact base with the result **after
stencil fallback**. `fallbackLand` and `reliableFallback` count covered rays
restored by the fallback and the reliable subset. `layers[0].rawMaskedTotals`
records the first pass without fallback. Each later layer reports
`gainedFromPrior`, `lostFromPrior` in its totals, and the number of
proposed exclusions withdrawn in `rolledBack`. A face may be nominated
more than once. Inspect `candidateTriangles` per layer and use the final
`hiddenTriangles` for the distinct number suppressed in the main pass.
`settings.requestedStencilLayers` records the original limit.

These checks measure consistency with the input cameras and stereo
estimates. The maps can share capture, calibration and matching errors.
The totals do not measure independent ground truth, complete 3D coverage
or image sharpness. A previously matched ray can come from another face
within the same tolerance. A different viewing position, denser raster
or displaced refinement can still reveal a gap. Inspect close views
and silhouettes before enabling a mask in a viewer.
