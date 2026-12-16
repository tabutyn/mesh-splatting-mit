# Estimate the light already in a photographed mesh

An outdoor texture contains both surface color and the light that fell on
it during capture. Applying a second sun directly to that texture can make
a cliff look shaded from two directions. This estimator attenuates the
part of the original brightness variation that a fitted lighting model
explains. It stores an inverse gain alongside the normal and visible sky
fraction at each indexed vertex. The photo charts, mesh topology and
refinement payloads stay intact.

The result is an **estimate of relative shading**. A single survey cannot
uniquely separate reflectance, sunlight, skylight, camera response,
vegetation, wet surfaces and shadows. Expect residual shadows, particularly
under trees, in occluded areas and within the footprint of one triangle.
The scalar gain preserves RGB ratios in linear light up to clipping.
A separate, optional correction can attenuate a measured shadow tint.
Neither step can reconstruct blown highlights or recover detail that
was never photographed.

## Build a light field from a mesh

Start with a textured MVM1 or MVM2 in a Y-up frame, with outward-facing
triangles. This command needs only the mesh. It estimates smooth normals,
traces sky visibility, reads the mean linear RGB of each photo chart and
fits the source lighting.

```sh
python -m meshsplat.relight scene.mvm --out runs/light/scene.mvl
```

The installed command is `meshsplat-relight`. The default backend is
`cpu`. For large meshes, install the CPU accelerator from the repository
root with `python -m pip install ".[cpu]"`, use the [CUDA backend](cuda.md)
or provide cached visibility. With Numba installed, the CPU path switches
to parallel bounding volume hierarchy traversal when vertices × triangles
× directions exceeds two million. Allow time for compilation on first use.

Without the CPU extra, the NumPy reference checks rays directly against
triangles. Its work scales with that same product. On one Windows
desktop the reference took about 0.04 s on 64 vertices and 98 triangles,
then 0.63 s on 256 vertices and 450 triangles. These are median times
for three in-process runs on flat grids using 64 directions, excluding
Python startup.

```sh
meshsplat-relight scene.mvm --out runs/light/scene.mvl --backend cuda \
    --samples 64 --save-sky runs/light/sky.npz --report runs/light/fit.json \
    --preview preview.mvm --preview-out runs/light/preview.mvl
```

The optional preview must share the full mesh's coordinate system. The
command computes its own normals and sky, then transfers gains from the
full mesh so switching levels preserves brightness. Use `--preview-sky`
to supply an existing visibility cache for the preview.

### Outputs

- `scene.mvl` contains four bytes per indexed vertex before compression.
  The first two encode the octahedral normal. The third is inverse
  shading, with 96 for unity and 80 steps per stop. Codes 16 through
  216 represent 0.5× through approximately 2.83×. The last is sky
  irradiance scaled by 255.
- `scene.mvl.json` contains `format`, `baseSha256`, `vertices`, `bytes`,
  `sha256`, `url` and `profile`. The URL defaults to the encoded filename,
  relative to the descriptor. Use `--url` or `--preview-url` to override
  it. Verify both the file hash and the corresponding mesh hash before
  use. Each preview has its own descriptor and binding.
- The optional `--report` file contains the fit parameters and held-out
  errors. This separate file can contain capture group information.

The profile gives the pooled `ambient`, `sky`, `direct`, `cast` and
`reference` values from the model below. It expresses the fitted light
direction as `azimuth` clockwise from north and `elevation` above the
horizon, both in degrees. For the viewer, elevation is at least 2° and
reference is in [0.2, 1]. If the pooled fit lacks support, the command
sets all gain bytes to 96, uses the renderer's default light and marks
the descriptor and report with `"profileSource": "fallback"`. The viewer's
default sun position is a display choice with no measurement behind it.
The optional `gainChroma` and `skyChroma` profile entries require a
separate test for color shifts, described below.

### Reuse a sky measurement

Run again with `--sky runs/light/sky.npz` in place of `--save-sky` to
skip tracing. The command verifies the exact MVM digest. Use this layout
to supply your own cache.

```python
from pathlib import Path
import numpy as np
from meshsplat.lod import read_base
from meshsplat.sky import sky_field

base = read_base("scene.mvm")
field = sky_field(base.vertices, base.faces, samples=64, backend="cuda")
Path("runs/light").mkdir(parents=True, exist_ok=True)
np.savez("runs/light/sky.npz", source=base.sha256, normals=field.normals,
         sky=field.sky, dirs=field.dirs, visibility=field.visibility)
```

The arrays follow decoded vertex order. `normals` is an N × 3 array of
unit vectors, `sky` contains N values in [0, 1] and `dirs` holds S × 3
unit ray directions. The uint8 `visibility` table has N × ceil(S / 8)
bytes with the first ray in the least significant bit. A set bit means
the ray reached the sky. Sky irradiance is the visible cosine-weighted
fraction of an open horizontal sky. A vertical face in free space sees
about half as much sky as a horizontal, upward-facing surface. The
calibration runs on the CPU once the visibility field is available.

For a reproducible rerun, retain the base and preview files, the sky
tables for each, the optional photographic inputs and the command-line
arguments. Include the exact sun rays in the full table when using
`--sun`. For example, with both tables and the arrays described below,
the following command performs the fit without regenerating those rays.

```sh
python -m meshsplat.relight scene.mvm --backend cpu \
    --sky sky-with-sun.npz --groups groups.npy --pairs pairs.npz --sun sun.json \
    --out runs/replay/scene.mvl --report runs/replay/fit.json \
    --preview preview.mvm --preview-sky preview-sky.npz --preview-out runs/replay/preview.mvl
```

For byte-level comparisons, use the same Python and library versions,
numerical backend and thread settings. Rounding can change in the
nonlinear fit or during WebP decoding across different installations.

## Separate capture conditions

Group images taken under similar light. A flight or a short time window
can be a useful starting point. Use coarser groups if the camera changes
often but the lighting stays stable. Assign each base face the group of
its principal source image. Use `-1` where the source is unknown. The
integer array for `--groups` must follow the MVM face order.

With a [photo fitter](photos.md) cache, supply one nonnegative integer
group ID per camera in the calibrated frame order returned by
`meshsplat.colmap.read_scene`. The photo cache must use the same base
mesh. A source chart blended across several flights only has an
approximate group assignment.

```sh
meshsplat-relight scene.mvm --sky runs/light/sky.npz --out runs/light/survey.mvl \
    --photos runs/photos --camera-groups camera-groups.npy --report runs/light/fit.json
```

The command maps the selected cameras in `sources.npz` to groups.
If check views are available, it samples up to 160,000 cross-group
pairs from `charts.npy` and `checks.npy` and compares them at matching
positions on the check chart. At least 9 of the 21 taps must be valid
in both views. A fit without check views cannot run this cross-view test.
Use `--groups groups.npy` and optionally `--pairs pairs.npz` instead of
the two photo-cache options to provide the observations directly.

For an independent test of lighting changes, collect matched luminances
from the same face in different cameras. Average corresponding valid
samples in **linear** light, excluding occluded and saturated taps. Use
the same color response in both cameras. For example, divide calibrated
sRGB samples by 255, apply the inverse sRGB transfer function, and use
`0.2126 R + 0.7152 G + 0.0722 B`. Supply the following arrays to
`CapturePairs` or save them in an NPZ file for `--pairs`.

| Array | Shape | Meaning |
| --- | --- | --- |
| `faces` | N | Zero-based face indices |
| `cameras` | N × 2 | Two distinct nonnegative camera IDs |
| `groups` | N × 2 | Capture group for each camera |
| `luminance` | N × 2 | Matched linear luminance in [0, 1] |

The estimator tests how much of the difference between group models
repeats on the same physical surface. It accounts for a constant log
exposure offset per camera pair, estimated from training cells only.
Nine weights from zero through one mix the pooled and group-specific log
corrections. The estimator minimizes tuning loss plus one standard error
of the difference from the pooled model, clustering by camera pair. It
interpolates an interior minimum between adjacent weights and re-estimates
the training exposure offsets there. This reduces sensitivity to slight
changes in the visibility measurements. Insufficient paired support
selects the pooled fit when this check is requested.

### Known sun positions

In an east/up/south frame, `sun_direction(latitude, longitude, when)`
returns a unit vector pointing toward the sun. Supply degrees east and a
timezone-aware datetime. Verify camera clocks and the UTC offset in
effect at capture. An EXIF wall-clock stamp alone does not establish an
instant. The function uses the
[NOAA fractional-year equations](https://gml.noaa.gov/grad/solcalc/solareqns.PDF)
without atmospheric refraction. Exclude below-horizon directions.

For a short, consistently timed group, normalize the mean of its source
directions. Use a JSON object mapping group IDs to these three-component
vectors for `--sun`. This fixes the direction used for cast visibility.
The broad diffuse and directional brightness response still comes from
the images, since cloud cover and bounced light can change this response.
The closest three measured rays are interpolated in direction space. An
exact ray takes precedence. The command automatically traces missing
sun directions even if you supply a sky cache. Use `--backend cuda` on
large scenes. The extra directions are included in `--save-sky`. They
leave the uniform hemisphere integral unchanged.

```sh
meshsplat-relight scene.mvm --sky runs/light/sky.npz --backend cuda \
    --groups groups.npy --pairs pairs.npz --sun sun.json --out runs/light/survey.mvl
```

For a mesh with one capture group and no labels, the group ID is zero.
For example, `{"0": [0.0, 0.8, 0.6]}` describes a sun in the south.

### Raw gain only

For offline experiments, `python -m meshsplat.illumination scene.mvm
--out gain.bin` writes one raw gain byte per vertex and a `gain.json`
report. This lower-level command accepts the explicit `--groups`,
`--pairs`, `--sky` and `--sun` inputs. It performs no ray tracing.
Without a sky table it assumes an unobstructed hemisphere. To supply
a known sun direction here, include visibility measurements for it.

## Interpreting the fit

The estimator samples nearby faces with similar chromaticity and distinct
orientations within a capture group. It discards degenerate, poorly
oriented, very dark and near-saturated examples. Spatial cells keep the
training, tuning and evaluation sets disjoint. It fits relative
irradiance to log luminance differences with a robust loss. In a pair of
patches with the same reflectance and exposure, those factors cancel.
Differences in material can still bias the fit.

For unit normal `N`, fitted direction `L`, sky irradiance `S` and visible
fraction `V` toward the cast source, the model is

```text
I = ambient + sky * S + direct * max(dot(N, L), 0) * (1 - cast * (1 - V))
gain = (reference / I) ^ strength
```

The coefficients `ambient`, `sky` and `direct` sum to one. A separate
`shadow_direction` can supply the ray for `V`. The reference is the
median fitted irradiance over training samples. The tuning fold limits
the correction strength when lighting explains little of the variation.
It also rejects a brightness change that could plausibly arise from
noise in a few neighborhoods. It compares the mean reduction in loss
with the larger of two standard errors, one per pair and one clustered
by spatial cell. The cutoff uses a one-sided 95% Student quantile as a
screening heuristic. This is not a formal confidence interval. When
visibility is constant across lit samples, the estimated cast fraction
is zero because the data cannot distinguish it from direct brightness.
The fit limits highlight amplification and averages log gains at shared
vertices. Only the change due to differing source groups is blended over
the two rings near a group boundary. Normals and sky visibility limit
that blending across sharp surface changes.

The reported `validation` compares local log-luminance residuals before
and after applying quantized gains. `originalMAE` and `correctedMAE`
are in natural-log units. `original` and `corrected` average the robust
loss `sqrt(0.27² + error²) - 0.27`. The optional `crossView` comparison
tests differences between capture models separately. Always examine the
pair counts and both tests. Similar materials can have different albedos.
Neither measure is absolute reflectance or ground-truth lighting error.

### Color in cast shadows

The command checks for a repeatable relationship between shadow and
color. Pass `--no-chroma` for a scalar-only fit. When calling
`meshsplat.illumination.calibrate` directly, pass `chroma=True` to enable
this check. It never changes the four vertex bytes.

The fit compares log₂ red/green and blue/green ratios between training
patches. Six iterations of robust weighted least squares estimate the
adjustment that cancels those differences, using the quantized log gain
and sky fraction as predictors. The model downweights very dark or
saturated observations. The report's `chroma.tuning` section checks two
sets of neighboring surfaces in separate cells from the training data.

- The `surface` pairs have different orientations and similar colors.
- The `cast` pairs have closely aligned normals and substantial direct
  incidence, but their measured sun visibility differs by more than 0.65.

Both sets must have at least 128 comparisons and a reduction in robust
log-color error that clears the spatial uncertainty check above. The
loss is `sqrt(0.12² + errorRG² + errorBG²) - 0.12`. If both tests pass,
the descriptor includes two pairs of coefficients and the report gives
`chroma.validation` scores on the remaining cells. Otherwise the
descriptor omits both coefficients. A single global model can miss
localized reflections and colored light from nearby surfaces.

## Rendering

Interpolate normalized gain and sky bytes over the original face. Refined
corners inherit those attributes by their parent barycentric coordinates.
Each optional profile coefficient pair contains the red/green and
blue/green adjustments, in that order, bounded to ±0.25. Use two zeros
for each absent pair. This full-strength example corrects chromaticity
at fixed linear luminance before evaluating the scalar lighting.

```glsl
float stops = (gainAttribute * 255.0 - 96.0) / 80.0;
vec3 luma = vec3(0.2126, 0.7152, 0.0722);
float y = dot(baseLinearRGB, luma);
vec2 shift = gainChroma * clamp(stops, -0.8, 0.8) + skyChroma * (skyAttribute - 0.7);
shift = clamp(shift, vec2(-0.16), vec2(0.16)) *
        smoothstep(0.001, 0.006, y) * (1.0 - smoothstep(0.65, 0.90, y));
vec3 balanced = baseLinearRGB * exp2(vec3(shift.x, 0.0, shift.y));
balanced *= y / max(dot(balanced, luma), 1.e-8);
vec3 relit = balanced * exp2(stops) * targetIrradiance;
```

Set `targetIrradiance` to one for a neutral view, or divide a new
illumination model by a representative reference level. Use a smooth
highlight roll-off before display. To recover the original photograph,
bypass the color correction, inverse gain and new lighting. The Python
function `compensate_chroma` implements the color step alone and supports
a strength in [0, 1].

For an independently simplified preview, call `transfer_gain` with
both meshes in the same frame. It interpolates nearby log gains with
orientation and distance weights and falls back to unity away from the
source surface. `vertex_frames` provides suitable target length scales.
Verify preview-to-full agreement and check both sides of thin features.

The [WebGL2 example](browser-lighting.md) shows how the browser adapter
combines this estimate with the fitted sun, shares it across streamed
detail and attenuates highlights. Near the fitted direction the adapter
also retains part of the photographed shading as a second observation.
