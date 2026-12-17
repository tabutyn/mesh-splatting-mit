# Reconstruct a complete camera set

Use an undistorted COLMAP scene with `images/`, optional `masks/`, and
`sparse/0/` containing camera intrinsics and image poses. See the
[scene layout](../README.md#fit-your-own-scene). All camera poses and any
sparse points must share one world frame. Each nonzero mask pixel is valid.
Use overlapping views taken from distinct camera centers.

## Run

Install `.[multiview]` for CPU or `.[multiview,cuda]` for GPU stereo,
projection and directional fitting. Use a new output directory at each
stage. This example assumes a camera solve in meters and a scene where a
10 cm voxel makes sense. Choose the pitch for your own calibration.

```sh
meshsplat-depth data/scene --out runs/depths --backend cuda --max-side 576 --planes 160 --supports 4
meshsplat-fuse data/scene runs/depths --out runs/fused --voxel-size 0.10 --min-views 3
meshsplat-bake data/scene runs/fused/mesh.npz --out runs/textured --backend cuda
meshsplat survey data/scene runs/fused/mesh.npz --out runs/directional --max-samples 8000000
```

For CPU reconstruction, omit both `--backend cuda` flags and stop after
the photo bake. The last command fits the optional directional model on
CUDA. The photo bake and directional fit both consume the same fused mesh.

If you have calibrated photos without a sparse point cloud, provide the
nearest and farthest depths to search along each camera's optical axis.
For example, for a subject between 2 and 10 scene units away, use
`meshsplat-depth data/scene --out runs/depths --depth-range 2 10`.
This interval applies to every reference view and overrides sparse points.
The fusion and texturing commands remain the same.

## How it works

1. **View selection.** Every photo becomes a reference. By default, project
   sparse points into its frustum and expand the 1st–99th percentile range
   of positive camera depths. With an explicit depth range, sample the
   frustum at several depths to estimate overlap. Both paths rank nearby
   cameras by shared projections, lateral baseline, distance and viewing
   direction. Neither requires feature tracks.
2. **Stereo.** For each inverse-depth plane, warp support pixels into the
   reference view. Compare 5×5 luminance patches with masked, zero-mean
   normalized cross-correlation and a bounded mean-intensity penalty.
   Combine the two lowest costs when available. Refine the winning depth
   with a local parabola. Weak texture and ambiguous winners reduce
   confidence. Save one named camera-Z map and confidence array per view.
3. **Consistency.** Reject isolated matches, reproject into the neighboring
   depth maps, and check both depth agreement and the round trip back to
   the reference pixel. The reference counts toward `--min-views`. With a
   value of 3 the sample needs agreement from two distinct other cameras.
4. **Surface extraction.** Backproject verified samples into 3D. Estimate
   camera-facing tangent planes and aggregate observations per camera per
   voxel. At grazing angles, check whether inverse depths change linearly
   along the image rays before accepting a large depth gradient. This
   preserves oblique surfaces. In overlapping blocks, compute a weighted
   signed-distance field, extract its supported zero crossings with marching
   cubes and join block boundaries. Remove components smaller than
   `--min-component` triangles.
   There is no preferred up axis. Vertical walls and multiple surfaces on
   the same line can survive when the photos support them.
5. **Appearance.** [Bake the original photos](baking.md) onto triangle
   charts with depth-tested visibility. The separate CUDA survey fit uses
   the same photographs to learn first-order directional coefficients and
   optional per-face RGB corrections. Both stages stream the full-size
   inputs by default.

## Choosing detail and checking coverage

- A starting pitch is two to four projected pixels on the surface. For
  front-facing regions, one pixel spans approximately `depth / focal_length`
  in camera-world units, using focal length in pixels **after resizing**.
  For a normalized scene, divide the desired physical pitch by the number
  of meters per world unit. Reducing pitch by half can quadruple triangle
  count. Very small voxels can open gaps between noisy depth observations.
- Increase `--planes` for wide depth intervals and `--max-side` for tiny
  features. Cost grows with pixels × planes × supports. Increase
  `--min-views` or `--min-confidence` to suppress outliers at the cost of
  coverage. Set `--supports` to at least `--min-views` minus one.
- `depths.json` records camera names, selected neighbors, ranges and valid
  pixel counts. `fusion.json` records consistent samples per camera and the
  final triangle count. `bake.json` separates photo-supported and multiply
  observed atlas texels. Fallback colors come from fused observations.
  `directional/metrics.json` lists each camera's selected pixel count.
- The outputs include all registered cameras by default. Check contributing
  counts separately. Reflective water, vegetation, weak overlap, changing
  illumination and inaccurate camera poses can cause gaps, duplicate sheets
  or streaks. The method leaves unobserved regions open. Training-view
  agreement alone cannot establish geometric accuracy.
- Depth files use about eight bytes per pixel plus metadata. Fusion uses
  temporary disk blocks under the output directory and retains the extracted
  surface for final assembly. Use `--workers 1` to reduce simultaneous CPU
  work on memory-constrained hosts. See [GPU limits](cuda.md) for the appearance
  solver. Keep the calibrated mesh in its original coordinates for fitting.
  Scale and translate only the final portable export.
