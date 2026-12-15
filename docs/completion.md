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
but the available stereo cameras see an occluding surface. At least three
different support cameras must show a transition from background to
foreground along a reference ray. A foreground cone supplies an exterior
bound. It does not measure the distance to the hidden surface. Intersections
of these cones cannot recover the shape of a hidden concavity.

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
   surface. Require an interior depth peak on comparable taps and check
   independent pair support near that depth. A visibility change or a
   high score that stays flat across depths is insufficient.
4. Estimate a continuous depth field with a sparse robust least-squares
   solve. Existing intersections constrain the rim. Silhouette votes limit
   excursions into observed free space. Check pair support again at the
   fitted depths. Reject regions without stereo evidence and depths
   contradicted by a majority of the in-frame masks. By default,
   `--max-span` limits interpolation distance from stereo observations in
   reference pixels. With `--silhouettes` it also permits that distance from
   an accepted silhouette constraint, with an overall cap of eight times
   the radius from stereo support. Zero disables interpolation in both modes.
5. Triangulate along short diagonals and reject steep folds, long edges
   and components without both measured points and rim anchors. The new
   boundary intersects the existing surface, but is not topologically
   welded. Exact manifold closure would require remeshing both sides.

The output preserves all original vertices and faces in their original
order, followed by any added portions. The `completion.json` report lists
the reference names, pair indices in sorted COLMAP order, counts of
photo-supported vertices, interpolated vertices and anchors, and reasons
for rejected attempts. The reported maximum distance in pixels is measured
again after triangle filtering. Losing a measured vertex during that step
can increase the distance. A pass with no eligible surface preserves the input.

## Evaluating the result

For a coverage comparison, fix the camera resolution, masks and evaluation
region before running recovery. Count rays intersecting any triangle in
both the original and final exported meshes. Report any excluded regions.
Also test withheld intact regions, inspect novel viewpoints and measure
depth disagreements at occlusion boundaries. A projected area can appear
complete even when its depth is wrong.

Higher `--planes` increases depth sampling density. Larger `--window` can
stabilize weak detail but mix different surfaces across a sharp boundary.
The score, peak and support volumes use six bytes per depth plane per pixel
of the candidate bounding box, in addition to source and working buffers.
Reduce `--max-side` first on memory-constrained machines. Unobserved backs
of objects, deep occlusions and reflective surfaces can remain open.
