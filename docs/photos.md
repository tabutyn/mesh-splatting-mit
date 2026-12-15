# Stream detailed photo textures

The base mesh has a small chart on every triangle. MVD1 can add independent
WebP images for nearby patches while keeping that base atlas available
during travel, network failures and cancellation. The image levels reuse
the coarse triangle positions for chart coordinates even when the geometry
has split into smaller triangles.

## Build

Use the full MVM1 or MVM2 from [baking](baking.md), the corresponding scene,
and a [geometry refinement index](lod.md) built from that exact file. Even
when two bases decode to identical surfaces, the index identifies the
compressed base by its SHA-256 digest.

```sh
meshsplat-photos fit scene.mvm data/scene --out runs/chart-samples \
    --backend cuda --resolution 16 --scale 1 --offset 0 0 0
meshsplat-photos pack scene.mvm runs/detail/manifest.json runs/chart-samples \
    --out runs/stream --coarse 8 --quality 86
meshsplat-photos verify runs/stream/manifest.json
meshsplat-lod verify scene.mvm runs/stream/manifest.json
```

Use the same scale and offset as the geometry encoder. `--photos` optionally
points to another directory with matching `images/` and optional `masks/`.
These must be uncropped, undistorted versions of the same photos, with
identical names and aspect ratios. The calibration resolution can differ.
Do not mix arbitrary photographs that merely have similar dimensions.

With `--backend cuda`, focus scoring evaluates the masked sharpness filter
at candidate centers. The capture pass keeps one image, its mask and
the rasterized depth buffer on the device while sampling both the primary
and check charts. Individual bilinear taps still need valid foreground
and compatible depth. The CPU backend uses the same visibility and
rounding rules and requires no CUDA installation.

## Source selection

The first pass tests foreground masks, visible pixel count, face orientation,
camera border distance, projected area and local sharpness. Neighboring
faces vote for common, similarly scored photos to reduce seams. This
preference never introduces a camera that could not see the face.
The default fit ranks six sources per face and selects a second view for
checking detail when one is available. A check view must have at least
35% of the best score and span 5 to 35 degrees with the chosen source.
This rules out near-identical frames and highly oblique comparisons.

The second pass projects a dense triangular sample lattice into the chosen
photographs with a depth test at each sample. A memory-mapped table
decouples photo order from patch order. At resolution `r`, the table needs
`4 × r × (r + 1) / 2` bytes per coarse triangle, plus a small header.
The secondary camera adds 21 RGBA samples (84 bytes) per face on disk.
The compact ranking stores camera indices and projected size per parent
face. These tables stay on the build machine. Setting `--single-source`
during fitting omits the check table and uses a four-camera shortlist.

The packer blends sharp observations with base colors, tapers them at
edges and retains the base at occluded or undersampled points. `--strength`
ranges from zero to one. Tiles with too little projected detail keep the
coarse chart. Where a second image would add little, the two levels share
one range. Packing can be repeated with different settings without reading
the original photos again.

When the check table is present, the packer estimates how much of the
source photo's difference from the base chart is visible from another
camera. It subtracts the mean RGB difference to reduce sensitivity to
exposure. A regularized least-squares fit controls the detail weight. With
fewer than six valid common taps, the weight defaults to 0.45. `--strength`
scales the final result. Compare a third view when assessing the change.
Higher local contrast alone can reward misaligned edges.

## Runtime

A level may include a `texture` entry with a bundle index, byte offset,
length, SHA-256, width, height and resolution. Fetch precisely that range,
check its hash and dimensions, then decode WebP. Reuse the existing chart
until the new image is ready. The file can be decoded independently of
the geometry bytes. Cache by bundle and range so a shared image is fetched
only once.

Within a tile, use ascending parent face order, top-left origin and
`resolution + 2` pixels per padded chart. For a child vertex at barycentric
coordinates `(1-u-v, u, v)` in its parent, add `(1.5, 1.5) + (u, v) ×
(resolution-1)` pixels to the chart origin. Divide by the dimensions of
the decoded image. Use sRGB, linear filtering and no mipmaps. Release
the image and GPU resources when the patch is evicted.
