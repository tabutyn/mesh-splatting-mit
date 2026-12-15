# Bake photos onto terrain

Use the calibrated pinhole images and masks that correspond to your mesh.
The baker needs a **Y-up heightfield** in the same coordinates as the camera
solve. A single top-down UV chart cannot represent caves, overhangs or
vertical walls. The grid from `python -m meshsplat.terrain` is suitable.

## All terrain slices

```sh
python -m meshsplat.bake /data/scene /data/geometry --level 0 --side 4096 --out /data/textured
```

The geometry directory must contain the terrain generator's `manifest.json`
and `slice-01/lod-0.npz`, etc. The baker applies the manifest's coordinate
transform at export. Images are projected in the original calibrated frame.
The destination must be new or empty. Keep datasets and outputs outside the
repository.

By default every image is checked for every slice. For large surveys pass
`--camera-groups /data/camera-groups.json` with the exact COLMAP image names
for each slice. A camera can appear in multiple groups.

```json
{
  "slice-01": ["flight/a.png", "flight/b.png"],
  "slice-02": ["flight/b.png", "flight/c.png"]
}
```

Use `--backend cuda` for GPU photo fusion when the optional CUDA backend is
installed. The CPU path is the default. Both paths read one image at a time
with one more image prefetched. `--max-image-size 1024` limits the long edge
of source images, while `--side` controls the texture's long edge. Peak memory
grows roughly quadratically with texture resolution.

## One custom mesh

```sh
python -m meshsplat.bake /data/scene /data/patch.npz --images /data/photos.txt --out /data/patch-bake
```

The NPZ contains `vertices` (N×3 XYZ), `faces` (M×3 zero-based triangle
indices) and `colors` (N×3 fallback RGB, normalized to [0,1]). The optional
text file contains one image name per line. Set `--axis X Z` to align the
texture's vertical direction to a horizontal world vector. The default
is positive Z. Optional `--scale S --offset X Y Z` exports vertices at
`S * scene_position + offset`. Use meters for glTF.

## Files and coverage

Each slice has its own portable `terrain.glb` with embedded PNG and unlit
material. The equivalent `terrain.obj`, `terrain.mtl` and `albedo.png` must
stay together. Multi-slice runs also produce `combined.glb` with one textured
node per slice in the shared output frame.

- `preview.png` is a reduced view of the atlas.
- `coverage.png` distinguishes directly observed texels (255), mesh color
  fallback (80), and empty chart space (0).
- `bake.json` records triangle counts, surface coverage fractions, accepted
  samples, contributing cameras, texel spacing and the export transform.
  Coverage measures valid observations. It does not establish camera accuracy
  or test novel-view quality.

## Method and tradeoffs

The baker interpolates positions, smoothed normals and fallback colors at
texel centers. It rejects atlas blocks outside each camera frustum. A coarse
depth buffer over projected surface samples suppresses occluded observations.
Each accepted bilinear footprint must have four valid mask samples. Fusion
favors nearby, face-on projections, fades image borders and downweights
colors far from the mesh prior. Texels without observations retain their
interpolated mesh color. A four-texel gutter reduces filtering artifacts.

The depth test is approximate and confined to each slice. Check steep slopes
and tile edges for visibility errors. Inconsistent exposure, camera pose or
moving foliage can cause blurry patches. Smaller atlas sizes reduce memory
and runtime but may miss small or disconnected terrain features.
