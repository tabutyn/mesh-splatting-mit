# Multiview photo textures

Bake an oriented triangle mesh directly from calibrated photographs. The
surface can contain walls, folds, overhangs and disconnected components.
The baker uses the same projection and occlusion conventions as the opaque
renderer. The output includes an embedded-texture GLB and an OBJ with MTL
and PNG files.

```sh
python -m meshsplat.bake data/scene runs/fused/mesh.npz --out runs/textured --backend cuda
```

Omit `--backend cuda` for the CPU implementation. The mesh NPZ contains
`vertices` (N×3 XYZ in the camera solve's coordinates), `faces` (M×3
zero-based indices) and `colors` (N×3 fallback RGB in [0,1]). The multiview
fusion stage produces these arrays. Provide outward face winding, so front
faces point toward the cameras that observe them.

The scene uses calibrated pinhole COLMAP cameras, matching images and
optional nonzero-valid masks. The baker uses every camera by default.
Use `--images names.txt` for a subset with one exact image name per line.
`--max-image-size N` limits the long side of each photo and scales its
intrinsics accordingly. One photo is prefetched while the current view is
processed.

## Projection and sampling

Each face has a triangular lattice of samples. Adjacent faces share vertex
and edge samples by index, including when their local edge directions differ.
Interior samples are independent. For each view the full mesh is rasterized
to a z-buffer. A sample needs geometric support within the bilinear footprint
and all four taps must pass the image mask. Closer surfaces reject hidden
samples, allowing a small tolerance for subpixel depth variation. Cameras
that see the back of a face contribute no color.

Fusion favors front-facing, well-resolved observations. Frame borders and
large discrepancies from the input color get lower weights. Unsupported
samples retain interpolated input colors. The mesh topology is unchanged.
One-pixel gutters and extrapolation across the diagonal reduce texture
bleeding. Very small triangles and silhouettes can still have few valid
observations. Inconsistent lighting, poses, or moving surfaces can blur
the fused colors.

## Quality and memory

`--resolution 4` allocates four samples along each edge, including endpoints.
A value of 2 gives vertex colors at the corners. Increase the resolution for
coarse meshes with large faces. To estimate the number of **unique** samples
for resolution R, use

```text
vertices + (R - 2) × edges + (R - 2) × (R - 3) / 2 × faces
```

At R=4, a closed mesh with a million faces has approximately 4.5 million
unique samples. Sample buffers require about 56 bytes per sample during
fusion, in addition to geometry, photos, the depth buffer and temporary
arrays. CUDA retains the sample buffers on the GPU. The final atlas uses
(R + 2)² pixels per face including padding. Large meshes use multiple
texture pages of at most 8192×8192 pixels.

## Outputs

Use a new or empty output directory. Projection happens in the original
camera frame. Optional `--scale S --offset X Y Z` applies
`exported_position = S * position + offset` afterwards. Use meters for glTF.

- `combined.glb` contains all pages and their photo textures. Each UV seam
  needs distinct corners, so glTF uses a nonindexed triangle list.
- `mesh.obj` shares the original positions and references independent UVs.
  Keep it with `mesh.mtl`, `albedo.png` and any numbered albedo pages.
- `coverage.png` and subsequent pages mark observed samples (255), fallback
  samples (80) and unused or padded pixels (0).
- `bake.json` reports mesh, page, camera and observation counts. Coverage
  measures triangular lattice texels including shared edge occurrences in
  each chart. Use held-out views to evaluate reconstruction quality separately.

Use unlit materials and linear texture filtering without mipmaps for small
per-triangle patches. The GLB specifies these settings.
