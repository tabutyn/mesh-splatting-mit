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

### Calibration scale and visibility

CPU and CUDA visibility tests use a near depth of `1e-6` in calibration
units and reject projected homogeneous triangle determinants with magnitude
at most `1e-12`. For a triangle entirely in front of the camera, the
determinant magnitude equals twice its image area in pixels times the
product of its three camera depths. A half-pixel triangle at constant
depth `1e-4` falls exactly on the rejection threshold.

For very small calibrations, rescale the scene before reconstruction so
that typical foreground depths are around one unit and even the nearest
one-pixel features are comfortably above `1e-4`. For example, multiply
all camera translations, sparse points, mesh coordinates, depth maps and
voxel pitch by the same positive factor. Keep rotations, camera intrinsics
and image masks unchanged. Divide the meters-per-unit export scale by that
factor to preserve physical size. The export transform happens after
visibility testing and cannot recover clipped geometry.

### Output files

- `combined.glb` contains all pages and their photo textures. Each UV seam
  needs distinct corners, so glTF uses a nonindexed triangle list.
- `mesh.obj` shares the original positions and references independent UVs.
  Keep it with `mesh.mtl`, `albedo.png` and any numbered albedo pages.
- `coverage.png` and subsequent pages mark observed samples (255), fallback
  samples (80) and unused or padded pixels (0).
- `bake.json` reports mesh, page, camera and observation counts. Coverage
  measures triangular lattice texels including shared edge occurrences in
  each chart. `photo_coverage` is the fraction with at least one accepted
  image sample. `multiview_coverage` requires samples from at least two
  frames. Repeated photographs and rotations about a single optical center
  can contribute multiple frames, so the number of distinct viewpoints can
  be lower. Neither fraction measures reconstructed surface area or depth
  accuracy. Use held-out views to evaluate reconstruction quality separately.

Use unlit materials and linear texture filtering without mipmaps for small
per-triangle patches. The GLB specifies these settings.

## Compact browser delivery

The GLB keeps full float32 positions and UVs per triangle corner. Its PNG
textures are lossless. Geometry occupies 60 bytes per triangle before the
texture data and container overhead. It uses neither Draco nor meshopt.

To prepare an MVM1 file for a compatible viewer, use the same mesh NPZ
and bake directory that produced the GLB. The bake must have four samples
per edge. The exporter reads its final scale and offset from `bake.json`.

New bakes record `sourceMeshSha256` so the exporter can reject a different
source surface even when vertex and face counts match. Use
`meshsplat.bake.mesh_fingerprint(vertices, faces)` on the original calibration
coordinates and triangle order. Older bakes lack this fingerprint and can
only be checked by counts. For those, verify source identity separately.

The digest covers the ASCII string `meshsplat-source-mesh-v1` followed by one
zero byte, the vertex and face counts as little-endian unsigned 64-bit
integers, the row-major XYZ triples as little-endian float64, and the
row-major face triples as little-endian uint64. It omits colors, normals,
the final export transform and NPZ archive metadata.

```sh
meshsplat-webmesh runs/fused/mesh.npz runs/textured --out runs/scene.mvm --quality 87
```

MVM1 preserves the input triangle order and count. Position quantization
and WebP encoding are lossy. The command reports the measured maximum
position error in export units, byte counts and SHA-256. Reducing WebP
quality affects the texture payload. To create a separate low-detail
model, reduce geometry first and bake the photographs on that mesh.

The first four bytes are ASCII `MVM1`, followed by a little-endian uint32
JSON length and that many UTF-8 bytes. The header supplies the bounding
box, vertex and triangle counts, compressed geometry length and a page
table. The next `geometryBytes` bytes are one gzip stream containing
little-endian uint16 XYZ triplets followed immediately by little-endian
uint32 index triplets. Reconstruct XYZ as `min + extent * q / 65535`
component-wise. The first index may be unaligned.

The remaining bytes are independent WebP pages in header order. Take
`triangles` consecutive faces for each page, restarting at its top-left.
Lay out one 6×6 tile per face, left to right and top to bottom. The UVs
are the tile origin plus (1.5, 1.5), (4.5, 1.5) and (1.5, 4.5) pixels,
divided by page width and height. Use sRGB, a top-left texture origin and
linear filtering without mipmaps. A renderer may expand shared positions
for these per-corner UVs, so the GPU working set can exceed download size.

The encoder spools compressed data in the destination directory to avoid
keeping every page in RAM while computing the header. Allow room there for
one extra copy of the compressed file. Its JSON summary includes an MVS1
transfer index. See [progressive delivery](streaming.md) for ordering,
authentication and how to index older MVM1 files without re-encoding.

### Lossless block prediction

For a viewer that supports MVM2, add `--predict` to the export command.
Both formats use the same 16-bit position quantization and identical
texture pages. `collapsedFaces` counts nonzero-area source triangles
flattened by rounding. `flippedFaces` counts triangles whose oriented
normal reverses direction. Use `--strict` to reject either condition.
An input triangle with repeated indices always fails validation.

An existing base can be converted without loading or recompressing its
images. The original base is preserved.

```python
from meshsplat.webmesh import predict_file

stats = predict_file("scene.mvm", "compact.mvm")
print(stats["geometryBytes"], stats["sha256"])
```

Conversion changes the file digest. Generate the [detail index](lod.md)
and image tiles against the base that will actually be served. A viewer
must reject a manifest bound to a different base.

#### MVM2 byte layout

The magic becomes `MVM2` and the header includes
`"geometryCoding":"predict-v1"`. The gzip member still expands to exactly
`6 * vertices + 12 * triangles` bytes. Decode all position blocks first,
then all index blocks. Each block holds 65,536 triples, except the last
block of each sequence, which contains its actual remaining rows. For a
block of N rows and word size W bytes, read 3W planes of N bytes each.
Transpose that matrix and reinterpret each row as three little-endian
words. Decode every unsigned word u as `(u >> 1) ^ -(u & 1)`.

* For positions, W is two. Add each delta to the preceding coordinate
  along the same axis, modulo 65,536. The first predictor is (0, 0, 0).
* For triangles, W is four. Begin with a maximum index of zero. Add
  that value to each of the three signed residuals, then update the
  maximum with all three reconstructed indices. Check that each index
  is in bounds and the three indices differ.

Reset both predictors at each block boundary. Prediction changes neither
vertex order nor triangle order. The [transfer index](streaming.md)
authenticates the compressed geometry as a single segment. Predictor
blocks are internal coding units. Spatial random access starts with
the independently compressed MVD1 patches.
