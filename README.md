# Mesh Splatting MIT

Reconstruct an opaque triangle mesh from calibrated photos, fit view-dependent
colors and render new views. Export an OBJ with its atlas or a self-contained
GLB. This independent [MIT-licensed](LICENSE) implementation uses NumPy,
SciPy, Pillow and scikit-image. Optional CUDA kernels accelerate multiview
stereo, geometry gradients, appearance fitting and photo projection.

![Same held-out camera with vertex shading, residual face texture, and ray-traced target](docs/comparison.png)

**Left to right** · Vertex shading alone, fitted face texture, reference.
Eight training cameras and one held-out camera, 800 triangles, fixed positions.
Run `meshsplat demo --steps 0` to reproduce the comparison.

## Quick start

Use Python 3.10+ in a virtual environment. From the repository root on Windows,

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[test]"
.\.venv\Scripts\meshsplat.exe demo --out runs/demo
.\.venv\Scripts\python.exe -m pytest -q
```

On Linux or macOS,

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -e ".[test]"
meshsplat demo --out runs/demo
python -m pytest -q
```

The demo generates analytic sphere images with a separate ray tracer. It
fits eight views, evaluates the ninth, and writes a side-by-side comparison,
metrics, a model, and a textured mesh. No dataset download is needed.

## Stream a fitted model

The [progressive format](docs/progressive.md) sends the exact mesh and
quantized directional shading first. Later packets refine the surface color.
The following example ranks packets by their contribution to the eight
training images and reserves the ninth camera for evaluation.

```sh
meshsplat demo --steps 0 --out runs/fixed
meshsplat pack runs/fixed/model.npz --scene runs/fixed/scene --holdout 9 --out runs/fixed/model.msp
meshsplat render runs/fixed/model.msp runs/fixed/scene --image orbit-09.png --max-bytes 40000 --out runs/early.png
meshsplat render runs/fixed/model.msp runs/fixed/scene --image orbit-09.png --out runs/full.png
```

On the 192×144 demo, the complete stream used about 21% of the compressed
NPZ bytes. Across nine training splits, the first quarter of the detail
bytes improved mean held-out PSNR by 2.16 dB over sending the same packets
in face order. [Reproduce the comparison](docs/progressive.md#benchmark).
Keep the original NPZ for further fitting. The Python reader and OBJ exporter
accept MSP1. A [browser decoder and worker](docs/progressive.md#browser-decoding)
support progressive overviews before loading the full mesh and geometry LODs.

## Reconstruct from multiview photos

Use overlapping photos with known camera intrinsics and poses. The following
example uses all nine demo views and estimates the stereo depth range from
sparse points. With calibrated images alone, pass `--depth-range NEAR FAR`
to `meshsplat-depth` in the same units as the camera poses. The test extra
already includes the multiview dependencies.

```sh
python -m pip install -e ".[multiview]"
meshsplat-depth runs/demo/scene --out runs/depths --max-side 96 --planes 48
meshsplat-fuse runs/demo/scene runs/depths --out runs/fused --voxel-size 0.05
meshsplat-bake runs/demo/scene runs/fused/mesh.npz --out runs/textured
```

Open `runs/textured/combined.glb` in a glTF viewer. For your own
[COLMAP scene](#fit-your-own-scene), choose a voxel size in the units of
the camera solve. Extend the survey at a similar spatial resolution and
the triangle budget grows with observed surface area. There is no fixed
face cap in multiview fusion. See the [multiview guide](docs/multiview.md)
for settings, coverage metrics and the limits of reconstruction.

For a browser viewer, the [mesh encoder](docs/baking.md#compact-browser-delivery)
packs the same triangles with indexed 16-bit positions, gzip and WebP
textures. Use `--predict` for MVM2, which applies lossless prediction to
the quantized geometry before gzip. The default MVM1 layout supports
older readers. Both report position error, face collapse from rounding
and the size of each page. Use the GLB for standard glTF tools.

For a smaller base, [build a progressive MVM3 hierarchy](docs/hierarchy.md).
The compactor uses vertex valence and local edge history to predict
connectivity, and stores only the required residual bits. A dependent
base reuses positions from its overview. The viewer unfolds one opaque
surface from the overview and then refines nearby patches. You can
also encode a standalone MVM3 with the original photo bytes.

After fusion, [check the mesh against calibrated depth maps and sparse landmarks](docs/support.md)
to filter weakly supported backgrounds and disconnected fragments. For
difficult gaps, [compare stereo pairs across missing rays](docs/completion.md)
before baking. Completion labels stereo-confirmed fits, inferred vertices
and rim anchors in a [separate array](docs/completion.md#vertex-provenance).
Use [`meshsplat-audit`](docs/completion.md#evaluating-the-result) to check each
group for depth conflicts, optionally excluding the cameras used for fitting.
For close-range views, [MVD1 streaming](docs/lod.md) adds
two levels of measured edge displacement in independently downloadable
patches. Optional [photo tiles](docs/photos.md) provide sharper image
samples where the source photographs support them. For partially occluded
surfaces, try [a second reference and midpoint consensus](docs/midpoint.md)
and check the added displacements against held-out cameras. The
[streaming example](docs/streaming.md) decodes a nearby patch over HTTPS
and can stop after the first refinement. The same reader also accepts a
custom object store or in-memory transport. A [JavaScript reader](web/stream.mjs)
in the source tree loads authenticated base segments and the same
refinements using standard browser APIs. See the [worker example](docs/streaming.md#browser-worker)
and [reversible geometry transitions](docs/streaming.md#smooth-level-changes)
for moving between levels without drawing overlapping surfaces.
The [fine-detail stream](docs/streaming.md#stream-fine-detail) can publish
verified geometry levels and photo bands while the same HTTP response is
still downloading.
To try both levels on a generated scene, follow the
[end-to-end example](docs/lod.md#try-both-levels-without-a-dataset).
The [camera selection example](docs/lod.md#choose-detail-from-a-perspective-camera)
limits nearby triangle and texture residency as the camera moves.

For gaps, thin surfaces or a canopy that looks too smooth, try the
experimental [MVD2 topology layer](docs/edits.md). It uses calibrated stereo
to change connectivity, open verified gaps and fit the retained surface.
The browser streams independent batches followed by optional precision
bits. Compare the result with the original in the [local inspector](docs/inspector.md)
and [measure transfer costs](docs/edit-benchmark.md) before enabling it.

The [canopy encoder](docs/adaptive-surface.md#encoding-tree-crowns)
fits multiple depth layers and bisects shared edges with additional
camera evidence. It can also process all fine tiles without a color filter.

## Inspect a streamed mesh

The [local inspector](docs/inspector.md) opens your own package in a
browser. Orbit the model, inspect wire edges and displaced vertices,
and pause either transition. The example uses the
same public modules that applications can import directly.

The [WebGL2 adapter](docs/gpu-mesh.md) constructs each new vertex from its
two parents and a signed displacement in the vertex shader. Animate the
transition in either direction or hold it between levels. Its wireframe
shows the triangles actually submitted for drawing. Optional dots mark
vertices with nonzero displacement. The compact mode avoids unnecessary
splits in planar parts of the finest level.

Use the original texture for photographic comparisons. The experimental
[lighting estimator](docs/illumination.md) can leave cast shadows in the
texture, especially on steep or partially occluded surfaces. A separate
[multiview occlusion check](docs/occlusion.md) can identify faces that
obstruct a better-supported surface while preserving the source files.

## NVIDIA acceleration

With a compatible NVIDIA GPU and driver, install the CUDA extra in your
active environment. The kernels compile on first use.

```sh
python -m pip install -e ".[cuda,test]"
meshsplat demo --backend cuda --out runs/gpu
python -m meshsplat.cuda_benchmark
```

On a GeForce GTX 1080 the synthetic 8,192-triangle appearance benchmark
took 0.108 s on CUDA and 4.297 s on CPU for the median warm fit. See
[setup, benchmark scope and memory limits](docs/cuda.md) for details.

## Fit view-dependent color to an entire survey

Given a mesh reconstructed from the camera set, stream the full image
collection through a single CUDA appearance fit. Use a colored NPZ with
`vertices`, `faces` and normalized RGB `colors` in the camera solve's world
coordinates. The mesh provides a color prior where projections are sparse.

```sh
meshsplat survey runs/demo/scene runs/fused/mesh.npz --out runs/directional
meshsplat render runs/directional/model.npz runs/demo/scene --image orbit-09.png --backend cuda --out runs/view.png
```

The default observation budget is ten samples per triangle, split between
all cameras. Set `--max-samples` to change it. See `metrics.json` for the
per-image sample counts. The portable mesh can also be [baked](docs/baking.md)
directly from the calibrated photographs.

## Fit your own scene

Use an undistorted [COLMAP model](https://colmap.github.io/format.html)
with `PINHOLE` or `SIMPLE_PINHOLE` cameras. Binary and text formats are
supported. Keep the original image names, subdirectories and dimensions.
For `SIMPLE_RADIAL` or `RADIAL` input, pass `--rectify` to `inspect`, `fit`,
`pack --scene` and `render`. The result uses pinhole coordinates.
[Other pipelines still expect undistorted input](docs/method.md#radial-cameras).

```text
data/scene/
  images/             # RGB images
  masks/              # optional grayscale validity masks
  sparse/0/
    cameras.txt       # or cameras.bin
    images.txt        # or images.bin
    points3D.txt      # optional for fit --mesh or depth --depth-range
```

```sh
meshsplat inspect data/scene
meshsplat fit data/scene --limit 12 --max-side 256 --holdout 4 --out runs/patch
meshsplat fit data/scene --mesh seed.obj --steps 0 --texture 8 --out runs/fixed
meshsplat render runs/demo/model.npz runs/demo/scene --image orbit-09.png --out runs/view.png
meshsplat export runs/demo/model.npz --resolution 16 --out runs/baked.obj
```

- **Start with overlapping cameras.** `--prefix flight-01/` selects a path
  prefix. `--limit` takes the first N matching names in sorted order.
  `--holdout 4` then reserves images 4, 8, 12 and so on for evaluation.
  A precomputed camera solve or sparse cloud can include all views.
- **Choose the seed.** Supply a triangulated OBJ or mesh NPZ in the
  camera solve's world coordinates. Otherwise the initializer triangulates
  co-visible sparse points. When an export strips observations, it estimates
  visibility with a coarse depth buffer. Sparse data can produce holes,
  overlaps, and bridges across depth boundaries.
- **Set the geometry budget.** `--steps 0` freezes positions. Positive steps
  update vertices using soft coverage and RGB gradients. `--face-budget N`
  optionally subdivides high-error triangles up to N faces. Subdivision
  interpolates existing positions and increases appearance capacity.
- **Choose appearance.** Default shading uses first-order directional color
  and a 6×6 RGB correction per triangle. Use `--diffuse` to remove the
  directional terms, `--texture 0` to remove the correction, and
  `--background 0.1 0.1 0.1` to set uncovered RGB in [0, 1].
- **Apply masks.** When `masks/` exists, provide each image's name or that
  name plus `.png`. Nonzero pixels are valid. Invalid pixels are excluded
  from the loss and metrics. Use `--no-masks` to ignore the directory.
- **Read the output.** `model.npz` preserves directional shading. The OBJ,
  MTL, and PNG travel together. The atlas bakes the constant term and the
  face correction. Use a two-sided unlit material to match the renderer.
  `metrics.json` includes held-out RGB PSNR and the fraction of valid pixels
  covered by the mesh. Uncovered pixels count in PSNR.

## Reference results

Measured locally on the generated 192×144 scene with one held-out view.
Each row refits both appearance models on the same final mesh.

| Command | Vertex only | With 8×8 face textures |
| --- | ---: | ---: |
| `meshsplat demo --steps 0 --out runs/fixed` | 23.95 dB | 29.41 dB |
| `meshsplat demo --steps 12 --out runs/demo` | 23.00 dB | 26.76 dB |

The initial sphere mesh is already well aligned. Geometry updates reduced
held-out accuracy here. A separate test checks that updates improve a
misaligned triangle. These numbers measure a synthetic example only.
There is no head-to-head benchmark against published systems yet.

## Scope and provenance

The differentiable `fit` command targets individual scenes and patches. It
holds the selected images in RAM and processes all soft fragments of a
training view together. `--max-samples` bounds the number of sparse rows.
Start with 8–16 views at 128–256 pixels on the long side. Use the separate
survey and photo baking commands for large image collections.

[Research and method notes](docs/method.md) explain which ideas were adapted
from MeshSplatting, CF-Splat, T²-Splat and Beyond Vertex Interpolation.
[Licensing notes](docs/licensing.md) cover the source boundary and dependencies.
