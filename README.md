# Mesh Splatting MIT

Fit an opaque triangle mesh to calibrated photos, render new views, and export
an OBJ with a baked texture. This independent, [MIT-licensed](LICENSE) CPU
implementation uses NumPy, SciPy and Pillow. It runs without CUDA, pretrained
weights, or an external rasterizer.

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

## Fit your own scene

Use an undistorted [COLMAP model](https://colmap.github.io/format.html)
with `PINHOLE` or `SIMPLE_PINHOLE` cameras. Binary and text formats are
supported. Keep the original image names, subdirectories and dimensions.

```text
data/scene/
  images/             # RGB images
  masks/              # optional grayscale validity masks
  sparse/0/
    cameras.txt       # or cameras.bin
    images.txt        # or images.bin
    points3D.txt      # optional with --mesh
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
- **Choose the seed.** Supply a triangulated OBJ in the camera solve's world
  coordinates for the most control. Otherwise the initializer triangulates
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

This is a reference implementation for small scenes and patches. It expects
estimated camera poses, holds the selected images in RAM, and processes all
soft fragments of a training view together. `--max-samples` bounds the sparse
appearance fit, not total memory. Start with 8–16 views at 128–256 pixels on
the long side. Large unbounded scenes need spatial partitioning and a
faster backend.

[Research and method notes](docs/method.md) explain which ideas were adapted
from MeshSplatting, CF-Splat, T²-Splat and Beyond Vertex Interpolation.
[Licensing notes](docs/licensing.md) cover the source boundary and dependencies.
