# CUDA encoding

The optional CUDA backend fits the same model as the CPU backend. The
portable model, baked mesh, atlas and CPU renderer work without a GPU after
fitting.

## Setup

Use a 64-bit Python environment and an NVIDIA driver compatible with CUDA
12.9. The tested configuration was Windows, Python 3.13, a GeForce GTX 1080
(8 GiB, compute capability 6.1), driver 582.66 and CuPy 14.2.0. The kernels
require native double-precision atomic additions (compute capability 6.0 or
higher). The installed driver and CUDA compiler must also support your GPU.

```sh
python -m pip install -e ".[cuda,test]"
python -c "from meshsplat.cuda import device_info; print(device_info())"
python -m pytest -q tests/test_cuda.py tests/test_gpu_pipeline.py
meshsplat demo --backend cuda --out runs/cuda
```

The extra installs [CuPy for CUDA 12](https://docs.cupy.dev/en/stable/install.html),
the [NVIDIA runtime](https://pypi.org/project/nvidia-cuda-runtime-cu12/) and
[NVRTC](https://pypi.org/project/nvidia-cuda-nvrtc-cu12/) separately. They
retain their respective licenses. This repository distributes its own
CUDA C++ source. NVRTC compiles the kernels at runtime. The tested machine
loaded NVRTC from the Python environment with no system toolkit on PATH.

Select `--backend cuda` for dual-backend commands. The streamed `survey`
command requires CUDA. Distance-field fusion runs on CPU. If GPU setup is
missing, the CUDA path reports an error so a run cannot silently benchmark
the CPU. CuPy normally caches compiled kernels in the user profile. Set
`CUPY_CACHE_DIR` to a writable path to preserve compiled kernels if that
profile is read-only. Otherwise a temporary cache is used in this case.

## Run on calibrated photos

```sh
meshsplat fit data/scene --backend cuda --out runs/patch --limit 12 --max-side 384 --steps 12 --texture 6 --holdout 4
meshsplat fit data/scene --backend cuda --out runs/recolor --mesh seed.obj --steps 0 --max-samples 250000
```

The first command selects a small subset and trains positions and appearance.
The second uses a supplied mesh in the camera coordinate frame and keeps
positions fixed. Use `--prefix` and `--limit` to keep related cameras together.

## Reproduce the stereo benchmark

After `meshsplat demo --out runs/demo`, run

```sh
python -m meshsplat.stereo_benchmark runs/demo/scene --reference orbit-09.png --supports orbit-04.png orbit-05.png orbit-06.png --near 3.1 --far 5.3 --planes 96
```

This times one decoded reference group from host RGB through host depth and
confidence. The tool reports a CPU solve, the first GPU solve and three
warm GPU solves. Compare confidence classifications and depth differences
alongside speed. Image decoding, volumetric fusion and export are excluded.
The CUDA sweep stores one float32 per pixel per depth plane and needs
additional memory for inputs and outputs.

## Reproduce the appearance benchmark

```sh
python -m meshsplat.cuda_benchmark
```

The benchmark generates analytic targets with the demo ray tracer, refines
its seed to 8,192 triangles and fits eight 384×288 views with first-order
directional shading and 6×6 per-face residuals. It caps training at 250,000
visible samples. A ninth camera is held out for an RGB comparison. No private
dataset is required.

Each timed call starts from a host mesh and decoded images and ends with a
host model and per-face errors. This includes uploads, rasterization, sample
selection, sparse row assembly, fitting and readback. Scene generation,
image decoding, geometry updates, topology edits, evaluation and file export
are outside the timed section. The first CPU and GPU calls are reported
separately. The GPU's first call can include context setup and compilation.

| GTX 1080 workstation | CPU first | CUDA first | CPU median | CUDA median | Median ratio |
| --- | ---: | ---: | ---: | ---: | ---: |
| Existing kernel cache | 5.329 s | 0.739 s | 4.297 s | 0.108 s | 39.7× |
| Empty cache, other CPU work active | 5.749 s | 1.774 s | 6.029 s | 0.109 s | 55.5× |

Each median covers three subsequent runs. Both backends reached 29.3565 dB
on the held-out view to four decimal places. The mean absolute difference
was below 0.000002 on a [0, 1] RGB scale. Workload, cache status, system
load and hardware affect the ratio. The results apply to this appearance
benchmark only. For end-to-end fit timing, compare `fit_seconds` in the
two CLI runs' `metrics.json` using the same inputs and options.

## Implementation and limits

- With geometry updates enabled, a two-pass CUDA rasterizer counts and
  fills a list of soft triangle hits for each pixel. A per-pixel kernel
  orders the hits, composites them and differentiates edge distances,
  coverage, occlusion and interpolated colors in reverse order. Shared
  vertex gradients accumulate in float64. The host handles the position
  update and optional edge splits. Dense overdraw increases sorting cost.
- The [mesh baker](baking.md) uses a separate CUDA path. It uploads
  the surface samples once, streams one photo and mask at a time, and
  uses a triangle depth pass followed by visibility-weighted sampling. Projection,
  visibility, bilinear sampling and weighted accumulation run on the
  GPU. Atlas layout, image decoding, padding and file exports use the CPU.
- Each warp scans a triangle's projected rectangle. The z-buffer packs
  float32 inverse depth and inverted face ID into a single 64-bit key.
  The highest key selects the nearer triangle, then the smaller face ID.
  Both backends use this depth convention and float64 barycentrics.
- The CUDA encoder stores fixed-width rows of index/weight pairs, one row
  per selected pixel. It evaluates the normal operator by gathering RGB
  and scattering the result back to parameter space. It never constructs
  the dense normal matrix.
- The 64 Jacobi-preconditioned CG iterations keep all vectors and scalar
  recurrences on-device. Sparse row operations use float32. Warp partial
  sums accumulate into float64 totals. Atomic addition order can change
  small numerical details across runs, particularly for weakly constrained
  coefficients. The CPU solver remains a useful higher-precision reference.
- The sample limit bounds the saved matrix rows. With directional color
  and textures, each row uses 144 bytes including RGB and face ID. Four
  solver vectors consume 64 bytes per parameter, where parameter count
  is `4 * vertex_count + face_count * texture_resolution²` for that model.
  Projection, masks, scan scratch space, context and allocator overhead
  also require memory. The encoder checks a lower bound before allocation.
  Reduce the face count, `--texture`, `--max-samples` or image resolution
  when necessary. Extremely dense or overlapping geometry may require
  spatial partitioning, especially when optimizing positions.
