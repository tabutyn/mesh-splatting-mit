"""Optional CUDA encoder. Load CuPy only on explicit request."""

from functools import lru_cache
from importlib.util import find_spec
import os
from pathlib import Path
from tempfile import TemporaryDirectory, TemporaryFile
import warnings

import numpy as np

from .core import Model


@lru_cache(maxsize=1)
def _kernel_cache():
    """Keep a private temporary cache alive on systems with read-only homes."""
    return TemporaryDirectory(prefix="meshsplat-")


@lru_cache(maxsize=1)
def cupy():
    """Return a usable CuPy module or an actionable error for CPU-only hosts."""
    try:
        if find_spec("cupy") is None:
            raise ImportError("CuPy is not installed")
        if not os.environ.get("CUPY_CACHE_DIR"):
            # CuPy creates its cache on import, before the first kernel launch.
            try:
                cache = Path.home() / ".cupy" / "kernel_cache"
                cache.mkdir(parents=True, exist_ok=True)
                with TemporaryFile(dir=cache):
                    pass
            except OSError:
                os.environ["CUPY_CACHE_DIR"] = _kernel_cache().name
        with warnings.catch_warnings():
            # NVIDIA component wheels supply NVRTC without a CUDA_PATH.
            warnings.filterwarnings("ignore", message="CUDA path could not be detected.*",
                                    module=r"cupy\._environment")
            import cupy as cp
        if cp.cuda.runtime.getDeviceCount() < 1:
            raise RuntimeError("No CUDA device found")
        if int(cp.cuda.Device().compute_capability) < 60:
            raise RuntimeError("Compute capability 6.0 or newer is required")
        cp.cuda.nvrtc.getVersion()
        return cp
    except (ImportError, OSError, RuntimeError) as exc:
        raise RuntimeError("CUDA needs an NVIDIA driver, CuPy and NVRTC. "
                           "Install the cuda extra or select the CPU backend. "
                           f"({exc})") from exc


def available():
    try:
        cupy()
    except RuntimeError:
        return False
    return True


def device_info():
    cp = cupy()
    props = cp.cuda.runtime.getDeviceProperties(cp.cuda.runtime.getDevice())
    name = props["name"].decode()
    major, minor = cp.cuda.nvrtc.getVersion()
    return f"{name} (sm_{cp.cuda.Device().compute_capability}, NVRTC {major}.{minor}, CuPy {cp.__version__})"


@lru_cache(maxsize=1)
def _module():
    return cupy().RawModule(code=Path(__file__).with_suffix(".cu").read_text(encoding="utf-8"))


def _run(name, count, *args):
    if count:
        _module().get_function(name)(((count + 127) // 128,), (128,), args)


def _as_device(array, dtype):
    cp = cupy()
    return cp.asarray(array, dtype=dtype, order="C")


class _Scene:
    """Upload topology once and reuse projection buffers across cameras."""

    def __init__(self, mesh):
        if len(mesh.faces) * 32 >= 2**31 or len(mesh.vertices) >= 2**31:
            raise ValueError("CUDA mesh too large for 32-bit indices. Split it into patches")
        cp = cupy()
        self.vertices = _as_device(mesh.vertices, cp.float64)
        self.faces = _as_device(mesh.faces, cp.int32)
        self.h = cp.empty_like(self.vertices)
        self.basis = cp.empty((len(mesh.vertices), 4), dtype=cp.float32)

    def hits(self, camera, mask=None):
        cp = cupy()
        if camera.width * camera.height >= 2**31 - 32:
            raise ValueError("CUDA image too large for 32-bit pixel indices")
        if mask is not None and mask.shape != (camera.height, camera.width):
            raise ValueError("CUDA mask and camera dimensions differ")
        projection = camera.intrinsics @ np.column_stack((camera.rotation, camera.translation))
        params = _as_device(np.r_[projection.ravel(), camera.center], cp.float64)
        _run("project", len(self.vertices), np.int32(len(self.vertices)), self.vertices,
             params, self.h, self.basis)
        zbuf = cp.zeros(camera.width * camera.height, dtype=cp.uint64)
        valid = _as_device(mask, cp.uint8) if mask is not None else np.uint64(0)
        _run("raster", 32 * len(self.faces), np.int32(len(self.faces)), self.faces, self.h,
             np.int32(camera.width), np.int32(camera.height), valid, zbuf)
        return zbuf, cp.flatnonzero(zbuf)


def rasterize(mesh, camera):
    """Opaque CUDA rasterizer with the same return layout as raster.rasterize."""
    cp = cupy()
    scene = _Scene(mesh)
    zbuf, pixels = scene.hits(camera)
    faces = cp.empty(len(pixels), dtype=cp.int32)
    weights = cp.empty((len(pixels), 3), dtype=cp.float64)
    _run("read_hits", len(pixels), np.int32(len(pixels)), np.int32(camera.width),
         scene.faces, scene.h, zbuf, pixels, faces, weights)
    return pixels.get(), faces.get(), weights.get()


def _solve(rows, stride, samples, n, vertex_terms, terms, rhs, prior):
    """Jacobi PCG. All vector work and all three scalar recurrences stay on GPU."""
    cp = cupy()
    x = cp.empty_like(rhs)
    direction = cp.empty_like(rhs)
    action = cp.zeros_like(rhs)
    stats = cp.zeros((4, 4), dtype=cp.float64)
    size = np.int32(n)
    init = (size, np.int32(vertex_terms), np.int32(terms))
    _run("initialize", n, *init, rhs, x, direction, stats, prior)
    # Each iteration uses one sparse A^T A product and three vector sweeps.
    for _ in range(64):
        _run("normal", samples, np.int32(samples), np.int32(stride), np.int32(len(rows)),
             rows, direction, action)
        _run("regularize", n, *init, direction, action, stats)
        _run("advance", n, size, x, rhs, direction, action, stats)
        _run("conjugate", n, size, rhs, direction, action, stats)
        _run("rotate", 1, stats)
    return x


def _check_memory(cp, mesh, views, stride, columns, n):
    # Rows, target and face IDs live through both stages. Projection buffers
    # are released before the four PCG vectors are allocated. This is a lower
    # bound; allocator fragmentation and scan scratch space can add to it.
    matrix = (8 * columns + 16) * stride
    image = max(view.camera.width * view.camera.height for view in views)
    scene = 64 * len(mesh.vertices) + 12 * len(mesh.faces)
    required = matrix + max(scene + 16 * n + 8 * image, 64 * n)
    pool = cp.get_default_memory_pool()
    free = cp.cuda.runtime.memGetInfo()[0] + pool.free_bytes()
    if pool.get_limit():
        free = min(free, pool.get_limit() - pool.used_bytes())
    if required > free:
        raise RuntimeError(f"CUDA appearance needs at least {required / 2**20:.1f} MiB, "
                           f"{free / 2**20:.1f} MiB available. Reduce the texture, "
                           "face or sample budget")


def appearance(mesh, views, background, terms, resolution, max_samples, *,
               decoded=None, colors=None, progress=None):
    """Fit directional vertex colors and optional face grids, returning model and face SSE.

    The seed and sample sequence match the CPU solver. Float32 sparse products
    use atomics, so the final few bits of the solution may vary across runs.
    """
    cp = cupy()
    if not views or terms not in (1, 4) or resolution == 1 or not 0 <= resolution <= 64:
        raise ValueError("Expected training views, 1 or 4 terms and texture size 0 or 2-64")
    if max_samples < len(views):
        raise ValueError("CUDA needs capacity for at least one sample per view")
    prior = np.uint64(0)
    if colors is not None:
        if (colors.shape != mesh.vertices.shape or not np.isfinite(colors).all()
                or colors.min() < 0 or colors.max() > 1):
            raise ValueError("Expected an RGB prior in [0, 1] for each vertex")
        prior = _as_device(colors, cp.float32)
    limit = max(1, max_samples // len(views))
    stride = sum(min(limit, v.camera.width * v.camera.height) for v in views)
    nbase = len(mesh.vertices) * terms
    n = nbase + len(mesh.faces) * resolution**2
    columns = terms * 3 + (4 if resolution else 0)
    if max(n, stride * columns) >= 2**31:
        raise ValueError("CUDA matrix too large. Reduce the face, sample or texture budget")
    _check_memory(cp, mesh, views, stride, columns, n)
    scene = _Scene(mesh)
    # Entries are pairs of (int index, float weight), coefficient-major so
    # consecutive threads read consecutive bytes across an entire warp.
    rows = cp.empty((columns, stride), dtype=cp.uint64)
    target = cp.empty((stride, 3), dtype=cp.float32)
    face = cp.empty(stride, dtype=cp.int32)
    rhs = cp.zeros((n, 4), dtype=cp.float32)
    rng = np.random.default_rng(0)
    samples = 0
    # A streaming caller supplies camera records up front for allocation and
    # decodes only one image at a time. Verify dimensions before kernel access.
    images = views if decoded is None else decoded
    for record, view in zip(views, images, strict=True):
        shape = (record.camera.height, record.camera.width)
        if (view.name != record.name or view.image.shape != (*shape, 3)
                or (view.camera.height, view.camera.width) != shape
                or (view.mask is not None and view.mask.shape != shape)):
            raise ValueError(f"Invalid CUDA RGB image for {view.name}")
        zbuf, pixels = scene.hits(view.camera, view.mask)
        if len(pixels) > limit:
            selected = np.sort(rng.choice(len(pixels), limit, replace=False))
            pixels = pixels[cp.asarray(selected)]
        image = _as_device(view.image, cp.float32)
        _run("assemble", len(pixels), np.int32(len(pixels)), np.int32(view.camera.width),
             scene.faces, scene.h, zbuf, pixels, scene.basis, image, np.int32(terms),
             np.int32(nbase), np.int32(resolution), np.int32(stride), np.int32(samples),
             rows, target, face, rhs, prior)
        if progress:
            progress(view.name, len(pixels))
        samples += len(pixels)
        del zbuf, pixels, image
    del scene
    if not samples:
        raise ValueError("No mesh hits in training images. Check poses, scale and mesh alignment")
    x = _solve(rows, stride, samples, n, nbase, terms, rhs, prior)
    scores = cp.zeros(len(mesh.faces), dtype=cp.float32)
    _run("score", samples, np.int32(samples), np.int32(stride), np.int32(columns), rows,
         x, face, target, scores)
    del rows, target, face, rhs, prior
    # Avoid an extra full-size GPU copy of the interleaved float4 solution.
    # On WDDM the driver can also charge GPU allocations to host commit.
    if stride * columns > 64_000_000:
        cp.get_default_memory_pool().free_all_blocks()
    rgb = np.empty((n, 3), dtype=np.float32)
    for start in range(0, n, 1_000_000):
        part = slice(start, start + 1_000_000)
        cp.ascontiguousarray(x[part, :3]).get(out=rgb[part])
    model = Model(mesh, rgb[:nbase].reshape(-1, terms, 3),
                  rgb[nbase:].reshape(len(mesh.faces), resolution, resolution, 3), background)
    return model, scores.get()
