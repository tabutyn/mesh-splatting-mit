"""Repeatable CPU/CUDA appearance benchmark on the project's synthetic scene."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from . import cuda
from .assets import read_obj
from .colmap import read_scene, read_view
from .demo import BACKGROUND, make_scene
from .fit import _appearance
from .render import render
from .topology import refine


def _fixture(width, face_budget):
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        make_scene(root, width)
        frames, _ = read_scene(root)
        views = [read_view(root, frame, width) for frame in frames]
        mesh = read_obj(root / "seed.obj")
    if face_budget < len(mesh.faces):
        raise ValueError(f"At least {len(mesh.faces)} faces required")
    while len(mesh.faces) < face_budget:
        tri = mesh.vertices[mesh.faces]
        area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
        updated = refine(mesh, area, face_budget)
        if len(updated.faces) == len(mesh.faces):
            break
        mesh = updated
    return mesh, views[:-1], views[-1]


def benchmark(width=384, faces=8192, texture=6, max_samples=250_000, repeats=3):
    """Time complete appearance encodes, including uploads and readback."""
    if width < 32 or repeats < 1 or max_samples < 8 or (texture and not 2 <= texture <= 64):
        raise ValueError("Expected width >=32, repeats >=1, samples >=8, texture 0 or 2-64")
    mesh, train, test = _fixture(width, faces)

    def timed(fn):
        start = perf_counter()
        # Both implementations return host arrays. CUDA .get() synchronizes.
        model, _ = fn(mesh, train, BACKGROUND, 4, texture, max_samples)
        return perf_counter() - start, model

    cpu_first, _ = timed(_appearance)
    gpu_first, _ = timed(cuda.appearance)
    cpu, gpu = [], []
    for _ in range(repeats):
        elapsed, reference = timed(_appearance)
        cpu.append(elapsed)
        elapsed, accelerated = timed(cuda.appearance)
        gpu.append(elapsed)
    a, b = render(reference, test.camera), render(accelerated, test.camera)
    cpu_psnr = -10 * np.log10(np.mean((a - test.image)**2))
    gpu_psnr = -10 * np.log10(np.mean((b - test.image)**2))
    return dict(device=cuda.device_info(), numpy=np.__version__, cupy=cuda.cupy().__version__,
                width=width, height=test.camera.height, views=len(train), faces=len(mesh.faces),
                texture=texture, max_samples=max_samples, cpu_first_seconds=cpu_first,
                cuda_first_seconds=gpu_first, cpu_seconds=cpu, cuda_seconds=gpu,
                median_speedup=float(np.median(cpu) / np.median(gpu)),
                cpu_psnr_db=float(cpu_psnr), cuda_psnr_db=float(gpu_psnr),
                mean_abs_rgb_difference=float(np.mean(abs(a-b))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--width", type=int, default=384)
    parser.add_argument("--faces", type=int, default=8192)
    parser.add_argument("--texture", type=int, default=6)
    parser.add_argument("--max-samples", type=int, default=250_000)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    try:
        result = benchmark(**vars(args))
    except (ValueError, OSError, RuntimeError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
