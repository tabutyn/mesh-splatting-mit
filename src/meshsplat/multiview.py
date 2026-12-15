"""Stream calibrated photo pairs through the plane sweep, one reference at a time."""

import argparse
from functools import lru_cache
import json
from pathlib import Path
import time

import numpy as np

from .colmap import read_scene, read_view
from .stereo import estimate


class Pairs:
    """Select views using shared frusta and parallax, even without feature tracks."""

    def __init__(self, frames, points):
        self.frames = frames
        self.xyz = np.asarray(list(points.values()), dtype=float)
        if len(frames) < 2 or len(points) < 3 or not np.isfinite(self.xyz).all():
            raise ValueError("Stereo needs multiple cameras and finite sparse 3D points")
        self.centers = np.array([f.camera.center for f in frames])
        self.forward = np.array([f.camera.rotation[2] for f in frames])
        self.sizes = np.array([[f.camera.width, f.camera.height] for f in frames])
        self.transforms = np.array([f.camera.intrinsics @ f.camera.rotation for f in frames])

    def select(self, i, count):
        c = self.frames[i].camera
        x, y, z = c.project(self.xyz).T
        ids = np.flatnonzero((z > 0) & (x >= 0) & (x < c.width*z)
                             & (y >= 0) & (y < c.height*z))
        if len(ids) < 3:
            raise ValueError(f"Insufficient sparse depth support for {self.frames[i].name}")
        low, typical, high = np.quantile(z[ids], [0.01, 0.5, 0.99])
        delta = self.centers - self.centers[i]
        distance = np.linalg.norm(delta, axis=1) / typical
        alignment = self.forward @ self.forward[i]
        candidates = np.flatnonzero(distance > 1e-6)
        order = np.argsort((distance + 0.3*(1-alignment))[candidates])
        # Estimate overlap by projecting the same world points into each candidate.
        points = self.xyz[ids[np.linspace(0, len(ids)-1, min(len(ids), 384), dtype=int)]]
        for k in range(0, len(candidates), 48):
            j = candidates[order[k:k+48]]
            other = points[None] - self.centers[j, None]
            h = other @ self.transforms[j].transpose(0, 2, 1)
            valid = ((h[..., 2] > 0) & (h[..., :2] >= 0).all(axis=2)
                     & (h[..., :2] < h[..., 2:] * self.sizes[j, None]).all(axis=2))
            overlap = valid.mean(axis=1)
            # A moderate lateral baseline disambiguates depth with less occlusion.
            lateral = np.linalg.norm(np.cross(delta[j], self.forward[i]), axis=1) / typical
            quality = np.minimum(lateral/0.09, 1) / (1 + (distance[j]/0.32)**2)
            score = overlap * (0.08+quality) * (1.1+alignment[j])
            ranked = np.argsort(-score)
            chosen = j[ranked[overlap[ranked] > 0.01][:count]]
            if len(chosen):
                return chosen, float(low*0.85), float(high*1.15)
        raise ValueError(f"No overlapping distinct camera for {self.frames[i].name}")


def sweep(scene: Path, output: Path, *, max_side=512, planes=128, supports=4,
          backend="cpu", use_masks=True):
    """Write one atomic, named depth/confidence pair for every sorted input view."""
    if min(max_side, supports) < 1:
        raise ValueError("Use positive image size and support count")
    frames, points = read_scene(scene)
    pairs = Pairs(frames, points)
    output.mkdir(parents=True, exist_ok=True)
    if any(output.glob("*.npz")) or (output / "depths.json").exists():
        raise ValueError("Use an empty output directory to avoid mixing stereo runs")

    @lru_cache(maxsize=32)
    def load(index):
        return read_view(scene, frames[index], max_side, use_masks)

    start = time.perf_counter()
    rows = []
    for i, frame in enumerate(frames):
        indices, near, far = pairs.select(i, supports)
        reference = load(i)
        others = [load(int(j)) for j in indices]
        depth, confidence = estimate(reference, others, near, far, planes=planes, backend=backend)
        path = output / f"{i:06d}.npz"
        temporary = path.with_suffix(".part")
        with temporary.open("wb") as stream:
            np.savez(stream, name=frame.name, depth=depth, confidence=confidence,
                     neighbors=[v.name for v in others], neighbor_indices=indices.astype(np.int32),
                     near=near, far=far)
        temporary.replace(path)
        rows.append(dict(name=frame.name, file=path.name, supports=indices.tolist(),
                         valid=int(np.count_nonzero(depth)), pixels=depth.size,
                         near=near, far=far))
        if i == 0 or (i+1) % 50 == 0 or i+1 == len(frames):
            print(f"Depth {i+1}/{len(frames)} in {time.perf_counter()-start:.1f}s", flush=True)
    summary = dict(max_side=max_side, backend=backend, planes=planes, supports=supports,
                   use_masks=use_masks, seconds=time.perf_counter()-start, frames=rows)
    (output / "depths.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scene", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--max-side", type=int, default=512)
    p.add_argument("--planes", type=int, default=128)
    p.add_argument("--supports", type=int, default=4)
    p.add_argument("--backend", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--no-masks", action="store_true")
    args = p.parse_args()
    try:
        sweep(args.scene, args.out, max_side=args.max_side, planes=args.planes,
              supports=args.supports, backend=args.backend, use_masks=not args.no_masks)
    except (OSError, ValueError, RuntimeError) as e:
        p.error(str(e))


if __name__ == "__main__":
    main()
