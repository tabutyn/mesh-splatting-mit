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

    def __init__(self, frames, points, *, depth_range=None):
        self.frames = frames
        if len(frames) < 2:
            raise ValueError("Stereo needs at least two cameras")
        self.depth_range = depth_range
        if depth_range is None:
            self.xyz = np.asarray(list(points.values()), dtype=float)
            if len(points) < 3 or not np.isfinite(self.xyz).all():
                raise ValueError("Supply finite sparse 3D points or --depth-range NEAR FAR")
        else:
            near, far = map(float, depth_range)
            if not 0 < near < far < np.inf:
                raise ValueError("Expected a finite depth range with 0 < near < far")
            self.depth_range = near, far
        self.centers = np.array([f.camera.center for f in frames])
        self.forward = np.array([f.camera.rotation[2] for f in frames])
        self.sizes = np.array([[f.camera.width, f.camera.height] for f in frames])
        self.transforms = np.array([f.camera.intrinsics @ f.camera.rotation for f in frames])

    def _samples(self, i):
        """Return overlap probes and the reference depth bounds in scene units."""
        c = self.frames[i].camera
        if self.depth_range is not None:
            near, far = self.depth_range
            depths = np.geomspace(near, far, 5)
            u, v, z = np.meshgrid(np.linspace(.05, .95, 8) * c.width,
                                  np.linspace(.05, .95, 8) * c.height, depths)
            rays = np.stack(((u-c.cx)/c.fx, (v-c.cy)/c.fy, np.ones_like(z)), axis=-1)
            points = (rays * z[..., None]).reshape(-1, 3) @ c.rotation + c.center
            return points, near, depths[2], far
        x, y, z = c.project(self.xyz).T
        ids = np.flatnonzero((z > 0) & (x >= 0) & (x < c.width*z)
                             & (y >= 0) & (y < c.height*z))
        if len(ids) < 3:
            raise ValueError(f"Insufficient sparse depth support for {self.frames[i].name}. "
                             "Supply --depth-range NEAR FAR")
        low, typical, high = np.quantile(z[ids], [0.01, 0.5, 0.99])
        points = self.xyz[ids[np.linspace(0, len(ids)-1, min(len(ids), 384), dtype=int)]]
        return points, float(low*0.85), typical, float(high*1.15)

    def select(self, i, count):
        points, near, typical, far = self._samples(i)
        delta = self.centers - self.centers[i]
        distance = np.linalg.norm(delta, axis=1) / typical
        alignment = self.forward @ self.forward[i]
        candidates = np.flatnonzero(distance > 1e-6)
        order = np.argsort((distance + 0.3*(1-alignment))[candidates])
        # Estimate overlap by projecting the same world points into each candidate.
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
                return chosen, near, far
        raise ValueError(f"No overlapping distinct camera for {self.frames[i].name}")


def _image_names(path):
    """Accept relative image names, one per line, or a JSON list/mapping."""
    raw = path.read_text(encoding="utf-8-sig")
    if path.suffix.lower() == ".json":
        names = json.loads(raw)
        if isinstance(names, dict):
            names = list(names.values())
        if not isinstance(names, list) or not all(isinstance(n, str) and n for n in names):
            raise ValueError(f"Expected a JSON list or mapping of image names in {path}")
        return set(names)
    return {line.strip() for line in raw.splitlines() if line.strip()}


def sweep(scene: Path, output: Path, *, max_side=512, planes=128, supports=4,
          backend="cpu", use_masks=True, exclude=(), references=None, depth_range=None):
    """Write named depths for selected references, drawing supports from training views.

    Exclusions apply to both reference and support cameras. Archive indices
    always refer to the original name-sorted scene, even for partial sweeps.
    """
    if min(max_side, supports) < 1:
        raise ValueError("Use positive image size and support count")
    original, points = read_scene(scene, with_points=depth_range is None)
    names = {f.name for f in original}
    exclude = {exclude} if isinstance(exclude, str) else set(exclude)
    if references is None:
        references = names-exclude
    else:
        references = {references} if isinstance(references, str) else set(references)
    if (exclude | references) - names:
        raise ValueError("Unknown camera in reference or exclusion list")
    if exclude & references:
        raise ValueError("A reference camera cannot also be excluded")
    if not references:
        raise ValueError("Expected at least one reference image")
    source_ids = np.array([i for i, f in enumerate(original) if f.name not in exclude], np.int32)
    frames = [original[i] for i in source_ids]
    pairs = Pairs(frames, points, depth_range=depth_range)
    output.mkdir(parents=True, exist_ok=True)
    if any(output.glob("*.npz")) or (output / "depths.json").exists():
        raise ValueError("Use an empty output directory to avoid mixing stereo runs")

    @lru_cache(maxsize=32)
    def load(index):
        return read_view(scene, frames[index], max_side, use_masks)

    start = time.perf_counter()
    rows = []
    for i, frame in enumerate(frames):
        if frame.name not in references:
            continue
        indices, near, far = pairs.select(i, supports)
        reference = load(i)
        others = [load(int(j)) for j in indices]
        depth, confidence = estimate(reference, others, near, far, planes=planes, backend=backend)
        path = output / f"{source_ids[i]:06d}.npz"
        temporary = path.with_suffix(".part")
        with temporary.open("wb") as stream:
            np.savez(stream, name=frame.name, depth=depth, confidence=confidence,
                     neighbors=[v.name for v in others], neighbor_indices=source_ids[indices],
                     near=near, far=far)
        temporary.replace(path)
        rows.append(dict(name=frame.name, file=path.name, supports=source_ids[indices].tolist(),
                         neighbors=[v.name for v in others],
                         valid=int(np.count_nonzero(depth)), pixels=depth.size,
                         near=near, far=far))
        if len(rows) in (1, 5, len(references)) or len(rows) % 25 == 0:
            print(f"Depth {len(rows)}/{len(references)} in {time.perf_counter()-start:.1f}s",
                  flush=True)
    summary = dict(max_side=max_side, backend=backend, planes=planes, supports=supports,
                   use_masks=use_masks, seconds=time.perf_counter()-start, frames=rows,
                   excluded=sorted(exclude), training_views=len(frames))
    (output / "depths.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scene", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--max-side", type=int, default=512)
    p.add_argument("--planes", type=int, default=128)
    p.add_argument("--supports", type=int, default=4)
    p.add_argument("--depth-range", type=float, nargs=2, metavar=("NEAR", "FAR"),
                   help="Search this camera-Z interval in scene units instead of using sparse points")
    p.add_argument("--backend", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--no-masks", action="store_true")
    p.add_argument("--exclude-file", type=Path,
                   help="Exclude named cameras from both references and stereo supports")
    p.add_argument("--reference-file", type=Path,
                   help="Only reconstruct listed images (one name per line or JSON list/mapping)")
    args = p.parse_args()
    try:
        sweep(args.scene, args.out, max_side=args.max_side, planes=args.planes,
              supports=args.supports, backend=args.backend, use_masks=not args.no_masks,
              depth_range=args.depth_range,
              exclude=_image_names(args.exclude_file) if args.exclude_file else (),
              references=_image_names(args.reference_file) if args.reference_file else None)
    except (OSError, ValueError, RuntimeError) as e:
        p.error(str(e))


if __name__ == "__main__":
    main()
