"""Fit a full survey's directional appearance with bounded decoded image memory."""

import json
from time import perf_counter

from .bake import _load, _views
from .colmap import read_scene
from .cuda import appearance, device_info


def encode(scene, mesh_path, out, *, texture=2, max_samples=None):
    """Use all calibrated photos, with the input vertex colors as the prior."""
    if out.exists() and any(out.iterdir()):
        raise ValueError(f"Output directory must be empty: {out}")
    mesh, colors = _load(mesh_path)
    frames, _ = read_scene(scene, with_points=False)
    if max_samples is None:
        max_samples = max(len(frames), 10 * len(mesh.faces))
    observations = {}

    def record(name, count):
        observations[name] = count
        n = len(observations)
        if n % 100 == 0 or n == len(frames):
            print(f"Processed {n}/{len(frames)} cameras", flush=True)

    device = device_info()
    start = perf_counter()
    model, scores = appearance(mesh, frames, (0, 0, 0), 4, texture, max_samples,
                               decoded=_views(scene, frames, None), colors=colors,
                               progress=record)
    elapsed = perf_counter() - start
    out.mkdir(parents=True, exist_ok=True)
    model.save(out / "model.npz")
    metrics = dict(device=device, vertices=len(mesh.vertices), faces=len(mesh.faces),
                   textures_per_edge=texture, max_samples=max_samples,
                   cameras=len(observations), contributing_cameras=sum(n > 0 for n in observations.values()),
                   selected_pixels=sum(observations.values()), fit_seconds=elapsed,
                   sampled_rgb_squared_error=float(scores.sum(dtype=float)))
    payload = dict(metrics, observations=observations)
    (out / "metrics.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2), flush=True)
    return model
