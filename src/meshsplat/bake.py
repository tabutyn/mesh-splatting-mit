"""Bake calibrated multiview photographs onto an arbitrary oriented triangle mesh."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import struct
import time

import numpy as np
from PIL import Image

from .bake_export import Surface, asset_name, export_obj, pages, save_glb
from .colmap import read_scene, read_view
from .core import Mesh
from .raster import rasterize


def mesh_fingerprint(vertices, faces):
    """Bind the chart order to the source XYZ and indices before export."""
    vertices, faces = np.asarray(vertices), np.asarray(faces)
    if (vertices.ndim != 2 or vertices.shape[1] != 3 or not len(vertices)
            or vertices.dtype.kind not in "fiu" or faces.ndim != 2
            or faces.shape[1] != 3 or not len(faces) or faces.dtype.kind not in "iu"):
        raise ValueError("Expected numeric XYZ positions and integer triangle indices")
    if faces.min() < 0 or faces.max() >= len(vertices):
        raise ValueError("Triangle index outside the source mesh")
    digest = hashlib.sha256(b"meshsplat-source-mesh-v1\0")
    digest.update(struct.pack("<QQ", len(vertices), len(faces)))
    for values, dtype in ((vertices, "<f8"), (faces, "<u8")):
        for start in range(0, len(values), 65536):
            block = values[start:start+65536]
            canonical = np.ascontiguousarray(block, dtype=dtype)
            if canonical.dtype.kind == "f" and not np.isfinite(canonical).all():
                raise ValueError("Expected finite source positions")
            digest.update(canonical)
    return digest.hexdigest()


@dataclass
class _Samples:
    points: np.ndarray
    normals: np.ndarray
    colors: np.ndarray


def _edges(mesh):
    """Deduplicate undirected edges without sorting a large array of triples."""
    n = len(mesh.vertices)
    keys = np.empty(mesh.faces.shape, dtype=np.int64)
    for j in range(3):
        a, b = mesh.faces[:, j], mesh.faces[:, (j + 1) % 3]
        keys[:, j] = np.minimum(a, b) * n + np.maximum(a, b)
    unique, inv = np.unique(keys.ravel(), return_inverse=True)
    return np.column_stack((unique // n, unique % n)).astype(np.int32), inv.reshape(-1, 3).astype(np.int32)


def _normals(mesh):
    result = np.zeros_like(mesh.vertices)
    for lo in range(0, len(mesh.faces), 100_000):
        f = mesh.faces[lo:lo + 100_000]
        x, y, z = mesh.vertices[f].transpose(1, 0, 2)
        area = np.cross(y - x, z - x)
        for col in f.T:
            np.add.at(result, col, area)
    result /= np.maximum(np.linalg.norm(result, axis=1, keepdims=True), 1e-30)
    return result.astype(np.float32)


def _inside(s):
    return [(u, v) for v in range(1, s) for u in range(1, s - v)]


def _lattice(mesh, colors, resolution):
    """Store each vertex and edge sample once, regardless of face incidence."""
    s = resolution - 1
    edges, edge_ids = _edges(mesh)
    inner = _inside(s)
    nv = len(mesh.vertices)
    first_inner = nv + (s - 1) * len(edges)
    n = first_inner + len(inner) * len(mesh.faces)
    if n > 100_000_000:
        raise ValueError("Too many surface samples. Reduce --resolution or split the mesh")
    samples = _Samples(*(np.empty((n, 3), dtype=np.float32) for _ in range(3)))
    values = (samples.points, samples.normals, samples.colors)
    samples.points[:nv] = mesh.vertices
    samples.normals[:nv] = _normals(mesh)
    samples.colors[:nv] = colors
    for lo in range(0, len(edges), 100_000):
        a, b = edges[lo:lo + 100_000].T
        for k in range(1, s):
            start = nv + (k - 1) * len(edges) + lo
            for data in values:
                data[start:start + len(a)] = ((s - k) * data[a] + k * data[b]) / s
    for lo in range(0, len(mesh.faces), 100_000):
        a, b, c = mesh.faces[lo:lo + 100_000].T
        for k, (u, v) in enumerate(inner):
            start = first_inner + k * len(mesh.faces) + lo
            for data in values:
                data[start:start + len(a)] = ((s - u - v) * data[a] + u * data[b] + v * data[c]) / s
    for lo in range(nv, n, 250_000):
        normals = samples.normals[lo:lo + 250_000]
        normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-20)
    # This scale only caps the relative preference for close cameras.
    idx = edges[::max(1, len(edges) // 100_000)]
    pitch = np.median(np.linalg.norm(mesh.vertices[idx[:, 0]] - mesh.vertices[idx[:, 1]], axis=1)) / s
    if not pitch > 0:
        raise ValueError("Mesh has zero-length edges")
    return samples, float(pitch), edge_ids, len(edges)


def _chart_indices(mesh, edge_ids, n_edges, resolution, lo, hi):
    """Map the right triangle's barycentric lattice to shared sample indices."""
    s = resolution - 1
    f = mesh.faces[lo:hi]
    nv = len(mesh.vertices)
    for j, (x, y) in enumerate(((0, 0), (s, 0), (0, s))):
        yield x, y, f[:, j]
        for k in range(1, s):
            u, v = ((k, 0), (s - k, k), (0, s - k))[j]
            step = np.where(f[:, j] < f[:, (j + 1) % 3], k, s - k)
            yield u, v, nv + (step - 1) * n_edges + edge_ids[lo:hi, j]
    start = nv + (s - 1) * n_edges
    for k, (u, v) in enumerate(_inside(s)):
        yield u, v, start + len(mesh.faces) * k + np.arange(lo, hi)


def _pack(mesh, rgb, counts, edge_ids, n_edges, resolution):
    """Extrude chart borders. Predict the first outside row for diagonal filtering."""
    textures, coverage = [], []
    observed, multi = 0, 0
    size = resolution + 2
    s = resolution - 1
    for start, count, w, h in pages(len(mesh.faces), resolution):
        atlas = np.zeros((h, w, 3), dtype=np.uint8)
        mask = np.zeros((h, w), dtype=np.uint8)
        cols = w // size
        for base in range(0, count, 32_000):
            ids = np.arange(base, min(base + 32_000, count))
            x, y = (ids % cols) * size + 1, (ids // cols) * size + 1
            lo = start + base
            for u, v, selected in _chart_indices(mesh, edge_ids, n_edges, resolution, lo, lo + len(ids)):
                atlas[y + v, x + u] = rgb[selected]
                valid = counts[selected]
                mask[y + v, x + u] = np.where(valid > 0, 255, 80)
                observed += np.count_nonzero(valid)
                multi += np.count_nonzero(valid > 1)
            # Extrapolate across the hypotenuse so a bilinear lookup on this
            # edge reproduces the same two endpoint colors from either face.
            for u in range(1, s + 1):
                v = s + 1 - u
                a = atlas[y + v - 1, x + u].astype(np.int16)
                b = atlas[y + v, x + u - 1]
                c = atlas[y + v - 1, x + u - 1]
                atlas[y + v, x + u] = (a + b - c).clip(0, 255)
            for t in range(s + 1):
                atlas[y - 1, x + t] = atlas[y, x + t]
                atlas[y + t, x - 1] = atlas[y + t, x]
            atlas[y - 1, x - 1] = atlas[y, x]
            atlas[y + s + 1, x] = atlas[y + s, x]
            atlas[y, x + s + 1] = atlas[y, x + s]
        textures.append(Image.fromarray(atlas))
        coverage.append(Image.fromarray(mask))
    return Surface(mesh, resolution, textures), coverage, int(observed), int(multi)


def _depth(mesh, camera):
    pixel, face, bary = rasterize(mesh, camera)
    depth = np.full(camera.width * camera.height, np.inf, dtype=np.float32)
    z = camera.project(mesh.vertices)[:, 2]
    depth[pixel] = np.einsum("ij,ij->i", bary, z[mesh.faces[face]])
    return depth.reshape(camera.height, camera.width)


def _integrate(samples, mesh, view, pitch, accum, weight, count):
    camera = view.camera
    depth = _depth(mesh, camera)
    center = camera.center.astype(np.float32)
    projection = (camera.intrinsics @ camera.rotation).astype(np.float32)
    focal = min(camera.fx, camera.fy)
    accepted = 0
    for lo in range(0, len(samples.points), 150_000):
        pts = samples.points[lo:lo + 150_000]
        h = (pts - center) @ projection.T
        u, v, z = h.T
        u, v = u / np.maximum(z, 1e-6), v / np.maximum(z, 1e-6)
        keep = (z >= 1e-6) & (u >= 0.5) & (v >= 0.5)
        keep &= (u < camera.width - 0.5) & (v < camera.height - 0.5)
        ids = np.flatnonzero(keep) + lo
        if not len(ids):
            continue
        u, v, z = u[keep], v[keep], z[keep]
        x, y = (u - 0.5).astype(int), (v - 0.5).astype(int)
        delta = center - samples.points[ids]
        inv_dist = 1 / np.linalg.norm(delta, axis=1)
        cosine = np.einsum("ij,ij->i", delta, samples.normals[ids]) * inv_dist
        nearest = np.minimum.reduce((depth[y, x], depth[y, x+1], depth[y+1, x], depth[y+1, x+1]))
        tolerance = 1.5 * z / (focal * np.maximum(cosine, 0.15))
        valid = np.isfinite(nearest) & (z - nearest <= tolerance) & (cosine > 0.08)
        if view.mask is not None:
            valid &= view.mask[y, x] & view.mask[y, x+1] & view.mask[y+1, x] & view.mask[y+1, x+1]
        ids = ids[valid]
        x, y, u, v = x[valid], y[valid], u[valid], v[valid]
        du, dv = (u - 0.5 - x)[:, None], (v - 0.5 - y)[:, None]
        image = view.image
        a = image[y, x] * (1 - du) + image[y, x+1] * du
        b = image[y+1, x] * (1 - du) + image[y+1, x+1] * du
        color = a * (1 - dv) + b * dv
        diff = np.mean(np.abs(color - samples.colors[ids]), axis=1)
        edge = np.minimum.reduce((u, camera.width - u, v, camera.height - v))
        border = np.minimum(1, edge / (0.12 * min(camera.width, camera.height)))
        strength = cosine[valid] * np.minimum(4, pitch * focal * inv_dist[valid])
        w = strength**4 * border**2 / (1 + (diff / 0.22)**2)
        accum[ids] += color * w[:, None]
        weight[ids] += w
        count[ids] += 1
        accepted += len(ids)
    return accepted


def _integrate_views(mesh, samples, views, pitch, progress):
    accum = np.zeros_like(samples.colors)
    weights = np.zeros(len(accum), dtype=np.float32)
    count = np.zeros(len(accum), dtype=np.uint32)
    used, total = 0, 0
    for total, view in enumerate(views, 1):
        hits = _integrate(samples, mesh, view, pitch, accum, weights, count)
        used += int(hits > 0)
        if progress:
            progress(total, hits)
    return accum, weights, count, used, total



def bake(mesh, colors, views, *, resolution=4, progress=None, backend="cpu"):
    """Fuse surface color from calibrated masked photos with opaque visibility."""
    if backend == "cuda":
        from .gpu_bake import integrate_views
    elif backend == "cpu":
        integrate_views = _integrate_views
    else:
        raise ValueError("Expected backend cpu or cuda")
    colors = np.asarray(colors, dtype=np.float32)
    if (colors.shape != mesh.vertices.shape or not np.isfinite(colors).all() or
            colors.min() < 0 or colors.max() > 1):
        raise ValueError("Provide one finite fallback RGB value per vertex in [0,1]")
    if not 2 <= resolution <= 64:
        raise ValueError("Use 2 to 64 samples per triangle edge")
    samples, pitch, edge_ids, n_edges = _lattice(mesh, colors, resolution)
    accum, weights, count, used, total = integrate_views(mesh, samples, views, pitch, progress)
    if not used:
        raise ValueError("No valid projections. Check calibration, masks and outward face winding")
    for lo in range(0, len(count), 200_000):
        section = slice(lo, lo + 200_000)
        w = weights[section, None]
        np.divide(accum[section], w, out=samples.colors[section], where=w > 0)
    rgb = np.rint(samples.colors.clip(0, 1) * 255).astype(np.uint8)
    del samples, accum, weights
    surface, coverage, observed, multi = _pack(mesh, rgb, count, edge_ids, n_edges, resolution)
    n = len(mesh.faces) * resolution * (resolution + 1) // 2
    stats = dict(backend=backend, resolution=resolution, pages=[list(i.size) for i in surface.textures],
                 cameras=total, contributing_cameras=used, surface_texels=n, observed_texels=observed,
                 photo_coverage=observed / n, multiview_coverage=multi / n,
                 unique_samples=len(count), accepted_samples=int(count.sum()))
    return surface, coverage, stats


def _load(path):
    with np.load(path, allow_pickle=False) as data:
        vertices, faces = data["vertices"], data["faces"]
        if vertices.dtype.kind not in "fiu" or faces.dtype.kind not in "iu":
            raise ValueError("Expected numeric XYZ positions and integer triangle indices")
        return Mesh(vertices, faces), data["colors"]


def _views(scene, frames, size):
    """Overlap one photo decode with projection without caching the dataset."""
    with ThreadPoolExecutor(max_workers=1) as executor:
        previous = None
        for frame in frames:
            current = executor.submit(read_view, scene, frame, size)
            if previous is not None:
                yield previous.result()
            previous = current
        if previous is not None:
            yield previous.result()


def run(scene, source, out, *, resolution=4, names=None, scale=1.0,
        offset=(0, 0, 0), max_image_size=None, backend="cpu"):
    """Bake in the calibrated frame, then optionally scale and translate for export."""
    if out.exists() and any(out.iterdir()):
        raise ValueError(f"Output directory must be empty: {out}")
    if not np.isfinite(scale) or scale <= 0 or np.shape(offset) != (3,) or not np.isfinite(offset).all():
        raise ValueError("Expected a positive scale and finite offset")
    if max_image_size is not None and max_image_size < 2:
        raise ValueError("Expected input image size of at least 2 pixels")
    start = time.perf_counter()
    frames, _ = read_scene(scene, with_points=False)
    if names is not None:
        names = set(names)
        frames = [f for f in frames if f.name in names]
        if len(frames) != len(names):
            raise ValueError("One or more requested cameras were not found")
    mesh, colors = _load(source)
    fingerprint = mesh_fingerprint(mesh.vertices, mesh.faces)

    def progress(n, hits):
        if n % 25 == 0 or n == len(frames):
            print(f"{n}/{len(frames)} cameras, {hits} samples in last image, "
                  f"{time.perf_counter() - start:.1f} s", flush=True)

    surface, coverage, stats = bake(mesh, colors, _views(scene, frames, max_image_size),
                                    resolution=resolution, progress=progress, backend=backend)
    surface.mesh = Mesh(mesh.vertices * scale + offset, mesh.faces)
    out.mkdir(exist_ok=True, parents=True)
    for i, (atlas, mask) in enumerate(zip(surface.textures, coverage)):
        atlas.save(out / asset_name("albedo", i), compress_level=3)
        mask.save(out / asset_name("coverage", i), compress_level=3)
    save_glb(surface, out / "combined.glb")
    export_obj(surface, out / "mesh.obj")
    stats.update(vertices=len(mesh.vertices), triangles=len(mesh.faces), scale=float(scale),
                 sourceMeshSha256=fingerprint,
                 offset=list(offset), elapsed_seconds=time.perf_counter() - start)
    (out / "bake.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(stats), flush=True)
    return surface


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=Path, help="calibrated pinhole COLMAP dataset")
    parser.add_argument("mesh", type=Path, help="oriented NPZ mesh with vertices, faces and colors")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resolution", type=int, default=4, help="samples along each triangle edge")
    parser.add_argument("--backend", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--max-image-size", type=int)
    parser.add_argument("--images", type=Path, help="one exact image name per line")
    parser.add_argument("--scale", type=float, default=1.0)
    parser.add_argument("--offset", nargs=3, type=float, default=(0, 0, 0))
    args = parser.parse_args()
    try:
        names = args.images.read_text(encoding="utf-8").splitlines() if args.images else None
        run(args.scene, args.mesh, args.out, resolution=args.resolution, names=names,
            max_image_size=args.max_image_size, scale=args.scale, offset=args.offset,
            backend=args.backend)
    except (ValueError, OSError, KeyError, RuntimeError, ImportError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
