"""Bake calibrated photos into a continuous UV map for Y-up terrain meshes."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation, minimum_filter

from .bake_export import Surface, export_obj, save_glb
from .colmap import read_scene, read_view
from .core import Mesh


@dataclass
class _Samples:
    pixels: np.ndarray
    points: np.ndarray
    normals: np.ndarray
    colors: np.ndarray
    centers: np.ndarray
    half_size: np.ndarray
    ranges: np.ndarray

    def project(self, camera):
        """Reject whole atlas blocks outside the camera's four side planes."""
        r = camera.rotation
        p = camera.intrinsics @ r
        planes = np.array([p[0], p[1], camera.width * p[2] - p[0],
                           camera.height * p[2] - p[1]], dtype=np.float32)
        center = camera.center.astype(np.float32)
        visible = ((self.centers - center) @ planes.T + self.half_size @ np.abs(planes.T) >= 0)
        blocks = self.ranges[np.all(visible, axis=1)]
        if not len(blocks):
            return
        # Keep temporary buffers small even for high, wide-angle cameras.
        for piece in range(0, len(blocks), 64):
            starts, sizes = blocks[piece:piece + 64].T
            offsets = starts - np.cumsum(sizes) + sizes
            ids = np.arange(sizes.sum()) + np.repeat(offsets, sizes)
            h = (self.points[ids] - center) @ p.T.astype(np.float32)
            u, v, z = h.T
            ok = (z > 1e-8) & (u >= 0.5 * z) & (v >= 0.5 * z)
            ok &= (u < (camera.width - 0.5) * z) & (v < (camera.height - 0.5) * z)
            if ok.any():
                yield ids[ok], h[ok]


def _uv_layout(vertices, side, axis):
    """An orthographic chart with isotropic texel spacing, in PNG row order."""
    z = np.array(axis, dtype=float)
    if z.shape != (2,) or not np.isfinite(z).all() or np.linalg.norm(z) < 1e-12:
        raise ValueError("Expected a nonzero horizontal direction")
    if not 16 <= side <= 8192:
        raise ValueError("Atlas long edge must be between 16 and 8192")
    z /= np.linalg.norm(z)
    xz = vertices[:, (0, 2)] @ np.array([[z[1], z[0]], [-z[0], z[1]]])
    extent = np.ptp(xz, axis=0)
    if min(extent) <= 0:
        raise ValueError("Terrain must span both X and Z")
    pitch = extent.max() / (side - 9)
    uv = (xz - xz.min(axis=0)) / pitch + 4.5
    width, height = np.rint(np.ceil(extent / pitch - 1e-8) + 9).astype(int)
    return uv, int(width), int(height), pitch


def _raster(mesh, uv, width, height):
    """One affine face hit per texel. Only single-valued heightfields qualify."""
    tri = uv[mesh.faces]
    a = tri[:, 0]
    mat = tri[:, 1:] - a[:, None]
    if np.any(np.abs(np.linalg.det(mat)) < 1e-12):
        raise ValueError("Vertical or degenerate face in the XZ chart")
    inv = np.linalg.inv(mat)
    start = np.floor(tri.min(axis=1)).astype(int)
    w, h = (np.ceil(tri.max(axis=1)).astype(int) - start).T
    end = np.cumsum(w * h, dtype=np.int64)
    hit = np.full(width * height, -1, dtype=np.int32)
    for lo in range(0, end[-1], 250_000):
        seq = np.arange(lo, min(end[-1], lo + 250_000))
        f = np.searchsorted(end, seq, side="right")
        local = seq - end[f] + w[f] * h[f]
        x, y = start[f, 0] + local % w[f], start[f, 1] + local // w[f]
        st = np.einsum("ni,nij->nj", np.c_[x + 0.5, y + 0.5] - a[f], inv[f])
        keep = (st >= -1e-7).all(axis=1) & (st.sum(axis=1) <= 1 + 1e-7)
        hit[y[keep] * width + x[keep]] = f[keep]
    pixels = np.flatnonzero(hit >= 0)
    if not len(pixels):
        raise ValueError("No chart coverage. Increase the atlas resolution")
    block = pixels // width // 64 * ((width + 63) // 64) + (pixels % width) // 64
    order = np.argsort(block, kind="stable")
    starts = np.flatnonzero(np.r_[True, np.diff(block[order]) != 0])
    ranges = np.column_stack((starts, np.diff(np.r_[starts, len(order)])))
    return pixels[order], hit, a, inv, ranges


def _samples(mesh, colors, uv, width, height):
    pixels, hit, a, inv, ranges = _raster(mesh, uv, width, height)
    v0, v1, v2 = mesh.vertices[mesh.faces].transpose(1, 0, 2)
    normal = np.cross(v1 - v0, v2 - v0)
    normal[normal[:, 1] < 0] *= -1
    smooth = np.zeros_like(mesh.vertices)
    for corners in mesh.faces.T:
        np.add.at(smooth, corners, normal)
    smooth /= np.maximum(np.linalg.norm(smooth, axis=1, keepdims=True), 1e-20)
    positions = np.empty((len(pixels), 3), dtype=np.float32)
    normals, bases = np.empty_like(positions), np.empty_like(positions)
    for start in range(0, len(pixels), 150_000):
        section = slice(start, start + 150_000)
        ids = pixels[section]
        face = hit[ids]
        xy = np.column_stack((ids % width, ids // width)) + 0.5
        st = np.einsum("ni,nij->nj", xy - a[face], inv[face])
        bary = np.column_stack((1 - st.sum(axis=1), st))
        corners = mesh.faces[face]
        for src, dst in ((mesh.vertices, positions), (smooth, normals), (colors, bases)):
            dst[section] = np.einsum("ni,nij->nj", bary, src[corners])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-20)
    lo = np.minimum.reduceat(positions, ranges[:, 0], axis=0)
    hi = np.maximum.reduceat(positions, ranges[:, 0], axis=0)
    return _Samples(pixels, positions, normals, bases, (lo + hi) / 2, (hi - lo) / 2, ranges)


def _sample_image(image, u, v):
    u, v = u - 0.5, v - 0.5
    x, y = u.astype(np.int32), v.astype(np.int32)
    du = (u - x).astype(np.float32)[:, None]
    dv = (v - y).astype(np.float32)[:, None]
    a = image[y, x] * (1 - du) + image[y, x + 1] * du
    b = image[y + 1, x] * (1 - du) + image[y + 1, x + 1] * du
    return a * (1 - dv) + b * dv


def _integrate(samples, view, pitch, accum, weight, count):
    c = view.camera
    # Splat surface samples into a conservative low-resolution camera depth
    # buffer. Include masked and back-facing samples as possible occluders.
    cell = max(1, c.width // 320)
    depth = np.full(((c.height + cell - 1) // cell, (c.width + cell - 1) // cell),
                    np.inf, dtype=np.float32)
    pieces = []
    for ids, h in samples.project(c):
        z = h[:, 2].copy()
        uv = h[:, :2] / z[:, None]
        np.minimum(uv, [c.width - 0.501, c.height - 0.501], out=uv)
        x, y = (uv / cell).astype(np.int32).T
        np.minimum.at(depth, (y, x), z)
        pieces.append((ids, uv, z))
    depth = minimum_filter(depth, size=3)
    accepted = 0
    for ids, uv, z in pieces:
        x, y = (uv / cell).astype(np.int32).T
        tolerance = np.maximum(2 * pitch, 3 * cell * z / min(c.fx, c.fy))
        valid = (z - depth[y, x]) <= tolerance
        if view.mask is not None:
            u, v = (uv - 0.5).astype(np.int32).T
            valid &= view.mask[v, u] & view.mask[v, u + 1]
            valid &= view.mask[v + 1, u] & view.mask[v + 1, u + 1]
        ids, uv = ids[valid], uv[valid]
        delta = c.center.astype(np.float32) - samples.points[ids]
        dist = np.linalg.norm(delta, axis=1)
        cosine = np.einsum("ij,ij->i", delta, samples.normals[ids]) / dist
        front = cosine > 0.08
        if not front.any():
            continue
        ids, uv = ids[front], uv[front]
        u, v = uv.T
        edge = np.minimum(np.minimum(u, c.width - u), np.minimum(v, c.height - v))
        border = np.minimum(1, edge / (0.12 * min(c.width, c.height)))
        density = np.minimum(4, (pitch * min(c.fx, c.fy)) / dist[front])
        # Favor nearby, face-on observations. Feather frame boundaries and
        # downweight strong disagreement with the mesh's low-frequency color.
        color = _sample_image(view.image, u, v)
        diff = np.mean(np.abs(color - samples.colors[ids]), axis=1)
        w = (cosine[front] * density)**4 * border**2 / (1 + (diff / 0.22)**2)
        accum[ids] += color * w[:, None]
        weight[ids] += w
        count[ids] += 1
        accepted += len(ids)
    return accepted


def _gutter(image, active, radius=4):
    """Extrude colors over empty chart edges for bilinear and mip filtering."""
    for _ in range(radius):
        y, x = np.nonzero(binary_dilation(active) & ~active)
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            sy, sx = np.clip(y + dy, 0, active.shape[0] - 1), np.clip(x + dx, 0, active.shape[1] - 1)
            keep = active[sy, sx]
            image[y[keep], x[keep]] = image[sy[keep], sx[keep]]
        active[y, x] = True


def _integrate_views(samples, views, pitch, progress):
    accum = np.zeros_like(samples.colors)
    weights = np.zeros(len(accum), dtype=np.float32)
    count = np.zeros(len(accum), dtype=np.uint32)
    used, total = 0, 0
    for total, view in enumerate(views, 1):
        hits = _integrate(samples, view, pitch, accum, weights, count)
        used += int(hits > 0)
        if progress:
            progress(total, hits)
    return accum, weights, count, used, total


def bake(mesh, colors, views, *, side=4096, axis=(0, 1), progress=None, backend="cpu"):
    """Fuse an iterable of masked RGB views. Returns surface, coverage and stats."""
    if backend == "cuda":
        from .gpu_bake import integrate_views
    elif backend == "cpu":
        integrate_views = _integrate_views
    else:
        raise ValueError("Expected backend cpu or cuda")
    colors = np.asarray(colors, dtype=np.float32)
    if (colors.shape != mesh.vertices.shape or not np.isfinite(colors).all() or
            colors.min() < 0 or colors.max() > 1):
        raise ValueError("Provide one finite RGB fallback in [0,1] per vertex")
    uv, width, height, pitch = _uv_layout(mesh.vertices, side, axis)
    samples = _samples(mesh, colors, uv, width, height)
    accum, weights, count, used, total = integrate_views(samples, views, pitch, progress)
    if not used:
        raise ValueError("No valid photo projections. Check mesh coordinates, cameras and masks")
    valid = weights > 0
    np.divide(accum, weights[:, None], out=samples.colors, where=valid[:, None])
    atlas = np.zeros((height, width, 3), dtype=np.uint8)
    atlas.reshape(-1, 3)[samples.pixels] = np.rint(samples.colors.clip(0, 1) * 255).astype(np.uint8)
    coverage = np.zeros((height, width), dtype=np.uint8)
    coverage.flat[samples.pixels] = np.where(valid, 255, 80)
    _gutter(atlas, coverage != 0)
    stats = dict(backend=backend, width=width, height=height, scene_units_per_texel=float(pitch),
                 cameras=total, contributing_cameras=used, surface_texels=len(accum),
                 observed_texels=int(valid.sum()), photo_coverage=float(np.mean(valid)),
                 multiview_coverage=float(np.mean(count > 1)), accepted_samples=int(count.sum()))
    return Surface(mesh, uv / [width, height], Image.fromarray(atlas)), coverage, stats


def _load(path):
    with np.load(path, allow_pickle=False) as data:
        return Mesh(data["vertices"], data["faces"]), data["colors"]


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


def run(scene, source, out, *, side=4096, axis=(0, 1), names=None, scale=1.0,
        offset=(0, 0, 0), max_image_size=None, backend="cpu"):
    """Bake a mesh NPZ in scene space and export in optionally scaled world space."""
    if out.exists() and any(out.iterdir()):
        raise ValueError(f"Output directory must be empty: {out}")
    if not np.isfinite(scale) or scale <= 0 or not np.isfinite(offset).all():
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
    views = _views(scene, frames, max_image_size)

    def progress(n, hits):
        if n % 25 == 0 or n == len(frames):
            print(f"{n}/{len(frames)} cameras, {hits} samples in last image, "
                  f"{time.perf_counter() - start:.1f} s", flush=True)

    surface, coverage, stats = bake(mesh, colors, views, side=side, axis=axis,
                                    progress=progress, backend=backend)
    surface.mesh = Mesh(surface.mesh.vertices * scale + offset, mesh.faces)
    out.mkdir(exist_ok=True, parents=True)
    surface.texture.save(out / "albedo.png", compress_level=3)
    Image.fromarray(coverage).save(out / "coverage.png")
    preview = surface.texture.copy()
    preview.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
    preview.save(out / "preview.png")
    export_obj(surface, out / "terrain.obj")
    save_glb([surface], out / "terrain.glb")
    stats.update(vertices=len(mesh.vertices), triangles=len(mesh.faces), scale=float(scale),
                 offset=list(offset), world_units_per_texel=float(scale * stats["scene_units_per_texel"]),
                 elapsed_seconds=time.perf_counter() - start)
    (out / "bake.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(stats), flush=True)
    return surface


def run_tiles(scene, geometry, out, *, level=0, side=4096, groups=None, max_image_size=None,
              backend="cpu"):
    """Texture every slice at one LOD from a meshsplat.terrain output directory."""
    if out.exists() and any(out.iterdir()):
        raise ValueError(f"Output directory must be empty: {out}")
    manifest = json.loads((geometry / "manifest.json").read_text(encoding="utf-8"))
    grid = manifest["grid"]
    tiles = [f"slice-{i:02}" for i in range(1, len(grid["cut_rows"]))]
    if not tiles or not 0 <= level < grid["levels"]:
        raise ValueError("No tiles at the requested terrain level")
    if groups is not None:
        if not isinstance(groups, dict) or set(groups) != set(tiles):
            raise ValueError("Camera groups must match the terrain slice names")
        available = {f.name for f in read_scene(scene, with_points=False)[0]}
        for group in groups.values():
            if (not isinstance(group, list) or not group or
                    not all(isinstance(name, str) and name in available for name in group)):
                raise ValueError("Expected a nonempty list of known image names per slice")
    surfaces = []
    for name in tiles:
        print(f"Baking {name}", flush=True)
        source = geometry / name / f"lod-{level}.npz"
        surface = run(scene, source, out / name, side=side, axis=grid["axis"],
                      names=groups[name] if groups is not None else None,
                      scale=grid["scale"], offset=grid["translation"], max_image_size=max_image_size,
                      backend=backend)
        surfaces.append(surface)
    save_glb(surfaces, out / "combined.glb")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=Path, help="calibrated pinhole COLMAP dataset")
    parser.add_argument("mesh", type=Path, help="Y-up NPZ or meshsplat.terrain output directory")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--side", type=int, default=4096)
    parser.add_argument("--backend", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--max-image-size", type=int)
    single = parser.add_argument_group("single NPZ")
    single.add_argument("--axis", nargs=2, type=float, metavar=("X", "Z"))
    single.add_argument("--images", type=Path, help="text file with one exact image name per line")
    single.add_argument("--scale", type=float)
    single.add_argument("--offset", nargs=3, type=float)
    tiles = parser.add_argument_group("terrain output directory")
    tiles.add_argument("--level", type=int, help="terrain LOD (default 0)")
    tiles.add_argument("--camera-groups", type=Path, help="JSON object mapping slice names to image names")
    args = parser.parse_args()
    try:
        if args.mesh.is_dir():
            if any(x is not None for x in (args.axis, args.images, args.scale, args.offset)):
                parser.error("Use the terrain manifest transform and --camera-groups for directories")
            groups = json.loads(args.camera_groups.read_text(encoding="utf-8")) if args.camera_groups else None
            run_tiles(args.scene, args.mesh, args.out, level=args.level or 0, side=args.side,
                      groups=groups, max_image_size=args.max_image_size, backend=args.backend)
        else:
            if args.level is not None or args.camera_groups:
                parser.error("--level and --camera-groups require a terrain directory")
            names = args.images.read_text(encoding="utf-8").splitlines() if args.images else None
            run(args.scene, args.mesh, args.out, side=args.side, axis=args.axis or (0, 1), names=names,
                max_image_size=args.max_image_size, scale=1.0 if args.scale is None else args.scale,
                offset=args.offset or (0, 0, 0), backend=args.backend)
    except (ValueError, OSError, KeyError, RuntimeError, ImportError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
