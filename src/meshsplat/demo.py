"""Small deterministic multiview dataset with an independent ray/sphere reference."""

from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from .assets import save_image
from .core import Camera, Mesh

BACKGROUND = (0.035, 0.055, 0.105)
_BODIES = [([-0.29, 0.035, 0.0], 0.91, 260), ([0.85, -0.27, -0.48], 0.285, 72)]


def _seed():
    vertices, faces = [], []
    for center, radius, count in _BODIES:
        i = np.arange(count)
        y = 1 - (2 * i + 1) / count
        r = np.sqrt(1 - y * y)
        angle = i * np.pi * (3 - np.sqrt(5))
        sphere = np.column_stack((r * np.cos(angle), y, r * np.sin(angle)))
        tri = ConvexHull(sphere).simplices.copy()
        a, b, c = sphere[tri].transpose(1, 0, 2)
        flip = (np.cross(b - a, c - a) * a).sum(axis=1) < 0
        tri[flip] = tri[flip, ::-1]
        faces.extend(tri + len(vertices))
        vertices.extend(center + radius * sphere * 1.01)
    return Mesh(vertices, faces)


def _reference(camera):
    y, x = np.indices((camera.height, camera.width))
    rays = np.column_stack((x.ravel() + 0.5, y.ravel() + 0.5, np.ones(x.size)))
    rays = rays @ np.linalg.inv(camera.intrinsics).T @ camera.rotation
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    rgb = np.tile(BACKGROUND, (len(rays), 1))
    depth = np.full(len(rays), np.inf)
    for j, (center, radius, _) in enumerate(_BODIES):
        offset = camera.center - center
        b = rays @ offset
        disc = b**2 - offset @ offset + radius**2
        distance = -b - np.sqrt(np.maximum(disc, 0))
        hit = (disc >= 0) & (distance > 0) & (distance < depth)
        depth[hit] = distance[hit]
        n = (offset + distance[hit, None] * rays[hit]) / radius
        u, v, w = n.T
        if not j:
            band = v + 0.21 * u + 0.055 * np.sin(6 * u + 4 * v + w) + 0.023 * np.cos(13 * w + u)
            field = 0.5 + 0.30 * np.sin(13 * band) + 0.12 * np.cos(43 * band) + 0.08 * np.sin(92 * band)
            palette = [[0.04, 0.14, 0.32], [0.05, 0.51, 0.63], [0.55, 0.89, 0.84],
                       [1.0, 0.91, 0.63], [0.98, 0.41, 0.17]]
            albedo = np.column_stack([np.interp(field, np.linspace(0, 1, 5), c) for c in zip(*palette)])
        else:
            field = np.sin(14 * u + 8 * w) * np.cos(9 * v - 3 * u) + 0.4 * np.sin(35 * w)
            albedo = np.array([1, 0.61, 0.32]) * (0.84 + 0.14 * field[:, None])
        lighting = 0.24 + 0.76 * np.maximum(0, n @ [-0.46, -0.66, -0.59])
        rim = (1 + (n * rays[hit]).sum(axis=1)).clip(0, 1)**3
        rgb[hit] = albedo * lighting[:, None] + rim[:, None] * [0.15, 0.32, 0.48]
    return rgb.reshape(camera.height, camera.width, 3)


def make_scene(root: Path, width=192):
    """Write a standard pinhole scene and a coarse, untextured OBJ seed."""
    sparse = root / "sparse" / "0"
    sparse.mkdir(exist_ok=True, parents=True)
    height = round(width * 0.75)
    fx = width * 1.47
    (sparse / "cameras.txt").write_text(
        f"1 PINHOLE {width} {height} {fx} {fx} {width / 2} {height / 2}\n", encoding="utf-8")
    rows = []
    for i, angle in enumerate([-26, -18, -10, -4, 4, 10, 18, 26, 0], start=1):
        rot = Rotation.from_euler("yx", [angle, 3 * np.sin(np.deg2rad(7 * angle))], degrees=True)
        camera = Camera(width, height, fx, fx, width / 2, height / 2, rot.as_matrix(), [0, 0, 4.4])
        name = f"orbit-{i:02}.png"
        save_image(root / "images" / name, _reference(camera))
        x, y, z, w = rot.as_quat()
        rows.append(f"{i} {w} {x} {y} {z} 0 0 4.4 1 {name}\n\n")
    (sparse / "images.txt").write_text("".join(rows), encoding="utf-8")
    mesh = _seed()
    # A sparse sample supplies depth bounds for the independent stereo demo.
    with (sparse / "points3D.txt").open("w", encoding="utf-8") as stream:
        for i, (x, y, z) in enumerate(mesh.vertices[::4], start=1):
            stream.write(f"{i} {x:.12g} {y:.12g} {z:.12g} 128 128 128 0\n")
    with (root / "seed.obj").open("w", encoding="utf-8") as stream:
        np.savetxt(stream, mesh.vertices, fmt="v %.12g %.12g %.12g")
        np.savetxt(stream, mesh.faces + 1, fmt="f %d %d %d")
