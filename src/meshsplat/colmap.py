"""Read pinhole COLMAP models and optionally rectify radial input views."""

from dataclasses import dataclass
from pathlib import Path
import struct

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from .core import Camera, View
from .topology import from_tracks


@dataclass
class Frame:
    name: str
    camera: Camera
    points: list[int]
    radial: tuple[float, float] = (0., 0.)


def _camera(params, pose):
    w, h, fx, fy, cx, cy = params
    qw, qx, qy, qz, *t = pose
    return Camera(w, h, fx, fy, cx, cy,
                  Rotation.from_quat([qx, qy, qz, qw]).as_matrix(), t)


def _make_intrinsics(model, width, height, p, rectify):
    radial = (0., 0.)
    if rectify and model in (2, 3, "SIMPLE_RADIAL", "RADIAL"):
        simple = model in (2, "SIMPLE_RADIAL")
        if len(p) != (4 if simple else 5) or not np.isfinite(p).all():
            raise ValueError("Invalid radial camera parameters")
        radial = (p[3], 0. if simple else p[4])
        p = [p[0], *p[:3]]
    elif model in (0, "SIMPLE_PINHOLE"):
        if len(p) != 3:
            raise ValueError("Invalid simple pinhole camera parameters")
        p = [p[0], *p]
    elif model not in (1, "PINHOLE"):
        raise ValueError(f"Unsupported camera {model}. Undistort the images with COLMAP first")
    if len(p) != 4:
        raise ValueError("Invalid pinhole camera parameters")
    return (width, height, *p), radial


def _text(root, with_points, rectify):
    cameras, frames, points = {}, [], {}
    with (root / "cameras.txt").open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip() and not line.startswith("#"):
                i, model, w, h, *p = line.split()
                cameras[int(i)] = _make_intrinsics(model, int(w), int(h), list(map(float, p)), rectify)
    with (root / "images.txt").open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip() or line.startswith("#"):
                continue
            fields = line.strip().split(maxsplit=9)
            if len(fields) != 10:
                raise ValueError("Invalid COLMAP image record")
            pose = list(map(float, fields[1:8]))
            intrinsics, radial = cameras[int(fields[8])]
            camera = _camera(intrinsics, pose)
            # The second line is required even when there are zero observations.
            row = next(stream, "")
            if with_points and len(row.split()) % 3:
                raise ValueError("Expected COLMAP (x, y, point_id) triples")
            ids = [int(k) for k in row.split()[2::3] if k != "-1"] if with_points else []
            frames.append(Frame(fields[9], camera, ids, radial))
    if with_points and (root / "points3D.txt").is_file():
        with (root / "points3D.txt").open(encoding="utf-8") as stream:
            for line in stream:
                if line.strip() and not line.startswith("#"):
                    key, x, y, z, *_ = line.split(maxsplit=4)
                    points[int(key)] = (float(x), float(y), float(z))
    return frames, points


def _unpack(stream, fmt):
    record = struct.Struct("<" + fmt)
    data = stream.read(record.size)
    if len(data) != record.size:
        raise ValueError(f"Truncated COLMAP file {stream.name}")
    return record.unpack(data)


def _binary(root, with_points, rectify):
    cameras, frames, points = {}, [], {}
    with (root / "cameras.bin").open("rb") as stream:
        for _ in range(_unpack(stream, "Q")[0]):
            i, model, w, h = _unpack(stream, "iiQQ")
            p = _unpack(stream, {0: "3d", 3: "5d"}.get(model, "4d"))
            cameras[i] = _make_intrinsics(model, w, h, p, rectify)
    with (root / "images.bin").open("rb") as stream:
        for _ in range(_unpack(stream, "Q")[0]):
            _, *pose, camera_id = _unpack(stream, "i7di")
            name = bytearray()
            while (char := stream.read(1)) != b"\0":
                if not char or len(name) > 65535:
                    raise ValueError("Invalid COLMAP image name")
                name.extend(char)
            count = _unpack(stream, "Q")[0]
            ids = []
            if with_points:
                obs = np.fromfile(stream, dtype="2<f8,<i8", count=count)
                if len(obs) != count:
                    raise ValueError("Truncated COLMAP observations")
                ids = obs["f1"][obs["f1"] >= 0].tolist()
            else:
                stream.seek(24 * count, 1)
            intrinsics, radial = cameras[camera_id]
            frames.append(Frame(name.decode(), _camera(intrinsics, pose), ids, radial))
    if with_points and (root / "points3D.bin").is_file():
        with (root / "points3D.bin").open("rb") as stream:
            for _ in range(_unpack(stream, "Q")[0]):
                key, x, y, z, *_, count = _unpack(stream, "Q3d3BdQ")
                points[key] = (x, y, z)
                stream.seek(8 * count, 1)
    return frames, points


def read_scene(root: Path, *, with_points=True, rectify=False):
    for folder in (root / "sparse" / "0", root / "sparse", root):
        for suffix, reader in (("bin", _binary), ("txt", _text)):
            if (folder / f"cameras.{suffix}").is_file():
                frames, points = reader(folder, with_points, rectify)
                if not frames or len(set(f.name for f in frames)) != len(frames):
                    raise ValueError("Expected unique COLMAP image names")
                return sorted(frames, key=lambda f: f.name), points
    raise ValueError(f"No COLMAP model found under {root}")


def asset_path(root, name):
    path = (root / name).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError(f"Image path outside dataset directory: {name}")
    return path


def _rectify(camera, radial, image, mask):
    """Sample the distorted input at the forward projection of each pinhole ray."""
    from scipy.ndimage import map_coordinates

    k1, k2 = radial
    result = np.empty_like(image)
    valid = np.empty(image.shape[:2], dtype=bool)
    x = np.arange(camera.width) + 0.5 - camera.cx
    for start in range(0, camera.height, 128):
        rows = slice(start, min(start + 128, camera.height))
        y = np.arange(rows.start, rows.stop)[:, None] + 0.5 - camera.cy
        r2 = (x / camera.fx)**2 + (y / camera.fy)**2
        scale = 1 + r2 * (k1 + k2 * r2)
        # Only keep the increasing branch of the radial projection, even if
        # the derivative becomes positive again beyond a folded interval.
        t = np.minimum(r2, max(0., -0.3 * k1 / k2)) if k2 > 0 else r2
        sx = camera.cx - 0.5 + x * scale
        sy = camera.cy - 0.5 + y * scale
        inside = ((1 + t * (3*k1 + 5*k2*t) > 0) & (sx >= 0) & (sx <= camera.width - 1)
                  & (sy >= 0) & (sy <= camera.height - 1))
        if mask is not None:
            inside &= map_coordinates(mask, (sy, sx), order=0, mode="constant")
        valid[rows] = inside
        for channel in range(3):
            result[rows, :, channel] = map_coordinates(
                image[:, :, channel], (sy, sx), order=1, mode="constant")
    return result, valid


def read_view(root, frame, max_side, use_masks=True):
    camera = frame.camera.resized(max_side)
    size = (camera.width, camera.height)
    original = (frame.camera.width, frame.camera.height)
    with Image.open(asset_path(root / "images", frame.name)) as source:
        if source.size != original:
            raise ValueError(f"Camera and image dimensions differ for {frame.name}")
        image = np.asarray(source.convert("RGB").resize(size, Image.Resampling.LANCZOS),
                           dtype=np.float32) / 255
    mask = None
    if use_masks and (root / "masks").is_dir():
        path = asset_path(root / "masks", frame.name)
        if not path.is_file():
            path = asset_path(root / "masks", frame.name + ".png")
        with Image.open(path) as source:
            if source.size != original:
                raise ValueError(f"Mask and image dimensions differ for {frame.name}")
            mask = np.asarray(source.convert("L").resize(size, Image.Resampling.NEAREST)) > 0
    if any(frame.radial):
        image, mask = _rectify(camera, frame.radial, image, mask)
    return View(frame.name, camera, image, mask)


def seed_mesh(views, frames, points):
    """Use measured tracks where present, or a coarse projected depth buffer."""
    if len(points) < 3:
        raise ValueError("Provide --mesh or a COLMAP model with sparse points")
    if any(frame.points for frame in frames):
        return from_tracks(points, [(f.camera, f.points) for f in frames])
    # Some training exports retain positions but strip 2D observations.
    ids = list(points)
    vertices = np.asarray(list(points.values()))
    tracks = []
    for v in views:
        c = v.camera
        h = c.project(vertices)
        xy = h[:, :2] / np.maximum(h[:, 2:], 1e-6)
        hits = np.flatnonzero((h[:, 2] > 1e-6) & (xy >= 0).all(axis=1)
                              & (xy < [c.width, c.height]).all(axis=1))
        x, y = xy[hits].astype(int).T
        if v.mask is not None:
            valid = v.mask[y, x]
            hits, x, y = hits[valid], x[valid], y[valid]
        cells = (y // 3) * c.width + x // 3
        order = np.lexsort((h[hits, 2], cells))
        _, first = np.unique(cells[order], return_index=True)
        tracks.append((c, [ids[i] for i in hits[order[first]]]))
    return from_tracks(points, tracks)
