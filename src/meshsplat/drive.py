"""Prepare a rectified, posed camera rig for metric multiview stereo."""

import argparse
from bisect import bisect_left, bisect_right
import json
import os
from pathlib import Path
import re
import shutil

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from .colmap import asset_path
from .core import Camera


def _rigid(matrix):
    a = np.asarray(matrix, dtype=float)
    if a.shape == (3, 4):
        a = np.vstack((a, [0, 0, 0, 1]))
    if (a.shape != (4, 4) or not np.isfinite(a).all() or
            not np.allclose(a[3], [0, 0, 0, 1], rtol=0, atol=1e-9) or
            not np.allclose(a[:3, :3].T @ a[:3, :3], np.eye(3), rtol=0, atol=2e-5) or
            np.linalg.det(a[:3, :3]) < 0):
        raise ValueError("Expected a finite rigid transform with a proper rotation")
    return a


def kitti_sequence(root, poses, cameras=(2, 3), masks=None):
    """Read KITTI odometry rectified projections and camera-zero poses."""
    root = Path(root)
    times = np.loadtxt(root/"times.txt", ndmin=1)
    transforms = np.loadtxt(poses, ndmin=2)
    if times.ndim != 1 or transforms.shape != (len(times), 12) or not len(times):
        raise ValueError("Expected one 3x4 camera pose per timestamp")
    if not cameras or len(set(cameras)) != len(cameras) or not set(cameras) <= set(range(4)):
        raise ValueError("Select distinct KITTI cameras from 0 to 3")
    calibration = {}
    for line in (root/"calib.txt").read_text(encoding="utf8").splitlines():
        key, _, fields = line.partition(":")
        if key in {f"P{i}" for i in cameras}:
            calibration[key] = np.array(fields.split(), float).reshape(3, 4)
    rig = {}
    for i in cameras:
        name = f"image_{i}"
        p = calibration.get(f"P{i}")
        if p is None or not np.isfinite(p).all() or not np.allclose(p[:, :3], [
                [p[0, 0], 0, p[0, 2]], [0, p[1, 1], p[1, 2]], [0, 0, 1]]):
            raise ValueError("Expected rectified KITTI odometry projection matrices")
        with Image.open(root/name/"000000.png") as image:
            w, h = image.size
        pose = np.eye(4)
        pose[:3, 3] = -np.linalg.solve(p[:, :3], p[:, 3])
        # Convert integer pixel centers to the library's corner-origin convention.
        rig[name] = dict(width=w, height=h, fx=p[0, 0], fy=p[1, 1], cx=p[0, 2]+.5, cy=p[1, 2]+.5,
                         camera_to_rig=pose.tolist())
    frames = []
    for i, (time, pose) in enumerate(zip(times, transforms)):
        images = {name: f"{name}/{i:06d}.png" for name in rig}
        row = dict(time=float(time), rig_to_world=pose.reshape(3, 4).tolist(), images=images)
        if masks is not None:
            row["masks"] = {key: str(Path(masks)/path) for key, path in images.items()}
        frames.append(row)
    return dict(cameras=rig, frames=frames)


def _path(root, name):
    if not isinstance(name, str) or not name or Path(name).is_absolute():
        raise ValueError("Expected a relative image or mask path")
    return asset_path(root, name)


def prepare_drive(root, spec, out, *, near=2., far=60., window=1., start=0, stop=None,
                  stride=1, link=False):
    """Write a standard COLMAP text scene and a bounded stereo pairing index."""
    root, out = Path(root), Path(out)
    rig, frames = spec["cameras"], spec["frames"]
    if (not isinstance(rig, dict) or not rig or not isinstance(frames, list) or not frames or
            not 0 <= start < (len(frames) if stop is None else stop) <= len(frames) or stride < 1 or
            not np.isfinite([near, far, window]).all() or not 0 < near < far or window <= 0):
        raise ValueError("Invalid drive, interval or metric stereo bounds")
    calibration, camera_lines = {}, []
    for i, (name, c) in enumerate(rig.items(), 1):
        if not re.fullmatch(r"[a-zA-Z0-9_-]+", name):
            raise ValueError("Use alphanumeric camera names with underscores or hyphens")
        w, h = c["width"], c["height"]
        if type(w) is not int or type(h) is not int:
            raise ValueError("Expected integer camera dimensions")
        k = [float(c[key]) for key in ("fx", "fy", "cx", "cy")]
        Camera(w, h, *k, np.eye(3), np.zeros(3))
        calibration[name] = i, (w, h), _rigid(c["camera_to_rig"])
        camera_lines.append(f"{i} PINHOLE {w} {h} " + " ".join(map(str, k)))
    selected = range(start, len(frames) if stop is None else stop, stride)
    origin = _rigid(frames[start]["rig_to_world"])[:3, 3].copy()
    rows, copies, image_lines = [], [], []
    last = -np.inf
    for j in selected:
        frame = frames[j]
        t = float(frame["time"])
        if not np.isfinite(t) or t <= last:
            raise ValueError("Timestamps in seconds must strictly increase")
        last = t
        pose = _rigid(frame["rig_to_world"]).copy()
        pose[:3, 3] -= origin
        paths, masks = frame["images"], frame.get("masks", {})
        if not paths or not set(paths) <= rig.keys() or not set(masks) <= paths.keys():
            raise ValueError("Unknown or missing camera image")
        for name, path in paths.items():
            cid, size, mount = calibration[name]
            source = _path(root, path)
            suffix = source.suffix.lower()
            if suffix not in (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".webp"):
                raise ValueError("Unsupported image extension")
            filename = f"{j:09d}/{name}{suffix}"
            mask = _path(root, masks[name]) if name in masks else None
            for p in (source, mask):
                if p is not None:
                    with Image.open(p) as im:
                        if im.size != size:
                            raise ValueError(f"Calibration and image dimensions differ for {p}")
            transform = pose @ mount
            rot = Rotation.from_matrix(transform[:3, :3]).inv()
            translation = rot.apply(-transform[:3, 3])
            q = rot.as_quat()[[3, 0, 1, 2]]
            values = " ".join(map(str, [*q, *translation]))
            rows.append(dict(name=filename, time=t, camera=name, frame=j))
            image_lines.append(f"{len(rows)} {values} {cid} {filename}\n\n")
            copies.append((source, mask, filename, size))
    if len(rows) < 2:
        raise ValueError("Need at least two camera views")
    info = dict(format="drive-v1", origin_m=origin.tolist(), near=near, far=far,
                window=window, views=rows)
    out.mkdir(parents=True, exist_ok=False)
    use_masks = any(item[1] for item in copies)
    for source, mask, filename, size in copies:
        dest = out/"images"/filename
        dest.parent.mkdir(parents=True, exist_ok=True)
        if link:
            os.link(source, dest)
        else:
            shutil.copyfile(source, dest)
        if use_masks:
            target = out/"masks"/(filename+".png")
            target.parent.mkdir(parents=True, exist_ok=True)
            if mask is None:
                Image.new("L", size, 255).save(target)
            else:
                with Image.open(mask) as image:
                    image.convert("L").point(lambda n: 255 if n else 0).save(target)
    model = out/"sparse"/"0"
    model.mkdir(parents=True)
    (model/"cameras.txt").write_text("\n".join(camera_lines)+"\n", encoding="utf8")
    (model/"images.txt").write_text("".join(image_lines), encoding="utf8")
    (out/"drive.json").write_text(json.dumps(info, indent=2), encoding="utf8")
    return info


class DrivePairs:
    """Score an image-space frustum sample over a local interval in seconds."""

    def __init__(self, frames, info):
        self.frames = frames
        self.near, self.far, self.window = (float(info[k]) for k in ("near", "far", "window"))
        if (info.get("format") != "drive-v1" or not 0 < self.near < self.far
                or not self.window > 0 or not np.isfinite([self.near, self.far, self.window]).all()):
            raise ValueError("Invalid metric drive index")
        stamps = {row["name"]: float(row["time"]) for row in info["views"]}
        if (len(stamps) != len(info["views"]) or not np.isfinite(list(stamps.values())).all()
                or any(f.name not in stamps for f in frames)):
            raise ValueError("Drive views do not match camera metadata")
        self.times = [stamps[f.name] for f in frames]
        self.order = sorted(range(len(frames)), key=self.times.__getitem__)
        self.sorted_times = [self.times[i] for i in self.order]

    def select(self, i, count):
        t = self.times[i]
        start = bisect_left(self.sorted_times, t-self.window)
        end = bisect_right(self.sorted_times, t+self.window)
        c = self.frames[i].camera
        x, y, z = np.meshgrid(np.linspace(.08, .92, 7), np.linspace(.1, .95, 6),
                              np.geomspace(self.near, self.far, 5))
        rays = np.stack(((x*c.width-c.cx)/c.fx, (y*c.height-c.cy)/c.fy,
                         np.ones_like(z)), axis=-1).reshape(-1, 3) @ c.rotation
        points = c.center + rays*z.reshape(-1, 1)
        rays /= np.linalg.norm(rays, axis=1, keepdims=True)
        ranked = []
        for j in self.order[start:end]:
            other = self.frames[j].camera
            if i == j or np.linalg.norm(c.center-other.center) < .001:
                continue
            u, v, depth = other.project(points).T
            mask = ((depth > 0) & (u >= 0) & (v >= 0) &
                    (u < other.width*depth) & (v < other.height*depth))
            if np.mean(mask) < .1:
                continue
            delta = points[mask] - other.center
            delta /= np.linalg.norm(delta, axis=1, keepdims=True)
            angle = np.degrees(np.arccos(np.clip((rays[mask]*delta).sum(axis=1), -1, 1)))
            # Forward motion has little parallax at the vanishing point.
            # Evaluate off-axis rays too, and penalize severe foreshortening.
            useful = np.minimum(angle/3, 1)*np.clip((45-angle)/30, 0, 1)
            if np.mean(useful) < .015:
                continue
            score = useful.sum()/len(mask)/(1+abs(self.times[j]-t)/self.window)
            ranked.append((self.times[j] != t, -score, j))
        if not ranked:
            raise ValueError(f"No overlapping drive view with parallax for {self.frames[i].name}")
        ranked.sort()
        # Reserve one useful simultaneous stereo pair, then rank all views
        # by geometry so side cameras cannot crowd out temporal baselines.
        ranked[1:] = sorted(ranked[1:], key=lambda item: item[1:])
        return np.array([j for _, _, j in ranked[:count]], dtype=int), self.near, self.far


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path, help="Rig JSON or a KITTI odometry sequence directory")
    p.add_argument("--poses", type=Path, help="KITTI camera-zero poses in meters")
    p.add_argument("--cameras", type=int, nargs="+", default=[2, 3])
    p.add_argument("--masks", help="KITTI valid-pixel masks relative to the sequence directory")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--near", type=float, default=2.)
    p.add_argument("--far", type=float, default=60.)
    p.add_argument("--window", type=float, default=1., help="Maximum stereo time separation in seconds")
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--stop", type=int)
    p.add_argument("--stride", type=int, default=1)
    p.add_argument("--link", action="store_true", help="Hard-link images on the same filesystem")
    args = p.parse_args()
    if args.poses:
        root = args.source
        spec = kitti_sequence(root, args.poses, args.cameras, args.masks)
    else:
        if args.masks or args.source.is_dir():
            p.error("Use --poses with a KITTI sequence directory, or supply a rig JSON file")
        root = args.source.parent
        spec = json.loads(args.source.read_text(encoding="utf8"))
    info = prepare_drive(root, spec, args.out, near=args.near, far=args.far, window=args.window,
                         start=args.start, stop=args.stop, stride=args.stride, link=args.link)
    print(f"Prepared {len(info['views'])} calibrated views in {args.out}")


if __name__ == "__main__":
    main()
