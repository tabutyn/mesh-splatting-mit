"""Render a calibrated stereo drive and reconstruct the road from its images."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from .bake import run as bake
from .drive import prepare_drive
from .fusion import fuse
from .multiview import sweep


def pose(x=0, z=0):
    a = np.eye(4)
    a[0, 3], a[2, 3] = x, z
    return a.tolist()


def road(root):
    w, h, f = 112, 72, 86
    y, x = np.indices((h, w))+.5
    z = 1.6*f/np.maximum(y-19, .01)
    cameras, frames = {}, []
    for cam, dx in [("left", 0), ("right", .55)]:
        cameras[cam] = dict(width=w, height=h, fx=f, fy=f, cx=w/2, cy=19, camera_to_rig=pose(dx))
    for frame in range(4):
        images = {}
        for cam, dx in [("left", 0), ("right", .55)]:
            u, v = (x-w/2)*z/f+dx, z+frame*.45
            # Irregular paving texture and painted lines, Y positive down.
            gray = 110 + 30*np.sin(10*u+v)*np.cos(6*v) + 32*np.sin(5*u-9*v) + 25*np.cos(15*u+3*v)
            gray[(abs(abs(u)-1.6)<.09) | ((abs(u)<.1) & (v % 3 < 1.5))] = 235
            gray[z>15] = 210
            images[cam] = f"{frame}-{cam}.png"
            Image.fromarray(gray.astype('u1')).save(root/images[cam])
        frames.append(dict(time=frame*.1, rig_to_world=pose(500000, 4000000+frame*.45),
                           images=images, masks={"left": "valid.png", "right": "valid.png"}))
    Image.fromarray(((z<15) & (x>10)).astype("u1")*255).save(root/"valid.png")
    return dict(cameras=cameras, frames=frames)


def run(root):
    root = Path(root)
    source = root / "input"
    source.mkdir(parents=True, exist_ok=False)
    spec = road(source)
    (source / "rig.json").write_text(json.dumps(spec, indent=2), encoding="utf-8")
    scene, depths, mesh = (root / name for name in ("scene", "depths", "mesh"))
    prepare_drive(source, spec, scene, near=2.3, far=15., window=.15)
    sweep(scene, depths, max_side=112, planes=64, supports=3)
    stats = fuse(scene, depths, mesh, voxel_size=.07, min_component=20,
                 min_views=3, min_confidence=.15)
    # The known road height is used only for evaluation after reconstruction.
    with np.load(mesh / "mesh.npz") as data:
        errors = np.abs(data["vertices"][:, 1] - 1.6)
    bake(scene, mesh / "mesh.npz", root / "textured")
    coverage = json.loads((root / "textured" / "bake.json").read_bytes())
    report = dict(median_height_error_m=float(np.median(errors)),
                  p95_height_error_m=float(np.percentile(errors, 95)),
                  photo_coverage=coverage["photo_coverage"],
                  multiview_coverage=coverage["multiview_coverage"],
                  triangles=stats["faces"], cameras=stats["contributing_cameras"])
    (root / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    print(json.dumps(run(parser.parse_args().out), indent=2))
