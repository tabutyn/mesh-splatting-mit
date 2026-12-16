"""Compare packet schedules, fitting once per training split with fixed positions."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import zlib

import numpy as np

from meshsplat import fit, render
from meshsplat.assets import read_obj
from meshsplat.colmap import read_scene, read_view
from meshsplat.demo import BACKGROUND, make_scene
from meshsplat.progressive import (
    DEFAULT_BITS, DEFAULT_STEP, Reader, _ENTRY, _planes, _quantize, _support, pack,
)


def psnr(prediction, view):
    error = prediction - view.image
    if view.mask is not None:
        error = error[view.mask]
    if not error.size:
        raise ValueError("Empty evaluation mask")
    return float(-10 * np.log10(max(np.mean(error**2), 1e-12)))


def single_payload_bytes(model, decoded, layout, step):
    """Size proxy with identical quantized texels and no progressive directory."""
    base = layout.base_bytes - _ENTRY.size * (layout.coarse_packets + layout.fine_packets)
    if not model.residual.size:
        return base
    support = _support(model.residual.shape[1])
    q = _quantize(model.residual[:, support], step)
    if not q.any():
        return base
    np.testing.assert_array_equal(q, _quantize(decoded.residual[:, support], step))
    return base + len(zlib.compress(_planes(q)))


def compare(model, train, test, out, **options):
    """All three encodes have exactly the same bytes except for packet order and CRC."""
    out.mkdir(parents=True, exist_ok=True)
    checkpoint = out / "model.npz"
    model.save(checkpoint)
    reference = render(model, test.camera)
    result = dict(image=test.name, input_bytes=checkpoint.stat().st_size,
                  input_db=psnr(reference, test), schedules={})
    for name, kwargs in (("index", dict(order="index")), ("texel", {}), ("view", dict(views=train))):
        path = out / f"{name}.msp"
        layout = pack(model, path, **options, **kwargs)
        assert result.setdefault("layout", asdict(layout)) == asdict(layout)
        data = path.read_bytes()
        reader = Reader(lambda start, n: data[start:start+n], len(data))
        detail = layout.total_bytes - layout.base_bytes
        budgets = {str(i): layout.base_bytes + i * detail // 100 for i in (0, 25, 50, 75, 100)}
        budgets["coarse"] = layout.coarse_bytes
        rows = result["schedules"][name] = {}
        for label, budget in sorted(budgets.items(), key=lambda item: item[1]):
            current = reader.advance(budget)
            rendered = render(current, test.camera)
            rows[label] = dict(budget=budget, consumed=reader.bytes_read, db=psnr(rendered, test))
        assert reader.bytes_read == len(data)
        np.testing.assert_array_equal(current.mesh.vertices, model.mesh.vertices)
        np.testing.assert_array_equal(current.mesh.faces, model.mesh.faces)
        if name == "index":
            full = rendered
            result["single_payload_bytes"] = single_payload_bytes(
                model, current, layout, options.get("step", DEFAULT_STEP))
        else:
            np.testing.assert_array_equal(rendered, full)
    result["peak_rgb_error"] = float(np.max(np.abs(full - reference)))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--scene", type=Path, help="optional calibrated scene with images")
    parser.add_argument("--mesh", type=Path, help="fixed OBJ for the custom scene")
    parser.add_argument("--rectify", action="store_true", help="rectify radial input cameras")
    parser.add_argument("--width", type=int, default=192)
    parser.add_argument("--texture", type=int, default=8)
    parser.add_argument("--block", type=int, default=16)
    parser.add_argument("--step", type=float, default=DEFAULT_STEP)
    parser.add_argument("--bits", type=int, default=DEFAULT_BITS)
    parser.add_argument("--all", action="store_true", help="hold out each camera in turn")
    args = parser.parse_args()
    if bool(args.scene) != bool(args.mesh):
        parser.error("supply both --scene and --mesh or neither")
    scene = args.scene or args.out / "scene"
    if not args.scene:
        make_scene(scene, width=args.width)
    mesh = read_obj(args.mesh or scene / "seed.obj")
    frames, _ = read_scene(scene, with_points=False, rectify=args.rectify)
    views = [read_view(scene, f, args.width) for f in frames]
    if len(views) < 2:
        parser.error("at least two views are required")
    results = []
    for i in range(0 if args.all else len(views) - 1, len(views)):
        train = views[:i] + views[i+1:]
        model = fit(mesh, train, steps=0, texture=args.texture,
                    background=(0, 0, 0) if args.scene else BACKGROUND,
                    face_budget=None if args.scene else 800)
        result = compare(model, train, views[i], args.out / f"fold-{i+1:03}",
                         step=args.step, block=args.block, bits=args.bits)
        results.append(result)
        print(views[i].name, {name: round(rows["25"]["db"], 3)
                              for name, rows in result["schedules"].items()}, flush=True)
    report = dict(folds=results, step=args.step, block=args.block, bits=args.bits)
    (args.out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    single = sum(x["single_payload_bytes"] for x in results)
    progressive = sum(x["layout"]["total_bytes"] for x in results)
    print(f"Progressive size versus equal-precision single payload {progressive/single:.3f}x")
    for label in ("0", "25", "50", "75", "coarse", "100"):
        print(label, {name: round(float(np.mean([x["schedules"][name][label]["db"]
                                                for x in results])), 4)
                      for name in ("index", "texel", "view")})


if __name__ == "__main__":
    main()
