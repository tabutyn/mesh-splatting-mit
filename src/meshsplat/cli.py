"""Command line entry points for small multiview experiments."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .assets import export_obj, read_obj, save_image
from .colmap import asset_path, read_scene, read_view, seed_mesh
from .core import Mesh, Model
from .demo import BACKGROUND, make_scene
from .fit import fit
from .progressive import DEFAULT_BITS, DEFAULT_STEP, pack as pack_model
from .raster import rasterize
from .render import render


def _select(args, frames):
    selected = [f for f in frames if f.name.startswith(args.prefix)]
    if args.limit:
        selected = selected[:args.limit]
    if not selected:
        raise ValueError("No cameras match this selection")
    return selected


def _inspect(args):
    frames, points = read_scene(args.scene, rectify=args.rectify)
    selected = _select(args, frames)
    images = args.scene / "images"
    masks = args.scene / "masks"
    missing = [f.name for f in selected if not asset_path(images, f.name).is_file()]
    absent = [f.name for f in selected if not asset_path(masks, f.name).is_file()
              and not asset_path(masks, f.name + ".png").is_file()]
    print(json.dumps(dict(cameras=len(frames), selected=len(selected), points=len(points),
                          observations=sum(len(f.points) for f in selected),
                          missing_images=len(missing), masks=len(selected) - len(absent),
                          first=selected[0].name, last=selected[-1].name), indent=2))
    if missing or (masks.is_dir() and absent):
        raise ValueError("Missing image or mask for " + (missing or absent)[0])


def _evaluate(model, views, out):
    results = []
    for i, view in enumerate(views):
        rgb = render(model, view.camera)
        save_image(out / f"test-{i:03}.png", rgb)
        valid = np.ones(view.image.shape[:2], dtype=bool) if view.mask is None else view.mask
        if not valid.any():
            raise ValueError(f"Empty evaluation mask for {view.name}")
        mse = np.mean((rgb[valid] - view.image[valid])**2)
        hits, _, _ = rasterize(model.mesh, view.camera)
        coverage = valid.ravel()[hits].sum() / valid.sum()
        results.append(dict(image=view.name, psnr_db=float(-10 * np.log10(max(mse, 1e-12))),
                            coverage=float(coverage)))
    return results


def _write(out, model, views, test, backend, seconds):
    out.mkdir(exist_ok=True, parents=True)
    model.save(out / "model.npz")
    export_obj(model, out / "mesh.obj")
    metrics = dict(backend=backend, fit_seconds=seconds, vertices=len(model.mesh.vertices),
                   faces=len(model.mesh.faces),
                   training_views=len(views), held_out=_evaluate(model, test, out))
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    return metrics


def _split_frames(args, frames):
    selected = _select(args, frames)
    test = selected[args.holdout - 1::args.holdout] if args.holdout else []
    skip = {f.name for f in test}
    train = [f for f in selected if f.name not in skip]
    if not train:
        raise ValueError("Holdout split leaves no training views")
    if args.holdout and not test:
        raise ValueError("Holdout interval exceeds the number of selected views")
    return train, test


def _fit(args):
    frames, points = read_scene(args.scene, with_points=args.mesh is None, rectify=args.rectify)
    train, test = _split_frames(args, frames)

    def load(items):
        return [read_view(args.scene, f, args.max_side, not args.no_masks) for f in items]

    views = load(train)
    if args.mesh is None:
        mesh = seed_mesh(views, train, points)
    elif args.mesh.suffix.lower() == ".npz":
        with np.load(args.mesh, allow_pickle=False) as data:
            mesh = Mesh(data["vertices"], data["faces"])
    else:
        mesh = read_obj(args.mesh)
    start = perf_counter()
    model = fit(mesh, views, steps=args.steps, background=args.background, texture=args.texture,
                face_budget=args.face_budget, directional=not args.diffuse,
                max_samples=args.max_samples, backend=args.backend)
    seconds = perf_counter() - start
    _write(args.out, model, views, load(test), args.backend, seconds)


def _demo(args):
    scene = args.out / "scene"
    make_scene(scene, width=args.width)
    frames, _ = read_scene(scene)
    views = [read_view(scene, f, args.width) for f in frames]
    train, test = views[:-1], views[-1:]
    seed = read_obj(scene / "seed.obj")
    start = perf_counter()
    model = fit(seed, train, steps=args.steps, background=BACKGROUND, texture=8,
                face_budget=800, backend=args.backend)
    seconds = perf_counter() - start
    # Refit the same vertex model on exactly the final geometry for the ablation.
    base = fit(model.mesh, train, steps=0, background=BACKGROUND, texture=0, backend=args.backend)
    base_result = _evaluate(base, test, args.out / "vertex-only")
    (args.out / "vertex-only" / "metrics.json").write_text(
        json.dumps(dict(held_out=base_result), indent=2) + "\n", encoding="utf-8")
    _write(args.out, model, train, test, args.backend, seconds)
    print(f"Vertex-only held-out PSNR: {base_result[0]['psnr_db']:.2f} dB")
    summary = np.hstack((render(base, test[0].camera), render(model, test[0].camera), test[0].image))
    save_image(args.out / "comparison.png", summary)


def _pack(args):
    if args.model.suffix.lower() != ".npz" or args.out.suffix.lower() != ".msp":
        raise ValueError("Pack a fitted .npz checkpoint into a separate .msp file")
    if args.out.exists() and args.model.samefile(args.out):
        raise ValueError("Output would overwrite the input model")
    train, views = [], None
    if args.scene:
        frames, _ = read_scene(args.scene, with_points=False, rectify=args.rectify)
        train, _ = _split_frames(args, frames)
        views = (read_view(args.scene, frame, args.max_side, not args.no_masks) for frame in train)
    elif args.holdout or args.prefix or args.limit or args.no_masks or args.rectify:
        raise ValueError("View selection requires --scene")
    layout = pack_model(Model.load(args.model), args.out, step=args.step, block=args.block,
                        views=views, bits=args.bits)
    print(json.dumps(dict(input_bytes=args.model.stat().st_size, step=args.step,
                          bits=args.bits, block=args.block,
                          training_views=len(train), **asdict(layout)), indent=2))


def _render(args):
    frames, _ = read_scene(args.scene, with_points=False, rectify=args.rectify)
    frame = next((f for f in frames if f.name == args.image), None)
    if frame is None:
        raise ValueError(f"No camera named {args.image}")
    model = Model.load(args.model, max_bytes=args.max_bytes)
    save_image(args.out, render(model, frame.camera.resized(args.max_side), backend=args.backend))


def _survey(args):
    from .survey import encode
    encode(args.scene, args.mesh, args.out, texture=args.texture, max_samples=args.max_samples)


def _nonnegative(s):
    value = int(s)
    if value < 0:
        raise argparse.ArgumentTypeError("Expected a nonnegative integer")
    return value


def _positive(s):
    value = _nonnegative(s)
    if not value:
        raise argparse.ArgumentTypeError("Expected a positive integer")
    return value


def main(argv=None):
    parser = argparse.ArgumentParser(prog="meshsplat", description=__doc__)
    commands = parser.add_subparsers(required=True)
    demo = commands.add_parser("demo", help="fit eight synthetic cameras and evaluate a ninth")
    demo.add_argument("--out", type=Path, default=Path("runs/demo"))
    demo.add_argument("--width", type=_positive, default=192)
    demo.add_argument("--steps", type=_nonnegative, default=12)
    demo.set_defaults(run=_demo)

    selection = argparse.ArgumentParser(add_help=False)
    selection.add_argument("--prefix", default="", help="match the start of the COLMAP image name")
    selection.add_argument("--limit", type=_positive, help="first N matching views, sorted by name")
    rectify_help = "accept SIMPLE_RADIAL and RADIAL input and work in rectified pinhole coordinates"
    selection.add_argument("--rectify", action="store_true", help=rectify_help)
    source = argparse.ArgumentParser(add_help=False, parents=[selection])
    source.add_argument("scene", type=Path, help="directory containing images/ and sparse/0/")
    inspect = commands.add_parser("inspect", parents=[source], help="check files and calibration")
    inspect.set_defaults(run=_inspect)
    train = commands.add_parser("fit", parents=[source], help="fit a calibrated scene")
    train.add_argument("--out", type=Path, required=True)
    train.add_argument("--mesh", type=Path, help="triangulated OBJ or NPZ in COLMAP coordinates")
    train.add_argument("--max-samples", type=_positive, default=500_000)
    train.add_argument("--steps", type=_nonnegative, default=24, help="geometry updates, 0 freezes positions")
    train.add_argument("--face-budget", type=_positive, help="upper bound for optional edge subdivision")
    train.add_argument("--texture", type=_nonnegative, default=6, help="per-face grid size, 0 disables")
    train.add_argument("--diffuse", action="store_true", help="disable view-dependent color")
    train.add_argument("--background", nargs=3, type=float, default=(0, 0, 0), metavar=("R", "G", "B"))
    train.set_defaults(run=_fit)

    pack = commands.add_parser("pack", parents=[selection], help="encode a progressive fitted model")
    pack.add_argument("model", type=Path, help="fitted .npz checkpoint")
    pack.add_argument("--out", type=Path, required=True, help="output .msp path")
    pack.add_argument("--step", type=float, default=DEFAULT_STEP, help="RGB quantization step (1/2048)")
    pack.add_argument("--bits", type=_positive, default=DEFAULT_BITS,
                      help="precision bits deferred to refinement (1 to 8, default 6)")
    pack.add_argument("--block", type=_positive, default=16, help="faces per packet (16)")
    pack.add_argument("--scene", type=Path, help="rank packets using calibrated training images")
    pack.set_defaults(run=_pack)
    for command in (train, pack):
        command.add_argument("--max-side", type=_positive, default=256)
        command.add_argument("--holdout", type=_nonnegative, default=0, help="reserve every Nth image")
        command.add_argument("--no-masks", action="store_true", help="ignore the masks/ directory")

    survey = commands.add_parser("survey", help="stream all cameras into a CUDA directional mesh fit")
    survey.add_argument("scene", type=Path)
    survey.add_argument("mesh", type=Path, help="colored triangle mesh NPZ in camera coordinates")
    survey.add_argument("--texture", type=_nonnegative, default=2)
    survey.add_argument("--max-samples", type=_positive, help="total pixel budget (default 10 per face)")
    survey.add_argument("--out", type=Path, required=True)
    survey.set_defaults(run=_survey)

    image = commands.add_parser("render", help="render a camera from any compatible COLMAP scene")
    image.add_argument("model", type=Path)
    image.add_argument("scene", type=Path)
    image.add_argument("--image", required=True, help="exact COLMAP image name")
    image.add_argument("--rectify", action="store_true", help=rectify_help)
    image.add_argument("--max-side", type=_positive)
    image.add_argument("--out", type=Path, required=True)
    image.set_defaults(run=_render)
    for command in (train, demo, image):
        command.add_argument("--backend", choices=("cpu", "cuda"), default="cpu",
                             help="compute backend (default: cpu)")
    bake = commands.add_parser("export", help="bake a diffuse OBJ, MTL and PNG atlas")
    bake.add_argument("model", type=Path)
    bake.add_argument("--out", type=Path, required=True)
    bake.add_argument("--resolution", type=_positive)
    for command in (image, bake):
        command.add_argument("--max-bytes", type=_positive, help="absolute .msp download budget")
    bake.set_defaults(run=lambda a: export_obj(Model.load(a.model, max_bytes=a.max_bytes),
                                              a.out, a.resolution))

    args = parser.parse_args(argv)
    try:
        args.run(args)
    except (OSError, ValueError, KeyError, RuntimeError, np.linalg.LinAlgError) as exc:
        parser.error(str(exc))
