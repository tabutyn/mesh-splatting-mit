"""Estimate baked lighting on MVM charts and write an MVL1 light field."""

import argparse
import json
from pathlib import Path
from urllib.parse import quote
from zipfile import BadZipFile

import numpy as np

from . import illumination, lightfield, sky
from .lod import read_base
from .photos import _resample


def _profile(report):
    fit = report["groups"].get("pooled")
    if not fit or not fit["strength"]:
        # Match the public viewer's defaults. A flat surface cannot tell
        # us where the original sun was, so do not present this as a fit.
        return dict(ambient=.42, sky=.21, direct=.37, cast=.6, reference=.74,
                    azimuth=195., elevation=38.), "fallback"
    light = fit["light"]
    x, y, z = light["direction"]
    azimuth = float(np.degrees(np.arctan2(x, -z)) % 360.)
    elevation = float(np.degrees(np.arcsin(np.clip(y, -1., 1.))))
    profile = {k: light[k] for k in ("ambient", "sky", "direct", "cast")}
    profile.update(azimuth=azimuth, elevation=max(2., elevation),
                   reference=float(np.clip(fit["reference"], .2, 1.)))
    if report.get("chroma", {}).get("enabled"):
        for key in ("gainChroma", "skyChroma"):
            profile[key] = report["chroma"][key]
    return profile, "fit"


def _paired_luminance(primary, secondary, resolution, ids):
    # Compare samples at the same barycentric positions. A partially
    # invalid bilinear footprint cannot supply a matching observation.
    x = np.arange(256)/255.
    lut = np.where(x <= .04045, x/12.92, ((x+.055)/1.055)**2.4).astype(np.float32)
    luma = np.array([.2126, .7152, .0722], np.float32)
    result = np.zeros((len(ids), 2))
    for start in range(0, len(ids), 2048):
        sl = slice(start, start+2048)
        a, b = primary[ids[sl]], secondary[ids[sl]]
        values = np.stack((lut[a[:, :, :3]]@luma, a[:, :, 3] > 0), axis=2)
        left = _resample(values, resolution, 6)
        right = lut[b[:, :, :3]]@luma
        valid = (left[:, :, 1] >= .999) & (b[:, :, 3] > 0)
        taps = valid.sum(1)
        for k, y in enumerate((left[:, :, 0], right)):
            result[sl, k] = np.where(taps >= 9, (y*valid).sum(1)/np.maximum(taps, 1), 0.)
    return result


def photo_evidence(base, directory, camera_groups, *, limit=160000):
    """Build face labels and optional CapturePairs from a photos.fit cache.

    camera_groups follows calibrated frame order. A group represents one
    capture condition. Only cross-group camera pairs need chart reads.
    """
    root = Path(directory)
    metadata = json.loads((root/"photos.json").read_text(encoding="utf-8"))
    n = len(base.faces)
    if (not isinstance(metadata, dict) or metadata.get("baseSha256") != base.sha256
            or metadata.get("triangles") != n):
        raise ValueError("Photo samples belong to a different mesh")
    res = metadata.get("resolution")
    if type(res) is not int or not 4 <= res <= 32:
        raise ValueError("Expected a chart resolution of 4–32")
    groups = np.asarray(camera_groups)
    if (groups.ndim != 1 or len(groups) != metadata.get("cameras") or not len(groups)
            or groups.dtype.kind not in "iu" or np.min(groups) < 0 or np.max(groups) > 2**31-1):
        raise ValueError("Expected a nonnegative group ID per calibrated camera")
    if type(limit) is not int or limit < 1:
        raise ValueError("Expected a positive camera-pair sample limit")
    groups = groups.astype(np.int32)
    with np.load(root/"sources.npz", allow_pickle=False) as src:
        selected = src["selected"]
        peers = src["peers"] if "peers" in src else None
    for index in (selected, peers):
        if index is not None and (index.shape != (n,) or index.dtype.kind not in "iu"
                                  or index.min() < -1 or index.max() >= len(groups)):
            raise ValueError("Invalid camera index in cached photo samples")
    labels = np.where(selected >= 0, groups[selected], -1)
    if peers is None:
        if metadata.get("crossCheck"):
            raise ValueError("Missing check-view camera indices")
        return labels, None
    if np.any((peers >= 0) & ((selected < 0) | (peers == selected))):
        raise ValueError("Invalid check-view pairing")
    primary = np.load(root/"charts.npy", mmap_mode="r", allow_pickle=False)
    secondary = np.load(root/"checks.npy", mmap_mode="r", allow_pickle=False)
    if (not isinstance(primary, np.ndarray) or not isinstance(secondary, np.ndarray)
            or primary.shape != (n, res*(res+1)//2, 4) or secondary.shape != (n, 21, 4)
            or primary.dtype != np.uint8 or secondary.dtype != np.uint8):
        raise ValueError("Invalid cached chart dimensions or type")
    ids = np.flatnonzero((peers >= 0) & (labels != groups[peers]))
    if len(ids) > limit:
        ids = np.sort(np.random.default_rng(42).choice(ids, limit, replace=False))
    levels = _paired_luminance(primary, secondary, res, ids)
    valid = (levels > 0).all(1)
    ids = ids[valid]
    cameras = np.column_stack((selected[ids], peers[ids])).astype(np.int64)
    return labels, illumination.CapturePairs(ids, cameras, groups[cameras], levels[valid])


def _lengths(base):
    """Mean length of outgoing oriented triangle edges, as in vertex_frames."""
    distance = np.zeros(len(base.vertices))
    count = np.zeros(len(base.vertices))
    for start in range(0, len(base.faces), 100000):
        f = base.faces[start:start+100000]
        for k in range(3):
            a, b = f[:, k], f[:, (k+1) % 3]
            length = np.linalg.norm(base.vertices[a]-base.vertices[b], axis=1)
            np.add.at(distance, a, length)
            np.add.at(count, a, 1)
    return distance/np.maximum(count, 1.)


def _add_sun_rays(base, options, backend):
    extra = []
    seen = set()
    dirs = options["directions"]
    mask = options["visibility"]
    for candidate in options.get("shadow_directions", {}).values():
        axis = np.asarray(candidate, dtype=float)
        if (axis.shape != (3,) or axis[1] <= 0 or not np.isclose(np.linalg.norm(axis), 1.)):
            raise ValueError("Expected above-horizon unit source directions")
        if tuple(axis) not in seen and not np.any(np.sum((dirs-axis)**2, axis=1) < 1.e-10):
            seen.add(tuple(axis))
            extra.append(axis)
            if len(extra)+len(dirs) > 4096:
                raise ValueError("At most 4096 sky and sun directions are supported together")
    if not extra:
        return
    added = sky.trace_visibility(base.vertices, base.faces, options["normals"], _lengths(base),
                                 extra, backend=backend)
    # Repack only the extra bits. The uniform sky integral stays unchanged.
    bits = np.zeros((len(base.vertices), (len(dirs)+len(extra)+7)//8), dtype=np.uint8)
    bits[:, :mask.shape[1]] = mask
    if len(dirs) % 8:
        bits[:, len(dirs)//8] &= (1 << (len(dirs) % 8))-1
    for i in range(len(extra)):
        k = len(dirs)+i
        bits[:, k//8] |= ((added[:, i//8] >> (i % 8)) & 1) << (k % 8)
    options.update(directions=np.vstack((dirs, extra)), visibility=bits)


def _lighting(base, cached, backend, samples):
    if cached is not None:
        fields = illumination.load_inputs(base, sky=cached)
        for name in ("normals", "sky", "directions"):
            fields[name] = illumination._measurements(fields[name])
        n, dirs = len(base.vertices), fields["directions"]
        if (dirs.ndim != 2 or dirs.shape[1] != 3 or not 1 <= len(dirs) <= 4096
                or fields["visibility"].shape != (n, (len(dirs)+7)//8)
                or fields["visibility"].dtype != np.uint8
                or fields["normals"].shape != (n, 3) or fields["sky"].shape != (n,)
                or not np.allclose(np.linalg.norm(dirs, axis=1), 1., atol=1.e-4)
                or not np.allclose(np.linalg.norm(fields["normals"], axis=1), 1., atol=1.e-4)
                or not np.all((fields["sky"] >= 0.) & (fields["sky"] <= 1.))):
            raise ValueError("Invalid precomputed sky measurements")
        return fields
    field = sky.sky_field(base.vertices, base.faces, samples=samples, backend=backend)
    return dict(normals=field.normals, sky=field.sky, directions=field.dirs,
                visibility=field.visibility)


def _json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n", encoding="utf-8")


def _emit(base, output, url, fields, codes, profile, source):
    output.parent.mkdir(parents=True, exist_ok=True)
    result = lightfield.write(output, base, fields["normals"], codes, fields["sky"])
    result.update(url=url or quote(output.name), profile=profile)
    if source == "fallback":
        result["profileSource"] = "fallback"
    _json(Path(str(output)+".json"), result)
    return result


def build(mesh, output, *, backend="cpu", samples=64, sky_path=None, save_sky=None,
          groups=None, pairs=None, sun=None, photos=None, camera_groups=None,
          url=None, report=None, preview=None, preview_output=None, preview_sky=None,
          preview_url=None, chroma=True):
    """Write an MVL1 and adjacent .mvl.json descriptor, optionally also a preview.

    File parameters accept strings and Paths. A precomputed sky archive
    must have been generated for this exact mesh. A photo cache and
    per-camera groups can replace explicit per-face labels and paired taps.
    """
    if backend not in ("cpu", "cuda") or type(samples) is not int or not 1 <= samples <= 4096:
        raise ValueError("Expected cpu or cuda and 1–4096 sky directions")
    if (photos is None) != (camera_groups is None):
        raise ValueError("Use --photos and --camera-groups together")
    if photos is not None and (groups is not None or pairs is not None):
        raise ValueError("Choose photo-cache inputs or explicit group and pair arrays")
    if pairs is not None and groups is None:
        raise ValueError("Camera-pair evidence requires per-face group assignments")
    if preview is None and any(x is not None for x in (preview_sky, preview_output, preview_url)):
        raise ValueError("Preview options require a preview mesh")
    output = Path(output)
    outputs = [output, Path(str(output)+".json")]
    if preview is not None:
        default = output.with_name(output.stem+"-preview"+output.suffix)
        preview_output = Path(preview_output) if preview_output else default
        outputs.extend((preview_output, Path(str(preview_output)+".json")))
    inputs = (mesh, sky_path, groups, pairs, sun, camera_groups, preview, preview_sky)
    outputs.extend(Path(x) for x in (report, save_sky) if x is not None)
    blocked = {Path(x).resolve() for x in inputs if x is not None}
    if photos is not None:
        blocked.update((Path(photos)/name).resolve() for name in
                       ("photos.json", "sources.npz", "charts.npy", "checks.npy"))
    paths = {p.resolve() for p in outputs}
    if paths & blocked or len(paths) != len(outputs):
        raise ValueError("Select distinct input and output files")
    if any(p.is_dir() for p in outputs):
        raise ValueError("Expected output files, not directories")
    base = read_base(mesh)
    options = illumination.load_inputs(base, groups=groups, pairs=pairs, sun=sun)
    if photos is not None:
        group_ids = np.load(camera_groups, allow_pickle=False)
        options["groups"], options["observations"] = photo_evidence(base, photos, group_ids)
    if "shadow_directions" in options:
        labels = np.unique(options["groups"]) if "groups" in options else (0,)
        if not any(int(k) in options["shadow_directions"] for k in labels):
            raise ValueError("No supplied sun direction matches an active capture group")
    options.update(_lighting(base, sky_path, backend, samples))
    _add_sun_rays(base, options, backend)
    codes, fit = illumination.calibrate(base.vertices, base.faces,
                                        illumination.chart_colors(mesh), chroma=chroma, **options)
    profile, source = _profile(fit)
    if preview is not None:
        # Check the preview binding and transfer before replacing either
        # field. A stale preview cache must not leave a mixed output set.
        quick = read_base(preview)
        field = _lighting(quick, preview_sky, backend, samples)
        transferred = illumination.transfer_gain(base.vertices, options["normals"], codes,
                                                  quick.vertices, field["normals"], _lengths(quick))
    if save_sky is not None:
        path = Path(save_sky)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as stream:
            np.savez(stream, source=base.sha256, normals=options["normals"], sky=options["sky"],
                     dirs=options["directions"], visibility=options["visibility"])
    result = _emit(base, output, url, options, codes, profile, source)
    if preview is not None:
        _emit(quick, preview_output, preview_url, field, transferred, profile, source)
    if report is not None:
        _json(Path(report), dict(fit, baseSha256=base.sha256, profileSource=source))
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mesh", type=Path, help="Photographed MVM1 or MVM2")
    parser.add_argument("--out", dest="output", type=Path, required=True, help="Output .mvl file")
    parser.add_argument("--url", help="Override the URL relative to the descriptor")
    parser.add_argument("--backend", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--samples", type=int, default=64, help="Number of uniform sky rays")
    parser.add_argument("--sky", dest="sky_path", type=Path, help="Reuse precomputed sky NPZ")
    parser.add_argument("--save-sky", type=Path, help="Save sky and visibility for reuse")
    parser.add_argument("--groups", type=Path, help="NPY capture group per face")
    parser.add_argument("--pairs", type=Path, help="NPZ of matched camera observations")
    parser.add_argument("--photos", type=Path, help="Directory from meshsplat-photos fit")
    parser.add_argument("--camera-groups", type=Path, help="NPY group per camera for --photos")
    parser.add_argument("--sun", type=Path, help="JSON mapping from group IDs to sun directions")
    parser.add_argument("--report", type=Path, help="Write diagnostics to a separate JSON file")
    parser.add_argument("--no-chroma", dest="chroma", action="store_false",
                        help="Estimate scalar illumination only")
    parser.add_argument("--preview", type=Path, help="Simplified MVM in the same frame")
    parser.add_argument("--preview-out", dest="preview_output", type=Path)
    parser.add_argument("--preview-sky", type=Path)
    parser.add_argument("--preview-url")
    try:
        result = build(**vars(parser.parse_args(argv)))
    except (ValueError, OSError, KeyError, RuntimeError, ImportError, BadZipFile,
            TypeError, EOFError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
