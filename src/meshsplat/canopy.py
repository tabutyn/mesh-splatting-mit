"""Encode camera-supported relief on selected MVD1 tiles as progressive MVD2."""

import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np
from PIL import Image

from .adaptive_surface import AdaptiveSurface
from .edge_fit import fit_edges
from .edit_index import write_paged_index
from .edit_stream import EditReader, write_edits
from .lod import Reader, _int
from .multiview import _image_names
from .surface_edits import surface_edits
from .surface_fit import fit_surface


def canopy_fraction(image):
    """Excess green is a scheduling hint only. It cannot authorize a vertex."""
    rgb = np.asarray(image.convert("RGB").resize((128, 128)), float).reshape(-1, 3)
    rgb = rgb[rgb.sum(axis=1) > 35]
    if not len(rgb):
        return 0.
    r, g, b = rgb.T
    green = ((2*g-r-b > np.maximum(7., .09*g)) & (g > .94*r) & (g > 1.05*b))
    return float(green.mean())


def candidate_tiles(reader, *, minimum_green=.75, minimum_observations=0):
    """Select L2 tiles using existing local photo atlases, without loading geometry."""
    if not 0 <= minimum_green <= 1 or not _int(minimum_observations, 0):
        raise ValueError("Invalid chart or observation threshold")
    for tile in reader.tiles:
        levels = tile["levels"]
        if len(levels) != 2 or levels[1]["observedEdges"] < minimum_observations:
            continue
        if not minimum_green:
            yield tile["id"]
            continue
        info = levels[0].get("texture") or levels[1].get("texture")
        if not info:
            continue
        bundle = reader.bundles[info["bundle"]]
        if (not _int(info.get("width"), 1, 4096) or not _int(info.get("height"), 1, 4096)
                or not _int(info.get("bytes"), 1, min(4*info["width"]*info["height"]+65536,
                                                       bundle["bytes"]))
                or not _int(info.get("offset"), 0, bundle["bytes"]-info["bytes"])):
            raise ValueError("Invalid photo range")
        data = reader._range(info)
        if len(data) != info["bytes"] or sha256(data).hexdigest() != info.get("sha256"):
            raise ValueError("Invalid photo checksum")
        if "codec" in info:
            from .detail_stream import decode_photo
            image = decode_photo(data, info)
        else:
            image = Image.open(BytesIO(data), formats=["WEBP"])
        with image:
            if image.size != (info["width"], info["height"]):
                raise ValueError("Invalid photo size")
            if canopy_fraction(image) >= minimum_green:
                yield tile["id"]


def measured_edits(field, reader, tile_id, *, step=.006, max_views=12, min_motion=.045,
                   edge_budget=384, max_faces=7800):
    """Keep seam-safe edits independent and retain each parent photo chart."""
    if not np.isfinite(min_motion) or min_motion < 0:
        raise ValueError("Expected a nonnegative relative motion threshold")
    patch = reader.decode(tile_id, charts=False)
    delta = fit_surface(field, patch, max_views=max_views, multiscale=True)
    # Motion is expressed as a fraction of the tile's original edge length.
    threshold = min_motion*reader.tiles[tile_id]["edgeMeters"]
    delta[np.linalg.norm(delta, axis=1) < threshold] = 0
    splits = list(fit_edges(field, patch, delta, max_views=max_views, step=step, budget=edge_budget))
    yield from splits
    yield from surface_edits(patch, delta, reserved=splits, step=step, max_faces=max_faces)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path, help="Canonical MVM mesh")
    parser.add_argument("manifest", type=Path, help="MVD1 manifest bound to the mesh")
    parser.add_argument("scene", type=Path, help="Calibrated COLMAP scene")
    parser.add_argument("depths", type=Path, help="Masked stereo depths from meshsplat-depth")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--transform", type=Path, help="Bake JSON with scale and offset")
    parser.add_argument("--exclude-file", type=Path)
    parser.add_argument("--minimum-green", type=float, default=.75,
                        help="Minimum fraction of green pixels, or 0 for all L2 tiles")
    parser.add_argument("--minimum-observations", type=int, default=0)
    parser.add_argument("--max-views", type=int, default=12)
    parser.add_argument("--step", type=float, default=.006, help="Fine quantization in mesh units")
    parser.add_argument("--min-motion", type=float, default=.045)
    parser.add_argument("--edge-budget", type=int, default=384)
    args = parser.parse_args(argv)
    t = json.loads(args.transform.read_bytes()) if args.transform else dict(scale=1., offset=[0.]*3)
    exclude = _image_names(args.exclude_file) if args.exclude_file else ()
    field = AdaptiveSurface.from_scene(args.scene, args.depths, scale=t["scale"],
                                       offset=t["offset"], exclude=exclude, depth_only=True)
    reader = Reader(args.base, args.manifest)
    ids = candidate_tiles(reader, minimum_green=args.minimum_green,
                          minimum_observations=args.minimum_observations)
    edits = ((k, measured_edits(field, reader, k, step=args.step, max_views=args.max_views,
                                min_motion=args.min_motion, edge_budget=args.edge_budget)) for k in ids)
    write_edits(reader, args.out, edits, step=args.step, method="gzip", inherit=True)
    manifest = args.out/"manifest.json"
    report = EditReader(reader, manifest).verify()
    descriptor = write_paged_index(manifest, rows_per_page=12)
    print(json.dumps(dict(descriptor=descriptor, verification=report)))


if __name__ == "__main__":
    main()
