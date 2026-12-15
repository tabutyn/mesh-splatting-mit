"""Check recovered vertices against calibrated depth maps without changing the mesh."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .bake import mesh_fingerprint
from .colmap import read_scene
from .completion import _VERTEX_FLAGS
from .support import _center_key, _maps, measure


def _read_patch(folder):
    report = json.loads((folder / "completion.json").read_text(encoding="utf-8"))
    info = report["provenance"]
    if (info["version"] != 1 or info["flags"] != _VERTEX_FLAGS
            or info["file"] != "vertex_provenance.npy" or info["dtype"] != "uint8"):
        raise ValueError("Unsupported completion provenance")
    flags = np.load(folder / "vertex_provenance.npy", allow_pickle=False)
    with np.load(folder / "mesh.npz", allow_pickle=False) as source:
        vertices = source["vertices"]
        if mesh_fingerprint(vertices, source["faces"]) != info["mesh_sha256"]:
            raise ValueError("Mesh hash does not match completion report")
    if (flags.dtype != np.uint8 or flags.shape != (len(vertices),)
            or hashlib.sha256(flags).hexdigest() != info["flags_sha256"]):
        raise ValueError("Vertex flags do not match completion report")
    start = report["input_vertices"]
    if (type(start) is not int or not 0 <= start <= len(flags)
            or len(flags) != report["output_vertices"] or (flags[:start] != 1).any()
            or not np.isin(flags[start:], [2, 4, 8, 18]).all()):
        raise ValueError("Invalid completion vertex roles or counts")
    # Missing accepted increments could otherwise leak fitting cameras into
    # the exclusion run even when the geometry and flag hashes are intact.
    cursor = start
    for step in report["increments"]:
        size = step["added_vertices"]
        if step["start_vertex"] != cursor or type(size) is not int or size < 0:
            raise ValueError("Invalid completion increment range")
        cursor += size
    if cursor != len(flags):
        raise ValueError("Incomplete completion increment list")
    return report, vertices[start:].copy(), flags[start:]


def _used_centers(scene, report, pitch):
    frames, _ = read_scene(scene, with_points=False)
    by_name = {f.name: i for i, f in enumerate(frames)}
    used = set()
    for step in report["increments"]:
        if not step["added_vertices"]:
            continue
        if step["reference"] not in by_name:
            raise ValueError("Unknown reference camera in completion report")
        used.add(by_name[step["reference"]])
        if not step["pairs"]:
            raise ValueError("Missing stereo pairs in accepted increment")
        for a, b in step["pairs"]:
            for index in (a, b):
                if type(index) is not int or not 0 <= index < len(frames):
                    raise ValueError("Invalid stereo camera index in completion report")
                used.add(index)
    return {_center_key(frames[i].camera, pitch) for i in used}


def audit_completion(scene, recovered, depths, *, pitch, min_confidence=.1, exclude_used=False):
    """Count corroboration and free-space contradictions by completion role."""
    if not np.isfinite(pitch) or pitch <= 0 or not 0 <= min_confidence <= 1:
        raise ValueError("Expected a positive voxel size and confidence in [0, 1]")
    scene, recovered, depths = map(Path, (scene, recovered, depths))
    report, vertices, flags = _read_patch(recovered)
    result = dict(added_vertices=len(vertices), voxel_size=pitch, min_confidence=min_confidence,
                  mesh_sha256=report["provenance"]["mesh_sha256"], exclude_used=exclude_used,
                  maps=0, excluded_maps=0, viewpoints=0, groups={})
    agree = free = np.zeros(0, np.int64)
    if len(vertices):
        blocked = _used_centers(scene, report, pitch) if exclude_used else set()
        maps, _, count = _maps(scene, depths, min_confidence, pitch)

        def eligible():
            for frame in maps:
                if blocked and _center_key(frame.camera, pitch) in blocked:
                    result["excluded_maps"] += 1
                else:
                    yield frame

        evidence = measure(vertices, eligible(), [], pitch=pitch, require_agreement=False)
        result.update(maps=count-result["excluded_maps"], viewpoints=evidence.viewpoints)
        agree, free = evidence.agreement, evidence.free_space
    for role in ("anchor", "stereo_confirmed", "inferred"):
        selected = (flags & _VERTEX_FLAGS[role]) != 0
        a, b = agree[selected], free[selected]
        result["groups"][role] = dict(
            vertices=len(a), at_least_two=int((a >= 2).sum()),
            no_votes=int(((a == 0) & (b == 0)).sum()),
            more_conflicts=int((b > a).sum()), strong_conflicts=int((b >= a+3).sum()))
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=Path)
    parser.add_argument("recovered", type=Path, help="Output directory of meshsplat-complete")
    parser.add_argument("depths", type=Path)
    parser.add_argument("--voxel-size", required=True, type=float, help="Fusion pitch in calibration units")
    parser.add_argument("--min-confidence", type=float, default=.1)
    parser.add_argument("--exclude-used", action="store_true",
                        help="Exclude the centers of all contributing reference and stereo cameras")
    args = parser.parse_args(argv)
    try:
        result = audit_completion(args.scene, args.recovered, args.depths, pitch=args.voxel_size,
                                  min_confidence=args.min_confidence, exclude_used=args.exclude_used)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
