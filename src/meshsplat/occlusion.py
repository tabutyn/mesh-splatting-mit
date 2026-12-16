"""Find false foreground faces with corroborated geometry behind them.

Read the *encoded* base so the decision is bound to the exact quantized
geometry, triangle order and page boundaries the viewer will draw. Nothing
in the base, its refinements or its photographs is changed.
"""

import argparse
from functools import lru_cache
import hashlib
from itertools import groupby
import json
from pathlib import Path

import numpy as np
from PIL import Image

from .colmap import asset_path, read_scene
from .fusion import _load_depth
from .lod import read_base
from .support import _center_key


_BLOCK = 192
_RULES = {
    "minConfidence": .4, "minConsistentNeighbors": 3,
    "neighborVoxels": .75, "neighborRelative": .005,
    "matchVoxels": 2., "matchRelative": .012,
    "majority": "strict", "minFreeViews": 3, "freePerMatch": 2,
    "minReplacementViews": 3, "replacementPerLossViews": 3,
    "minSpreadDegrees": 1., "replacementPerLossRays": 5,
    "replacementPerReliableHole": 10, "maxMatchedHoles": 0,
}


def _draw(vertices, faces, bounds, matrix, planes, hidden, depth, owner, behind):
    """Two-sided pixel-center depth test. Compile the same loop with optional Numba.

    For homogeneous image positions A,B,C, the weights before perspective
    normalization are dot((x,y,1), cross(B,C)) / det(A,B,C) and cyclic
    permutations. Their sum is inverse camera Z. A triangle crossing the eye
    plane can still hit the screen, so only bound it by the viewport.
    """
    h, w = depth.shape
    t = np.empty((3, 3), np.float64)
    for block in range(len(bounds)):
        visible = True
        for j in range(5):
            upper = planes[j, 3]
            for k in range(3):
                side = 1 if planes[j, k] > 0 else 0
                upper += planes[j, k] * bounds[block, side, k]
            if upper < 0:
                visible = False
                break
        if not visible:
            continue
        for face in range(block*_BLOCK, min(len(faces), (block+1)*_BLOCK)):
            for j in range(3):
                v = faces[face, j]
                for k in range(3):
                    t[j, k] = (matrix[k, 0]*vertices[v, 0] + matrix[k, 1]*vertices[v, 1]
                               + matrix[k, 2]*vertices[v, 2] + matrix[k, 3])
            ax, ay, az = t[0, 0], t[0, 1], t[0, 2]
            bx, by, bz = t[1, 0], t[1, 1], t[1, 2]
            cx, cy, cz = t[2, 0], t[2, 1], t[2, 2]
            if (max(az, bz, cz) <= 0 or max(ax, bx, cx) < 0 or max(ay, by, cy) < 0
                    or min(ax-w*az, bx-w*bz, cx-w*cz) > 0
                    or min(ay-h*az, by-h*bz, cy-h*cz) > 0):
                continue
            x0, x1, y0, y1 = 0, w, 0, h
            if min(az, bz, cz) > 0:
                x0 = int(np.floor(max(0., min(ax/az, bx/bz, cx/cz))))
                x1 = int(np.ceil(min(float(w), max(ax/az, bx/bz, cx/cz))))
                y0 = int(np.floor(max(0., min(ay/az, by/bz, cy/cz))))
                y1 = int(np.ceil(min(float(h), max(ay/az, by/bz, cy/cz))))
            ux, uy, uz = by*cz-bz*cy, bz*cx-bx*cz, bx*cy-by*cx
            vx, vy, vz = cy*az-cz*ay, cz*ax-cx*az, cx*ay-cy*ax
            wx, wy, wz = ay*bz-az*by, az*bx-ax*bz, ax*by-ay*bx
            det = ax*ux+ay*uy+az*uz
            if det == 0:
                continue
            keep = len(hidden) != 0 and not hidden[face]
            for y in range(y0, y1):
                u, v, r = uy*(y+.5)+uz, vy*(y+.5)+vz, wy*(y+.5)+wz
                for x in range(x0, x1):
                    a = (u+ux*(x+.5))/det
                    b = (v+vx*(x+.5))/det
                    c = (r+wx*(x+.5))/det
                    inv = a+b+c
                    if inv <= 0 or min(a, b, c) < -1e-9*inv:
                        continue
                    z = 1./inv
                    if z < depth[y, x]:
                        depth[y, x], owner[y, x] = z, face
                    if keep and z < behind[y, x]:
                        behind[y, x] = z


@lru_cache(maxsize=3)
def _kernel(backend):
    if backend not in ("auto", "python", "numba"):
        raise ValueError("Expected auto, python or numba backend")
    if backend != "python":
        try:
            from numba import njit
        except ModuleNotFoundError as exc:
            if backend == "numba" or exc.name != "numba":
                raise
        else:
            return njit(cache=True, nogil=True)(_draw)
    return _draw


class _Surface:
    def __init__(self, vertices, faces, backend):
        self.vertices = np.ascontiguousarray(vertices, dtype=np.float64)
        self.faces = np.ascontiguousarray(faces, dtype=np.int32)
        self.backend = backend
        self.draw = _kernel(backend)
        count = (len(faces)+_BLOCK-1)//_BLOCK
        self.bounds = np.empty((count, 2, 3))
        for start in range(0, count, 128):
            sl = slice(start*_BLOCK, (start+128)*_BLOCK)
            points = self.vertices[self.faces[sl].ravel()]
            first = np.arange(0, len(points), 3*_BLOCK)
            target = self.bounds[start:start+len(first)]
            target[:, 0] = np.minimum.reduceat(points, first, axis=0)
            target[:, 1] = np.maximum.reduceat(points, first, axis=0)

    def render(self, camera, hidden=None):
        w, h = camera.width, camera.height
        proj = camera.intrinsics @ np.column_stack((camera.rotation, camera.translation))
        u, v, z = proj
        planes = np.stack((z, u, v, w*z-u, h*z-v))
        depth = np.full((h, w), np.inf)
        owner = np.full((h, w), -1, dtype=np.int32)
        if hidden is None:
            hidden = np.empty(0, bool)
            after = np.empty((0, 0))
        else:
            if hidden.shape != (len(self.faces),) or hidden.dtype != np.bool_:
                raise ValueError("Expected one visibility decision per face")
            after = np.full((h, w), np.inf)
        self.draw(self.vertices, self.faces, self.bounds, proj, planes, hidden, depth, owner, after)
        return depth, owner, after


def _reliable(depth, confidence, land, pitch):
    """Require local agreement. Do not let an isolated depth carve a silhouette."""
    valid = (depth > 0) & (confidence >= _RULES["minConfidence"]) & land
    tol = np.maximum(_RULES["neighborVoxels"]*pitch, _RULES["neighborRelative"]*depth)
    votes = np.zeros(depth.shape, np.uint8)
    for axis in (0, 1):
        for offset in (-1, 1):
            votes += np.roll(valid, offset, axis) & (
                np.abs(depth-np.roll(depth, offset, axis)) <= tol)
    valid[[0, -1], :] = False
    valid[:, [0, -1]] = False
    return valid & (votes >= _RULES["minConsistentNeighbors"])


def _mask(scene, frame, shape):
    folder = scene/"masks"
    if not folder.is_dir():
        return np.ones(shape, bool)
    path = asset_path(folder, frame.name)
    if not path.is_file():
        path = asset_path(folder, frame.name+".png")
    with Image.open(path) as image:
        if image.size != (frame.camera.width, frame.camera.height):
            raise ValueError(f"Mask dimensions disagree for {frame.name}")
        return np.asarray(image.convert("L").resize(shape[::-1], Image.Resampling.NEAREST)) > 0


def _votes(owner, visible, good, match, free, after=None, new=None, hidden=None):
    """Sparse face counts for one view. A camera has at most one vote per face."""
    if after is None:
        ids, inv, count = np.unique(owner[good], return_inverse=True, return_counts=True)
        yes = np.bincount(inv[match[good]], minlength=len(ids))*2 > count
        no = np.bincount(inv[free[good]], minlength=len(ids))*2 > count
        return ids, np.column_stack((yes, no))
    touched = visible & hidden[owner]
    ids, inv = np.unique(owner[touched], return_inverse=True)

    def tally(flag):
        return np.bincount(inv[flag[touched]], minlength=len(ids))

    checked = tally(good)
    recovered = tally(good & free & new)
    lost = tally(good & match & ~new)
    missing = ~np.isfinite(after)
    return ids, np.column_stack((2*recovered > checked, 2*lost > checked, recovered, lost,
                                 tally(good & missing), tally(good & match & missing),
                                 tally(missing)))


def _combine(rows):
    """Count coincident cameras once, even when their field of view differs."""
    if len(rows) == 1:
        return rows[0]
    ids, inv = np.unique(np.concatenate([row[0] for row in rows]), return_inverse=True)
    values = np.concatenate([row[1] for row in rows])
    merged = np.zeros((len(ids), values.shape[1]), dtype=values.dtype)
    np.maximum.at(merged, inv, values)
    if merged.shape[1] == 2:
        merged[:, 1] &= ~merged[:, 0]  # Positive surface evidence wins.
    else:
        merged[merged[:, 1] > 0, 0] = 0  # A majority loss overrides a restoration.
    return ids, merged


def _admit(counts, directions, *, preserve_matches=False, preserve_coverage=False):
    hits, losses, restored, lost, missing, lost_to_hole, holes = counts.T
    # Directions point from a face centroid toward distinct optical centers.
    # Limit the influence of bursts along an almost identical viewing ray.
    dispersed = np.linalg.norm(directions, axis=1) <= hits*np.cos(np.radians(_RULES["minSpreadDegrees"]))
    confirmed = ((hits >= _RULES["minReplacementViews"]) & dispersed &
                 (hits >= _RULES["replacementPerLossViews"]*losses) &
                 (restored >= _RULES["replacementPerLossRays"]*lost) &
                 (lost_to_hole <= _RULES["maxMatchedHoles"]) &
                 (_RULES["replacementPerReliableHole"]*missing <= restored))
    if preserve_matches:
        confirmed &= lost == 0
    if preserve_coverage:
        confirmed &= holes == 0
    return confirmed


def _audit(visible, good, match, free, after, new, new_free):
    missing = ~np.isfinite(after)
    return {key: int(mask.sum()) for key, mask in (
        ("visibleLand", visible), ("reliable", good), ("matched", good & match),
        ("free", good & free), ("gained", good & ~match & new), ("lost", good & match & ~new),
        ("afterMatched", good & new), ("afterFree", good & new_free),
        ("newHoles", visible & missing), ("reliableHoles", good & missing),
        ("lostToHole", good & match & missing))}


def _inputs(scene, depths, pitch):
    frames, _ = read_scene(scene, with_points=False)
    cameras = {f.name: f for f in frames}
    table = {}
    for path in sorted(depths.glob("*.npz")):
        with np.load(path, allow_pickle=False) as archive:
            name = str(archive["name"].item())
        if name not in cameras or name in table:
            raise ValueError(f"Unknown or duplicate camera {name}")
        table[name] = path
    if not table:
        raise ValueError("No depth maps")
    manifest = depths/"depths.json"
    if manifest.is_file():
        expected = [r["name"] for r in json.loads(manifest.read_bytes())["frames"]]
        if set(expected) != set(table) or len(expected) != len(table):
            raise ValueError("Depth maps disagree with depths.json")
    sequence = [(i, f, table[f.name]) for i, f in enumerate(frames) if f.name in table]

    def key(row):
        return _center_key(row[1].camera, pitch)

    groups = [list(rows) for _, rows in groupby(sorted(sequence, key=key), key=key)]
    return cameras, groups


def _evaluate(surface, scene, cameras, groups, pitch, preserve_matches, preserve_coverage,
              progress, compare_coverage=False, *, fallback=None):
    n = len(surface.faces)
    total = sum(map(len, groups))
    checked = []
    withdraw = np.zeros(n, bool) if fallback is not None else None

    def observe(stage, hidden=None):
        done = 0
        for group in groups:
            rows = []
            for index, frame, path in group:
                item = _load_depth(path, cameras, .1)
                if item.name != frame.name:
                    raise ValueError("Camera changed between passes")
                land = _mask(scene, frame, item.depth.shape)
                depth, ids, after = surface.render(item.camera, hidden)
                visible = (ids >= 0) & land
                good = visible & _reliable(item.depth, item.confidence, land, pitch)
                tolerance = np.maximum(_RULES["matchVoxels"]*pitch, _RULES["matchRelative"]*item.depth)
                match = np.abs(depth-item.depth) <= tolerance
                free = depth < item.depth-tolerance
                if hidden is None:
                    rows.append(_votes(ids, visible, good, match, free))
                else:
                    # Fallback fragments are depth-tested against each other
                    # only where the entire retained mesh left a pixel empty.
                    # The nearest of *all* original faces then wins. Never use
                    # such a pixel as a new replacement vote: the original
                    # hit is no farther than the disputed foreground.
                    if fallback is not None:
                        holes = ~np.isfinite(after)
                        if stage == "audit" or np.any(holes & visible):
                            original = np.minimum(depth, fallback.render(item.camera)[0])
                            after[holes] = original[holes]
                    new = np.abs(after-item.depth) <= tolerance
                    if stage in ("audit", "coverage"):
                        if fallback is None:
                            stats = _audit(visible, good, match, free, after, new,
                                           after < item.depth-tolerance)
                        else:
                            # Previously empty retained rays already used the
                            # fallback. They cannot acquire a retained hit by
                            # excluding more triangles.
                            before = np.where(np.isfinite(depth), depth, original)
                            previous = np.abs(before-item.depth) <= tolerance
                            lost = good & previous & ~new
                            withdraw[ids[lost]] = True
                            all_land = land & np.isfinite(original)
                            all_good = all_land & _reliable(item.depth, item.confidence, land, pitch)
                            stats = _audit(all_land, all_good, np.abs(original-item.depth) <= tolerance,
                                           original < item.depth-tolerance, after, new,
                                           after < item.depth-tolerance)
                            stats.update(fallbackLand=int((all_land & holes).sum()),
                                         reliableFallback=int((all_good & holes).sum()),
                                         gainedFromPrior=int((all_good & ~previous & new).sum()),
                                         lostFromPrior=int(lost.sum()))
                        checked.append(dict(index=index, name=frame.name, **stats))
                    else:
                        rows.append(_votes(ids, visible, good, match, free, after, new, hidden))
                done += 1
                if progress:
                    progress(stage, done, total)
            if rows:
                yield group[0][1].camera.center, _combine(rows)

    votes = np.zeros((n, 2), np.uint32)
    for _, (ids, count) in observe("votes"):
        votes[ids] += count
    matched, free = votes.T
    if not matched.any():
        raise ValueError("No calibrated depth agrees with the base. Check the alignment and units")
    candidate = (free >= _RULES["minFreeViews"]) & (free >= _RULES["freePerMatch"]*matched)
    del matched, free, votes
    suspects = np.flatnonzero(candidate)
    selections = [np.zeros(n, bool)]
    if compare_coverage:
        selections.append(np.zeros(n, bool))
    if len(suspects):
        # Keep the larger counters only for faces actually in dispute.
        lookup = np.full(n, -1, dtype=np.int32)
        lookup[suspects] = np.arange(len(suspects), dtype=np.int32)
        counts = np.zeros((len(suspects), 7), np.int64)
        direction = np.zeros((len(suspects), 3))
        for center, (ids, row) in observe("replacement", candidate):
            locations = lookup[ids]
            counts[locations] += row
            restored = row[:, 0] > 0
            points = surface.vertices[surface.faces[ids[restored]]].mean(axis=1)
            ray = center-points
            direction[locations[restored]] += ray / np.maximum(
                np.linalg.norm(ray, axis=1, keepdims=True), 1e-30)
        for j, final in enumerate(selections):
            final[suspects] = _admit(counts, direction, preserve_matches=preserve_matches,
                                     preserve_coverage=preserve_coverage or j > 0)
        del lookup, counts, direction

    # Restoring any unproven faces can occlude a proposed replacement. Measure
    # the resulting partial selection again, including all camera silhouettes.
    for j, final in enumerate(selections):
        # A trial may reach the fallback, but a restored foreground face
        # can block it. Reinstate every displaced matching face, then audit
        # again. If blockers cascade, abandon this layer conservatively.
        rolled_back = 0
        for attempt in range(9):
            checked = []
            if withdraw is not None:
                withdraw.fill(False)
            for _ in observe("coverage" if j else "audit", final):
                pass
            if withdraw is None or not withdraw.any():
                break
            if not final[withdraw].all() or attempt == 8:
                raise ValueError("Visibility audit could not restore the preceding layer")
            if attempt == 7:
                withdraw[:] = final
            rolled_back += int(withdraw.sum())
            final[withdraw] = False
        checked.sort(key=lambda row: row["index"])
        totals = {k: sum(row[k] for row in checked) for k in checked[0] if k not in ("name", "index")}
        if (totals["lostToHole"] or (preserve_matches and totals["lost"])
                or ((preserve_coverage or j > 0) and totals["newHoles"])):
            raise ValueError("Selected visibility mask failed the preservation audit")
        report = dict(candidateTriangles=len(suspects), hiddenTriangles=int(final.sum()),
                      viewpoints=len(groups), totals=totals, cameras=checked)
        if fallback is not None:
            report["rolledBack"] = rolled_back
        yield np.flatnonzero(final), report


def _stencil_layers(surface, scene, cameras, groups, pitch, layers, progress):
    """Strict, additive passes. Test the current surface but keep original IDs."""
    def callback(level):
        if progress:
            return lambda stage, i, n: progress(f"layer {level} {stage}", i, n)

    ids, first = next(_evaluate(surface, scene, cameras, groups, pitch, True, False, callback(1)))
    hidden = np.zeros(len(surface.faces), bool)
    hidden[ids] = True
    summaries = [dict(layer=1, addedTriangles=len(ids), candidateTriangles=first["candidateTriangles"],
                      rawMaskedTotals=first["totals"])]
    matched = first["totals"]["afterMatched"]
    for level in range(2, layers+1):
        order = np.flatnonzero(~hidden)
        active = _Surface(surface.vertices, surface.faces[order], surface.backend)
        fallback = _Surface(surface.vertices, surface.faces[hidden], surface.backend)
        extra, audit = next(_evaluate(active, scene, cameras, groups, pitch, True, False,
                                      callback(level), fallback=fallback))
        del active, fallback
        hidden[order[extra]] = True
        totals = audit["totals"]
        if (totals["lost"] or totals["lostFromPrior"] or totals["newHoles"]
                or totals["afterMatched"] != matched + totals["gainedFromPrior"]):
            raise ValueError("Stencil selection failed the previous-layer preservation audit")
        matched = totals["afterMatched"]
        summaries.append(dict(layer=level, addedTriangles=len(extra),
                              candidateTriangles=audit["candidateTriangles"],
                              rolledBack=audit.pop("rolledBack"), totals=totals))
        if not len(extra):
            break
    # Count distinct hidden faces. A disputed face can be nominated at more
    # than one layer, so keep the separate nomination counts in the audit.
    audit.pop("candidateTriangles")
    audit.update(hiddenTriangles=int(hidden.sum()), layers=summaries, requiresStencil=True,
                 stencilLayers=len(summaries))
    return np.flatnonzero(hidden), audit


def visibility_mask(base, scene, depths, output, *, scale=1., offset=(0., 0., 0.),
                    voxel_size=None, preserve_matches=False, preserve_coverage=False,
                    compare_coverage=False, stencil_layers=1, backend="auto", progress=None):
    """Emit sorted global face IDs and a separate ray audit in a fresh directory.

    The locations in the base are scale * calibrated_point + offset. Voxel
    size and stereo camera Z are in calibrated units. The output mask applies
    to this base only, including descendants of its hidden faces.
    """
    base, scene, depths, output = map(Path, (base, scene, depths, output))
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError("Use an empty output directory")
    if compare_coverage and preserve_coverage:
        raise ValueError("Already preserving coverage")
    if type(stencil_layers) is not int or not 1 <= stencil_layers <= 8:
        raise ValueError("Expected 1 to 8 stencil layers")
    if stencil_layers > 1 and (preserve_coverage or compare_coverage):
        raise ValueError("Stencil layers require fallback, not static coverage options")
    if voxel_size is None:
        metadata = depths.parent/"fused"/"fusion.json"
        if not metadata.is_file():
            raise ValueError("Supply a voxel size or keep fused/fusion.json beside the depth directory")
        voxel_size = json.loads(metadata.read_bytes())["voxel_size"]
    if (not np.isfinite(scale) or scale <= 0 or np.shape(offset) != (3,)
            or not np.isfinite(offset).all() or not np.isfinite(voxel_size) or voxel_size <= 0):
        raise ValueError("Expected positive scale and voxel size and a finite XYZ offset")
    mesh = read_base(base)
    sha, nf = mesh.sha256, len(mesh.faces)
    vertices = (mesh.vertices-offset)/scale
    if not np.isfinite(vertices).all():
        raise ValueError("Base is outside the calibrated coordinate range")
    surface = _Surface(vertices, mesh.faces, backend)
    del mesh
    cameras, groups = _inputs(scene, depths, voxel_size)
    if stencil_layers > 1:
        preserve_matches = True
        results = [_stencil_layers(surface, scene, cameras, groups, voxel_size, stencil_layers, progress)]
    else:
        results = list(_evaluate(surface, scene, cameras, groups, voxel_size, preserve_matches,
                                 preserve_coverage, progress, compare_coverage))
    for j, (hidden, audit) in enumerate(results):
        settings = dict(scale=float(scale), offset=list(map(float, offset)), voxelSize=float(voxel_size),
                        preserveMatches=bool(preserve_matches), preserveCoverage=bool(preserve_coverage or j),
                        rules=_RULES.copy())
        if stencil_layers > 1:
            settings.update(requestedStencilLayers=stencil_layers, requiresStencil=True,
                            firstPass="MVO1 preserve-matches",
                            furtherPasses="Nearest original hit in empty pixels. Preserve prior matches.")
        _save(output/"coverage" if j else output, sha, nf, hidden, settings, audit)
    return results[0][1]


def _save(output, sha, nf, hidden, settings, audit):
    binding = dict(baseSha256=sha, baseTriangles=nf)
    mask = dict(format="MVO1", **binding, hidden=hidden.tolist())
    if audit.get("requiresStencil"):
        mask.update(format="MVO2", requiresStencil=True, stencilLayers=audit["stencilLayers"])
    raw = (json.dumps(mask, separators=(",", ":"))+"\n").encode()
    audit.update(**binding, maskSha256=hashlib.sha256(raw).hexdigest(), settings=settings)
    output.mkdir(parents=True, exist_ok=True)
    with (output/"occlusion-audit.json").open("x", encoding="utf-8") as stream:
        json.dump(audit, stream, indent=2, allow_nan=False)
    with (output/"occlusion.json").open("xb") as stream:
        stream.write(raw)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Voting and replacement rules\n"+json.dumps(_RULES, indent=2))
    parser.add_argument("base", type=Path, help="Encoded MVM1 or MVM2 base")
    parser.add_argument("scene", type=Path, help="Calibrated COLMAP scene with optional masks")
    parser.add_argument("depths", type=Path, help="Directory containing stereo depth NPZ files")
    parser.add_argument("output", type=Path, help="New or empty directory for mask and audit")
    parser.add_argument("--scale", type=float, default=1., help="Multiplier from camera units to base units")
    parser.add_argument("--offset", type=float, nargs=3, default=(0., 0., 0.),
                        help="XYZ translation in base units, applied after scaling")
    parser.add_argument("--voxel-size", type=float,
                        help="Pitch in camera units, otherwise read from ../fused/fusion.json")
    parser.add_argument("--backend", choices=("auto", "python", "numba"), default="auto")
    parser.add_argument("--preserve-matches", action="store_true",
                        help="Forbid losing any previously matched reliable stereo ray")
    parser.add_argument("--stencil-layers", type=int, default=1,
                        help="Total passes (1–8). More than one requires a stencil renderer "
                             "and always preserves matches, including earlier gains")
    coverage = parser.add_mutually_exclusive_group()
    coverage.add_argument("--preserve-coverage", action="store_true",
                          help="Forbid new holes on any masked land ray, including invalid stereo")
    coverage.add_argument("--compare-coverage", action="store_true",
                          help="Also audit and write a coverage-preserving alternative under coverage/")
    args = parser.parse_args(argv)

    def progress(stage, index, count):
        if index == 1 or index == count or index % 50 == 0:
            print(f"{stage} {index}/{count}", flush=True)

    audit = visibility_mask(**vars(args), progress=progress)
    print(json.dumps({k: v for k, v in audit.items() if k != "cameras"}, indent=2))


if __name__ == "__main__":
    main()
