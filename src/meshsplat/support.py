"""Audit a fused surface against calibrated depth maps and sparse landmarks.

Distances use the camera solution's coordinate frame. Selection changes only
the face mask. Small disconnected surfaces can survive on their own evidence.
"""
import argparse
from dataclasses import dataclass
import json
from itertools import groupby
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .colmap import read_scene
from .fusion import _load_depth


@dataclass
class Evidence:
    agreement: np.ndarray
    free_space: np.ndarray
    spread_deg: np.ndarray
    pixel_size: np.ndarray
    nearest: np.ndarray
    neighborhood: np.ndarray
    landmark_radius: float
    pitch: float
    viewpoints: int


def _radius(vertices, points, pitch, *, keep_duplicate_tracks=False):
    """Nearest and eighth-neighbor landmark distances, with a scene scale."""
    nearest = np.full(len(vertices), np.inf, np.float32)
    neighborhood = nearest.copy()
    if not len(points):
        return nearest, neighborhood, pitch
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError("Expected finite XYZ landmarks")
    if not keep_duplicate_tracks:
        points = np.unique(points, axis=0)
    tree = cKDTree(points)
    k = min(8, len(points))
    # A landmark's ordinary neighborhood excludes the landmark itself.
    # Small/sparse catalogs should never support an arbitrarily large area.
    radius = 2 * pitch
    if len(points) > k:
        spacing = tree.query(points, k=[k+1])[0][:, 0]
        radius = np.clip(np.median(spacing), radius, 12*pitch)
    for lo in range(0, len(vertices), 65536):
        block = slice(lo, lo+65536)
        distance = tree.query(vertices[block], k=[1, k])[0]
        nearest[block] = distance[:, 0]
        if k == 8:
            neighborhood[block] = distance[:, 1]
    return nearest, neighborhood, float(radius)


class _Bounds:
    """Conservative frustum culling of small vertex batches in input order."""
    size = 256

    def __init__(self, vertices):
        self.first = np.arange(0, len(vertices), self.size, dtype=np.int32)
        lo = np.minimum.reduceat(vertices, self.first, axis=0)
        hi = np.maximum.reduceat(vertices, self.first, axis=0)
        self.mid, self.span = (lo+hi)/2, (hi-lo)/2
        self.length = len(vertices)

    def batches(self, camera, far):
        u, v, z = camera.intrinsics @ camera.rotation
        planes = np.array([z, u, v, camera.width*z-u, camera.height*z-v])
        middle = (self.mid-camera.center) @ planes.T
        reach = self.span @ np.abs(planes.T)
        upper = middle + reach
        visible = (upper >= -1e-9).all(1) & (middle[:, 0]-reach[:, 0] <= far)
        starts = self.first[visible]
        offsets = np.arange(self.size, dtype=np.int32)
        for lo in range(0, len(starts), 128):
            ids = (starts[lo:lo+128, None]+offsets).ravel()
            yield ids[ids < self.length]


def _votes(vertices, bounds, frame, pitch):
    """An earlier hit can occlude a sample. Only a later hit votes against it."""
    c = frame.camera
    far = float(frame.depth.max())
    if far <= 0:
        return
    focal = np.sqrt(c.fx*c.fy)
    for ids in bounds.batches(c, max(far+2*pitch, far/.988)):
        u, v, z = c.project(vertices[ids]).T
        ok = (z > 0) & (u >= 0) & (v >= 0) & (u < c.width*z) & (v < c.height*z)
        if not ok.any():
            continue
        ids, z = ids[ok], z[ok]
        y = np.minimum((v[ok]/z).astype(np.int32), c.height-1)
        x = np.minimum((u[ok]/z).astype(np.int32), c.width-1)
        depth = frame.depth[y, x]
        tolerance = np.maximum(2*pitch, .012*z)
        delta = depth-z
        match = (depth > 0) & (np.abs(delta) <= tolerance)
        yield ids[match], z[match]/focal, ids[delta > tolerance]


def _center_key(camera, pitch):
    # Computing -R.T @ t after a pure rotation can change the last few bits.
    return tuple(np.round(camera.center/pitch, decimals=6))


def measure(vertices, maps, landmarks, *, pitch, progress=None, keep_duplicate_tracks=False,
            require_agreement=True):
    """Gather evidence from a sequence of calibrated, confidence-masked maps.

    Maps sharing an optical center must be consecutive and count once.
    At coincident viewpoints a matching depth takes precedence over a contrary
    reading. Missing depths contribute neither agreement nor free-space evidence.
    A diagnostic subset can legitimately have no matches. Surface filtering
    requires at least one agreement by default.
    """
    vertices = np.asarray(vertices, dtype=float)
    if (not np.isfinite(pitch) or pitch <= 0 or vertices.ndim != 2 or
            vertices.shape[1] != 3 or not len(vertices) or not np.isfinite(vertices).all()):
        raise ValueError("Expected finite xyz vertices and a positive voxel pitch")
    n = len(vertices)
    bounds = _Bounds(vertices)
    agreement = np.zeros(n, np.uint32)
    free = np.zeros(n, np.uint32)
    directions = np.zeros((n, 3), np.float32)
    pixel = np.full(n, np.inf, np.float32)
    state = np.zeros(n, np.uint8)
    seen = set()
    consumed = 0
    for key, group in groupby(maps, key=lambda m: _center_key(m.camera, pitch)):
        if key in seen:
            raise ValueError("Group maps by optical center before measuring")
        seen.add(key)
        state.fill(0)
        for frame in group:
            for agree, footprint, disagree in _votes(vertices, bounds, frame, pitch):
                pixel[agree] = np.minimum(pixel[agree], footprint)
                yes = agree[state[agree] != 2]
                no = disagree[state[disagree] == 0]
                free[yes[state[yes] == 1]] -= 1
                state[yes] = 2
                state[no] = 1
                agreement[yes] += 1
                free[no] += 1
                rays = frame.camera.center-vertices[yes]
                directions[yes] += rays / np.linalg.norm(rays, axis=1)[:, None]
            consumed += 1
            if progress:
                progress(consumed)
    if not seen:
        raise ValueError("No eligible calibrated depth maps")
    if require_agreement and not agreement.any():
        raise ValueError("No calibrated depth agrees with the mesh")
    spread = np.zeros(n, np.float32)
    for lo in range(0, n, 65536):
        b = slice(lo, lo+65536)
        count = agreement[b]
        cosine = np.linalg.norm(directions[b], axis=1) / np.maximum(1, count)
        spread[b] = np.where(count >= 2, np.degrees(np.arccos(cosine.clip(0, 1))), 0)
    del directions, bounds
    near, multiple, radius = _radius(vertices, landmarks, pitch,
                                     keep_duplicate_tracks=keep_duplicate_tracks)
    return Evidence(agreement, free, spread, pixel, near, multiple, radius, pitch, len(seen))


def score(evidence):
    """Identify vertices with independent stereo or landmark corroboration."""
    e = evidence
    spread = np.sin(np.radians(e.spread_deg))
    # A one-pixel disparity error should resolve depth within three voxels.
    # A narrow cluster of cameras can agree on a distant false surface.
    target = np.maximum(np.sin(np.radians(5.)), e.pixel_size/(3*e.pitch))
    stereo = ((e.agreement >= max(2, min(4, e.viewpoints))) & (spread >= target) &
              (e.free_space <= e.agreement+1))
    # A cluster of nearby landmarks relaxes the angular requirement, but a
    # single stray landmark or one rotating camera cannot seed a surface.
    landmark = ((e.neighborhood < 2.25*e.landmark_radius) &
                (e.nearest < 1.5*e.landmark_radius) & (e.agreement >= 2) &
                (e.spread_deg >= 1) & (e.free_space <= 2*e.agreement+1))
    return stereo | landmark


def _patch_support(e):
    """Allow wider depth uncertainty only with corroboration across a patch."""
    spread = np.sin(np.radians(e.spread_deg))
    return ((e.agreement >= 3) & (e.agreement >= 3*e.free_space) &
            (e.spread_deg >= 3.) & (spread >= e.pixel_size/(6*e.pitch)) &
            (e.nearest/e.landmark_radius <= 2.5) &
            (e.neighborhood/e.landmark_radius <= 5.))


def _graph(faces, count):
    edges = csr_matrix((np.ones(faces.size, bool),
                        (faces.ravel(), faces[:, [1, 2, 0]].ravel())), shape=(count, count))
    return edges.maximum(edges.T)


def _grow(graph, mask, steps, domain=None):
    """Expand only along existing mesh edges, optionally constrained by a mask."""
    for _ in range(steps):
        near = graph @ mask
        if domain is not None:
            near &= domain
        mask = mask | near
    return mask


def _validate_faces(faces, n, vertices):
    """Check undirected triples before counting faces or diffusing evidence."""
    if (not np.issubdtype(faces.dtype, np.integer) or faces.ndim != 2 or
            faces.shape[1] != 3 or not len(faces) or faces.min() < 0 or faces.max() >= n):
        raise ValueError("Invalid triangle indices")
    if vertices is not None:
        vertices = np.asarray(vertices, dtype=float)
        if vertices.shape != (n, 3) or not np.isfinite(vertices).all():
            raise ValueError("Expected one finite XYZ position per vertex")
    # One packed key per face, sorted in place. Canonicalizing the three
    # indices catches duplicates with any corner order or winding.
    keys = np.empty((len(faces), 3), np.uint32 if n <= 2**32 else np.uint64)
    for lo in range(0, len(faces), 65536):
        block = slice(lo, lo+65536)
        rows = keys[block]
        rows[:] = faces[block]
        rows.sort(axis=1)
        if (rows[:, 0] == rows[:, 1]).any() or (rows[:, 1] == rows[:, 2]).any():
            raise ValueError("Repeated vertex index in triangle")
        if vertices is not None:
            a, b, c = vertices[rows].transpose(1, 0, 2)
            if not np.cross(b-a, c-a).any(axis=1).all():
                raise ValueError("Zero-area triangle in source mesh")
    codes = keys.view(f"V{keys.strides[0]}").ravel()
    codes.sort()
    if (codes[1:] == codes[:-1]).any():
        raise ValueError("Duplicate triangle in source mesh")


def _boundary_graph(faces, keep, n):
    """Link excluded triangles by manifold edges and count shared rim edges."""
    # Signed keys avoid NumPy promoting mixed uint64/int64 sums to floats.
    remaining = faces[~keep].astype(np.int64, copy=False)
    used = np.zeros(n, bool)
    candidate = np.zeros(n, bool)
    candidate[remaining] = True

    def edges(t):
        t = t.astype(np.int64, copy=False)
        other = t[:, [1, 2, 0]]
        return (np.minimum(t, other)*n + np.maximum(t, other)).ravel()

    # Search only retained faces that could touch an excluded edge. Avoid
    # materializing all three edges of the full input mesh at once.
    keys = edges(remaining)
    order = np.argsort(keys)
    unique, start, count = np.unique(keys[order], return_index=True, return_counts=True)
    del keys
    contacts = np.zeros(len(unique), np.uint32)
    for lo in range(0, len(faces), 65536):
        block = slice(lo, lo+65536)
        t = faces[block][keep[block]]
        used[t] = True
        t = t[candidate[t].sum(axis=1) >= 2]
        if len(t):
            e = edges(t)
            idx = np.minimum(np.searchsorted(unique, e), len(unique)-1)
            np.add.at(contacts, idx[unique[idx] == e], 1)
    shared = start[(count == 1) & (contacts == 1)]
    anchors = np.bincount(order[shared]//3, minlength=len(remaining))
    paired = start[(count == 2) & (contacts == 0)]
    links = (order[paired]//3, order[paired+1]//3)
    adj = csr_matrix((np.ones(len(paired), bool), links), shape=(len(remaining),)*2)
    return remaining, adj.maximum(adj.T), anchors, used


def _recover_edges(faces, keep, evidence, min_component=64):
    """Identify corroborated extensions of an already accepted surface."""
    result = np.zeros(len(faces), bool)
    if not keep.any() or keep.all():
        return result
    e = evidence
    n = len(e.agreement)
    t, graph, anchors, used = _boundary_graph(faces, keep, n)
    groups, owner = connected_components(graph, directed=False)
    # Count unique interior samples per component. Neither boundary votes
    # nor the number of triangles sharing one vertex can inflate support.
    keys = np.unique((owner.astype(np.int64)[:, None]*n + t)[~used[t]])
    labels, indices = np.divmod(keys, n)
    agree = e.agreement.astype(np.float64, copy=False)
    free = e.free_space.astype(np.float64, copy=False)
    spread = np.sin(np.radians(e.spread_deg))
    confirmed = ((agree >= 3) & (agree >= 3*free) & (e.spread_deg >= 1.) &
                 (e.pixel_size <= e.pitch) & (spread >= e.pixel_size/(24*e.pitch)))
    conflict = (free >= 2) & (free >= agree)
    total = np.bincount(labels, minlength=groups)
    strong = np.bincount(labels[confirmed[indices]], minlength=groups)
    opposed = np.bincount(labels[conflict[indices]], minlength=groups)
    contacts = np.bincount(owner, weights=anchors, minlength=groups)
    eligible = (contacts >= 3) & (strong >= 6) & (2*strong >= total) & (10*opposed <= total)
    if not eligible.any():
        return result

    # Do not let a large well-observed region pull in a distant weak tail
    # or grow through a locally contradicted strip.
    domain = eligible[owner] & (conflict[t].sum(axis=1) < 2)
    seeds = domain & ((confirmed & ~used)[t].sum(axis=1) >= 2)
    consistent = (agree >= 2) & (free == 0) & (e.spread_deg >= .5) & (e.pixel_size <= e.pitch)
    local = domain & ((consistent & ~used)[t].sum(axis=1) >= 2)
    nearby = _grow(graph, seeds | local, 8, domain)
    # Cutting contradicted faces can disconnect an otherwise strong patch.
    # Check the remaining attachments and support again on each fragment.
    if nearby.any():
        k, tag = connected_components(graph[nearby][:, nearby], directed=False)
        contact = np.bincount(tag, weights=anchors[nearby], minlength=k)
        direct = np.bincount(tag, weights=seeds[nearby], minlength=k)
        size = np.bincount(tag, minlength=k)
        nearby[nearby] = ((contact >= 3) & (direct >= 3) & (size >= min_component))[tag]
        result[~keep] = nearby
    return result


def select(faces, evidence, *, min_component=64, smooth_steps=36, dominant=False,
           vertices=None):
    """Filter supported components. Supply positions to reject zero-area faces."""
    faces = np.asarray(faces)
    n = len(evidence.agreement)
    _validate_faces(faces, n, vertices)
    if (not isinstance(smooth_steps, int) or not 0 <= smooth_steps <= 256 or
            not isinstance(min_component, int) or min_component < 1):
        raise ValueError("Expected 0–256 diffusion steps and a positive component size")
    value = score(evidence)
    graph = _graph(faces, n)
    degree = (np.diff(graph.indptr)+1).astype(np.float32)

    def diffuse(values, steps):
        values = values.astype(np.float32)
        for _ in range(steps):
            values = (values + graph @ values) / degree
        return values

    smooth = diffuse(value, smooth_steps)
    patch = _patch_support(evidence)
    if patch.any():
        # Require 50% local support for a less precise stereo estimate.
        # Diffuse separately so scattered weak votes cannot amplify isolated
        # direct votes. Both fields use the same final threshold of 0.40.
        smooth = np.maximum(smooth, .8*diffuse(patch, smooth_steps))
        value |= patch
    core = smooth >= .40
    if np.isfinite(evidence.neighborhood).any():
        # Track-supported faces may extend beyond the last direct depth vote.
        # Limit this reconstruction so a sparse bridge cannot flood the scene.
        density = diffuse(evidence.neighborhood/evidence.landmark_radius, 5)
        core = _grow(graph, core, 24, density < 3)
        del density
    # Preserve a narrow surface margin (10 hops) and close pinholes (3 hops).
    # No edge crosses between physically near but disconnected sheets.
    ok = ~_grow(graph, ~_grow(graph, core, 13), 3)
    del graph, degree, core
    a, b, c = ok[faces].T
    keep = (a & b) | (a & c) | (b & c)
    if keep.any():
        selected = faces[keep]
        graph = _graph(selected, n)
        groups, labels = connected_components(graph, directed=False)
        owner = labels[selected[:, 0]]
        count = np.bincount(owner, minlength=groups)
        confirmed = np.bincount(labels[value], minlength=groups)
        valid = (count >= min_component) & (confirmed >= 3)
        if dominant and valid.any():
            largest = np.argmax(count*valid)
            valid[:] = False
            valid[largest] = True
        keep[keep] = valid[owner]
    return keep, value, smooth


def _maps(scene, depths, min_confidence, pitch):
    frames, points = read_scene(scene)
    cameras = {frame.name: frame for frame in frames}
    files = {}
    for path in sorted(depths.glob("*.npz")):
        with np.load(path, allow_pickle=False) as item:
            name = str(item["name"].item())
        if name not in cameras or name in files:
            raise ValueError(f"Unknown or duplicate depth map: {name}")
        files[name] = path
    summary = depths / "depths.json"
    if summary.is_file():
        data = json.loads(summary.read_text(encoding="utf-8"))
        if set(files) != {row["name"] for row in data["frames"]}:
            raise ValueError("Incomplete depth map directory")
    if len(files) < 2:
        raise ValueError("At least two depth maps are required")
    order = sorted(files, key=lambda name: _center_key(cameras[name].camera, pitch))
    maps = (_load_depth(files[name], cameras, min_confidence) for name in order)
    return maps, np.asarray(list(points.values()), dtype=float), len(order)


def filter_mesh(scene, source, depths, output, *, pitch=None, min_confidence=.1,
                min_component=64, smooth_steps=36, dominant=False, mask_only=False,
                keep_duplicate_tracks=False, recover_edges=False, progress=None):
    """Save the aligned keep mask, evidence and optionally a compact surface."""
    scene, source, depths, output = map(Path, (scene, source, depths, output))
    if not 0 <= min_confidence <= 1:
        raise ValueError("Expected confidence in [0,1]")
    if output.exists() and any(output.iterdir()):
        raise ValueError("Use an empty output directory")
    if pitch is None:
        metadata = source.with_name("fusion.json")
        pitch = json.loads(metadata.read_text(encoding="utf-8"))["voxel_size"]
    if not np.isfinite(pitch) or pitch <= 0:
        raise ValueError("Expected a positive voxel pitch")
    maps, points, count = _maps(scene, depths, min_confidence, pitch)
    with np.load(source, allow_pickle=False) as mesh:
        vertices = mesh["vertices"]
        evidence = measure(vertices, maps, points, pitch=pitch, progress=progress,
                           keep_duplicate_tracks=keep_duplicate_tracks)
        faces = mesh["faces"]
        keep, raw, smooth = select(faces, evidence, min_component=min_component,
                                   smooth_steps=smooth_steps, dominant=dominant, vertices=vertices)
        if not keep.any():
            raise ValueError("No independently supported surface. Check calibration, scale and map overlap")
        if recover_edges:
            extensions = _recover_edges(faces, keep, evidence, min_component)
            keep |= extensions
        used = np.zeros(len(vertices), bool)
        for start in range(0, len(faces), 65536):
            block = slice(start, start+65536)
            used[faces[block][keep[block]]] = True
        unique = len(np.unique(points, axis=0))
        summary = dict(cameras=count, landmarks=len(points) if keep_duplicate_tracks else unique,
                       input_landmarks=len(points), unique_landmarks=unique,
                       keep_duplicate_tracks=keep_duplicate_tracks, voxel_size=pitch,
                       min_confidence=min_confidence, min_component=min_component,
                       smooth_steps=smooth_steps, dominant=dominant,
                       recover_edges=recover_edges,
                       recovered_faces=int(extensions.sum()) if recover_edges else 0,
                       landmark_radius=evidence.landmark_radius,
                       input_vertices=len(vertices), input_faces=len(faces),
                       retained_vertices=int(used.sum()), retained_faces=int(keep.sum()))
        output.mkdir(parents=True, exist_ok=True)
        np.save(output/"keep.npy", keep, allow_pickle=False)
        if recover_edges:
            np.save(output/"edge_faces.npy", extensions, allow_pickle=False)
        np.savez(output/"support.npz", **vars(evidence), score=raw, smoothed=smooth)
        if not mask_only:
            remap = np.cumsum(used, dtype=np.int32)-1
            compact = dict(vertices=vertices[used], faces=remap[faces[keep]])
            for name in ("colors", "normals"):
                if name in mesh:
                    compact[name] = mesh[name][used]
            np.savez(output/"mesh.npz", **compact)
        (output/"support.json").write_text(json.dumps(summary, indent=2)+"\n", encoding="utf-8")
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=Path)
    parser.add_argument("source", type=Path, help="Fused surface NPZ in calibration units")
    parser.add_argument("depths", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--voxel-size", type=float, help="Defaults to voxel_size from fusion.json")
    parser.add_argument("--min-confidence", type=float, default=.1)
    parser.add_argument("--min-component", type=int, default=64)
    parser.add_argument("--smooth-steps", type=int, default=36)
    parser.add_argument("--dominant", action="store_true", help="Keep only the largest supported island")
    parser.add_argument("--recover-edges", action="store_true",
                        help="Retain corroborated surface extensions attached along several mesh edges")
    parser.add_argument("--keep-duplicate-tracks", action="store_true",
                        help="Count coincident landmark coordinates separately when computing density")
    parser.add_argument("--mask-only", action="store_true")

    def progress(i):
        if i == 1 or i % 50 == 0:
            print(f"Checked {i} depth maps", flush=True)

    args = parser.parse_args(argv)
    try:
        result = filter_mesh(args.scene, args.source, args.depths, args.out, pitch=args.voxel_size,
                             min_confidence=args.min_confidence, min_component=args.min_component,
                             smooth_steps=args.smooth_steps, dominant=args.dominant,
                             recover_edges=args.recover_edges,
                             mask_only=args.mask_only, progress=progress,
                             keep_duplicate_tracks=args.keep_duplicate_tracks)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
    print(json.dumps(result))


if __name__ == "__main__":
    main()
