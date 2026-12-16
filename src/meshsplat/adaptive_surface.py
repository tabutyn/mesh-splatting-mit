"""CPU, tile-local stereo proposals for independent surfaces and open space.

The caller owns the parent mesh. No result here changes it, interprets scene
classes, or assumes that world Y (or any other axis) points up.
"""

from dataclasses import dataclass
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import minimum_filter
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import breadth_first_order, connected_components, maximum_flow
from scipy.spatial import Delaunay, QhullError

from .colmap import read_scene
from .core import Camera, Mesh
from .detail import _raster_paths, _sample_image
from .fusion import _load_depth
from .stereo import _transform


@dataclass(frozen=True)
class SurfaceProposal:
    vertices: np.ndarray        # V x 3 in the supplied mesh's coordinates
    faces: np.ndarray           # T x 3 indices into vertices, no parent indices
    parents: np.ndarray         # T local input face ordinals
    gaps: np.ndarray            # F positive free-space decisions
    gap_support: np.ndarray     # F independent views seeing beyond the face
    gap_veto: np.ndarray        # F views measuring the face
    vertex_parents: np.ndarray  # V local input face ordinals
    anchors: np.ndarray         # V x 3 points on vertex_parents, before stereo
    displacement: np.ndarray    # V distance from anchor
    foreground: np.ndarray      # V measured point nearer than anchor
    colors: np.ndarray          # V x 3 reference photo sRGB bytes
    support: np.ndarray         # V independent views, including reference
    reference: np.ndarray       # V image names
    confidence: np.ndarray      # V weakest required normalized correlation
    primary_consistent: np.ndarray  # V depth prior materially prefers the proposal
    photo_gain: np.ndarray      # V independently supported ZNCC gain vs anchor
    stats: dict


@dataclass(frozen=True)
class _Photo:
    name: str
    camera: Camera
    image: Path | None
    gray: np.ndarray
    depth: np.ndarray | None
    minimum: np.ndarray | None
    confidence: np.ndarray | None = None

    def project(self, points):
        h = self.camera.project(points)
        return h[..., :2] / np.maximum(h[..., 2:], 1e-9), h[..., 2]

    def sample(self, uv, *, conservative=False):
        """Masked nearest coarse depth, never interpolated across a silhouette."""
        if conservative and self.minimum is None:
            raise ValueError("Conservative sampling needs a depth neighborhood")
        x, y = uv[..., 0], uv[..., 1]
        h, w = self.gray.shape
        ix = np.clip(x, 0, w-1).astype(np.intp)
        iy = np.clip(y, 0, h-1).astype(np.intp)
        good = (x >= 0) & (x < w) & (y >= 0) & (y < h) & (self.gray[iy, ix] != 0)
        depth = self.minimum if conservative else self.depth
        dx = np.minimum((np.clip(x, 0, w)*depth.shape[1]/w).astype(np.intp), depth.shape[1]-1)
        dy = np.minimum((np.clip(y, 0, h)*depth.shape[0]/h).astype(np.intp), depth.shape[0]-1)
        return np.where(good, depth[dy, dx], 0)

    def footprint(self, z):
        return z * max(self.camera.width / (self.depth.shape[1]*self.camera.fx),
                       self.camera.height / (self.depth.shape[0]*self.camera.fy))


def _unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-15)


def _independent(views, points, available, *, first=None):
    """Greedy angular separation per point. Pure rotation cannot add a vote."""
    rays = [_unit(view.camera.center - points) for view in views]
    kept = np.zeros_like(available, dtype=bool)
    order = list(range(len(views)))
    if first is not None:
        order.remove(first)
        order.insert(0, first)
    for k, i in enumerate(order):
        good = available[i].copy()
        for j in order[:k]:
            # Reject nearly collinear baselines (including opposite rays).
            cos = np.einsum("ij,ij->i", rays[i], rays[j])
            good &= ~kept[j] | (np.abs(cos) < np.cos(np.deg2rad(2.)))
        kept[i] = good
    return kept


def _gaps(views, triangles, pitch, min_views):
    """Opening a parent needs evidence across its interior, with no veto."""
    centers = triangles.mean(axis=1)
    probes = np.concatenate((centers[:, None], .7*triangles + .3*centers[:, None]), axis=1)
    clear = np.zeros((len(views), len(triangles)), bool)
    veto = np.zeros(len(triangles), np.int32)
    for i, v in enumerate(views):
        if v.depth is None:
            continue
        uv, z = v.project(probes)
        band = np.maximum.reduce((np.full_like(z, 1.5*pitch), .012*z, 2.5*v.footprint(z)))
        measured = v.sample(uv)
        veto += ((z > 0) & (measured > 0) & (np.abs(measured-z) <= band)).any(axis=1)
        lower = v.sample(uv, conservative=True)
        clear[i] = ((z > 0) & (lower > z + band)).all(axis=1)
    # A collection of unrelated far depths (sky, bad stereo or background
    # bleed) is insufficient. Reproject the measured point behind each opening
    # and require it to agree with independent cameras' own depth estimates.
    candidates = clear.sum(axis=0) >= min_views
    for i, v in enumerate(views):
        ids = np.flatnonzero(clear[i] & candidates)
        if not len(ids):
            continue
        uv, z = v.project(centers[ids])
        ray = centers[ids] - v.camera.center
        behind = v.camera.center + ray*(v.sample(uv)/z)[:, None]
        agree = np.zeros((len(views), len(ids)), bool)
        for j, other in enumerate(views):
            if other.depth is None:
                continue
            xy, depth = other.project(behind)
            actual = other.sample(xy)
            tolerance = np.maximum(.009*depth, 2.*other.footprint(depth))
            agree[j] = (depth > 0) & (actual > 0) & (np.abs(depth-actual) <= tolerance)
        clear[i, ids] &= _independent(views, behind, agree, first=i).sum(axis=0) >= min_views
    count = _independent(views, centers, clear).sum(axis=0, dtype=np.int32)
    return (count >= min_views) & (veto == 0), count, veto


def _regularize(faces, triangles, count, eligible, min_views):
    """Minimum s-t cut of the *eligible* face dual; everything else is fixed.

    The source side chooses open space. Each cut edge pays for an exposed
    perimeter, so a lone empty ray is more expensive than retaining the face.
    No graph smoothness term can convert unobserved faces into holes.
    """
    ids = np.flatnonzero(eligible)
    if not len(ids):
        return eligible.copy()
    n = len(ids)
    a = faces.ravel()
    b = faces[:, [1, 2, 0]].ravel()
    key = np.minimum(a, b) * np.int64(faces.max()+1) + np.maximum(a, b)
    _, index, inv, multiplicity = np.unique(
        key, return_index=True, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    interior = multiplicity == 2
    left = index[interior]
    right = np.bincount(inv, weights=np.arange(len(inv)))[interior].astype(np.int64) - left
    # Missing neighbors (including patch boundaries and non-manifold edges)
    # are fixed on the retained side and carry the same perimeter penalty.
    neighbor = np.full(len(a), n+1, np.int64)
    node = np.full(len(faces), n+1, np.int64)
    node[ids] = np.arange(n)
    neighbor[left] = node[right//3]
    neighbor[right] = node[left//3]
    edge = np.linalg.norm(triangles[ids] - triangles[ids][:, [1, 2, 0]], axis=2).ravel()
    perimeter = np.clip(edge/max(float(np.median(edge)), 1e-15), .6, 1.7)
    # Units are integers because scipy's flow solver uses integral capacity.
    benefit = 35 + 15*np.minimum(count[ids]-min_views, 5)
    costs = np.concatenate((benefit, np.rint(100*perimeter))).astype(np.int32)
    u = np.concatenate((np.full(n, n), np.repeat(np.arange(n), 3)))
    v = np.concatenate((np.arange(n), neighbor.reshape(-1, 3)[ids].ravel()))
    graph = csr_matrix((costs, (u, v)), shape=(n+2, n+2), dtype=np.int32)
    residual = graph - maximum_flow(graph, n, n+1).flow
    residual.eliminate_zeros()
    reach = breadth_first_order(residual, n, directed=True, return_predecessors=False)
    opened = np.zeros(len(faces), bool)
    opened[ids[reach[reach < n]]] = True
    return opened


def _bilinear(image, xy):
    """Sample a sparse set of high-resolution patches, masking all four taps."""
    h, w = image.shape[:2]
    x, y = xy[..., 0] - .5, xy[..., 1] - .5
    i = np.clip(x, 0, w-2).astype(np.intp)
    j = np.clip(y, 0, h-2).astype(np.intp)
    dx, dy = x-i, y-j
    valid = (x >= 0) & (x < w-1) & (y >= 0) & (y < h-1)
    a, b, c, d = image[j, i], image[j, i+1], image[j+1, i], image[j+1, i+1]
    if image.ndim == 2:
        valid &= (a != 0) & (b != 0) & (c != 0) & (d != 0)
    else:
        dx, dy = dx[..., None], dy[..., None]
    return (1-dy)*((1-dx)*a + dx*b) + dy*((1-dx)*c + dx*d), valid


# A compact 5x5 diamond. Warping its individual rays accounts for changes
# in intrinsics and rotation even when the supporting view is oblique.
_PATCH = np.array([(x, y) for y in range(-2, 3) for x in range(-2, 3)
                   if abs(x) + abs(y) <= 2], dtype=np.float32)
_STEPS = np.linspace(-1., 1., 17, dtype=np.float32)


def _normalized(image, uv):
    values, valid = _bilinear(image, uv)
    values -= values.mean(axis=-1, keepdims=True)
    norm = np.linalg.norm(values, axis=-1)
    valid = valid.all(axis=-1) & (norm >= 2*np.sqrt(len(_PATCH)))
    return values / np.maximum(norm[..., None], 1e-8), valid


def _match(views, ref, uv, z0, parent_z, pitch, min_views):
    """Per-ray depth windows, multiview ZNCC and sub-plane peak refinement."""
    source = views[ref]
    # Bound the search independently for every pixel using camera-Z priors.
    radius = np.maximum(.014*z0, 2.5*source.footprint(z0))
    radius = np.minimum(radius, .15*z0)
    step = radius / (_STEPS.size//2)
    z = z0[:, None] + radius[:, None]*_STEPS
    # Evaluate the actual old surface under the identical photometric model.
    # Its score is for auditing only; it cannot win the stereo search.
    hypotheses = np.column_stack((z, parent_z))
    pixels = uv[:, None] + _PATCH
    a, textured = _normalized(source.gray, pixels)
    scores = np.full((len(views), len(uv), len(_STEPS)), -2., np.float32)
    parent = np.full((len(views), len(uv)), np.inf, np.float32)
    for i, v in enumerate(views):
        if i == ref:
            continue
        m = _transform(source.camera, v.camera)
        q = pixels @ m[:, :2].T + m[:, 2]
        p = q[:, None] + m[:, 3] / hypotheses[:, :, None, None]
        other = p[..., :2] / np.maximum(p[..., 2:], 1e-8)
        b, good = _normalized(v.gray, other)
        rho = np.einsum("np,nsp->ns", a, b)
        center = len(_PATCH)//2
        valid_parent = good[:, -1] & (p[:, -1, center, 2] > 0)
        parent[i, valid_parent] = rho[valid_parent, -1]
        target_z = p[:, :-1, center, 2] * z
        visible = target_z > 0
        if v.depth is not None:
            measured = v.sample(other[:, :-1, center])
            tolerance = np.maximum(.014*target_z, 2.5*v.footprint(target_z))
            visible &= (measured > 0) & (np.abs(target_z-measured) <= tolerance)
        scores[i] = np.where(good[:, :-1] & visible, rho[:, :-1], -2)
    # The weakest required source must support the same mode as the others.
    needed = min_views-1
    top = np.partition(scores, len(views)-needed, axis=0)[-needed:]
    mean = top.mean(axis=0)
    rows = np.arange(len(uv))
    peak = mean.argmax(axis=1)
    best = mean[rows, peak]
    alternate = np.where(np.abs(np.arange(len(_STEPS))-peak[:, None]) > 3,
                         mean, -2.).max(axis=1)
    left = mean[rows, np.maximum(0, peak-1)]
    right = mean[rows, np.minimum(len(_STEPS)-1, peak+1)]
    curvature = 2*best - left - right
    sub = np.clip(.5*(right-left)/np.maximum(curvature, 1e-6), -.5, .5)
    depth = z[rows, peak] + step*np.where((left > -1) & (right > -1), sub, 0)
    c = source.camera
    rays = np.column_stack(((uv[:, 0]-c.cx)/c.fx, (uv[:, 1]-c.cy)/c.fy, np.ones(len(uv))))
    points = c.center + (rays * depth[:, None]) @ c.rotation
    winner = scores[:, rows, peak]
    # Agreement with both the joint peak and each camera's own best match.
    votes = (winner >= .68) & (winner >= scores.max(axis=2)-.09)
    for i, view in enumerate(views):
        if view.depth is None:
            # No independent low-resolution prior. Demand a strong isolated
            # photometric peak in this camera itself, not just in the mean.
            away = np.abs(np.arange(len(_STEPS))-peak[:, None]) > 3
            second = np.where(away, scores[i], -2.).max(axis=1)
            votes[i] &= ((winner[i] >= .84) & (winner[i]-second >= .025)
                         & (second > -1) & (np.abs(scores[i].argmax(axis=1)-peak) <= 2))
    votes[ref] = textured
    votes = _independent(views, points, votes, first=ref)
    valid = (textured & (peak > 0) & (peak < len(_STEPS)-1)
             & (best >= .75) & (best-alternate >= .025) & (alternate > -1)
             & (votes.sum(axis=0) >= min_views))
    # Any contradictory clear line of sight is a veto, unlike a nearer occluder.
    for v in views:
        if v.depth is None:
            continue
        xy, q = v.project(points)
        lower = v.sample(xy, conservative=True)
        valid &= (q <= 0) | (lower <= q + np.maximum(2*pitch, .018*q))
    confidence = np.partition(np.where(votes, winner, -2.), -needed, axis=0)[-needed]
    gain = np.partition(np.where(votes, winner-parent, -np.inf), -needed, axis=0)[-needed]
    gain = np.where(np.isfinite(gain), gain, 0.)
    margin = np.maximum(.3*pitch, .5*source.footprint(z0))
    consistent = np.abs(z0-parent_z) - np.abs(z0-depth) >= margin
    return points, votes, valid, np.clip(confidence, 0, 1), consistent, gain


def _draw(triangles, area, density, count):
    """Deterministic area-stratified samples with denser coverage at depth breaks."""
    cumulative = np.cumsum(area*density)
    if not len(cumulative) or cumulative[-1] == 0 or count == 0:
        return np.empty(0, np.int32), np.empty((0, 3))
    seq = np.arange(count) + .5
    ids = np.searchsorted(cumulative, seq*(cumulative[-1]/count), side="right")
    u = np.sqrt((seq*.7548776662466927) % 1.)
    v = (seq*.5698402909980532) % 1.
    weights = np.column_stack((1-u, u*(1-v), u*v))
    return ids, np.einsum("ni,nij->nj", weights, triangles[ids])


def _flip_edges(points, uv, z, faces, votes, pitch, min_views):
    """Shorten diagonals on measured sheets when perspective distorts a 2D triangulation."""
    if len(faces) < 2:
        return faces
    from .retopology import _adjacency

    adjacent = _adjacency(faces).ravel()
    left = np.flatnonzero(adjacent > np.arange(len(adjacent)))
    right = adjacent[left]
    i, j = left//3, right//3
    a, b, c = (faces[i, (left+k) % 3] for k in range(3))
    d = faces[j, (right+2) % 3]
    quad = np.column_stack((a, b, c, d))
    # Require a convex projected quad, a common set of observations, and a
    # shorter, well-conditioned 3D diagonal. No boundary is moved.
    def score(x, y, w):
        e, f = points[y]-points[x], points[w]-points[x]
        cross = np.cross(e, f)
        length = np.linalg.norm(cross, axis=1)
        uv1, uv2 = uv[y]-uv[x], uv[w]-uv[x]
        orient = uv1[:, 0]*uv2[:, 1]-uv1[:, 1]*uv2[:, 0]
        denom = np.maximum.reduce([np.sum(q*q, axis=1) for q in (e, f, e-f)])
        return length/np.maximum(denom, 1e-20), _unit(cross), orient

    q1, n1, s1 = score(a, b, c)
    q2, n2, s2 = score(b, a, d)
    q3, n3, s3 = score(c, d, b)
    q4, n4, s4 = score(d, c, a)
    good = ((s1*s3 > 0) & (s2*s4 > 0)
            & (np.minimum(q3, q4) > 1.05*np.minimum(q1, q2))
            & (np.sum(n1*n2, axis=1) > .94) & (np.sum(n3*n4, axis=1) > .94)
            & (np.sum((points[c]-points[d])**2, axis=1) < np.sum((points[a]-points[b])**2, axis=1))
            & (np.ptp(z[quad], axis=1) < 2*pitch) & (votes[:, quad].all(axis=2).sum(axis=0) >= min_views))
    out = faces.copy()
    touched = np.zeros(len(faces), bool)
    for k in np.flatnonzero(good):
        if not touched[i[k]] and not touched[j[k]]:
            out[i[k]] = [c[k], d[k], b[k]]
            out[j[k]] = [d[k], c[k], a[k]]
            touched[i[k]] = touched[j[k]] = True
    return out


def _triangulate(photo, points, anchors, votes, pitch, spacing, min_views):
    """One visible sheet per reference ray. Missing support stays open."""
    if len(points) < 3:
        return np.empty((0, 3), np.int32)
    uv, z = photo.project(points)
    try:
        faces = Delaunay(uv).simplices[:, [0, 2, 1]]
    except QhullError:
        return np.empty((0, 3), np.int32)
    # Never join foreground to background, or bridge a long unsampled span.
    front = z < photo.project(anchors)[1]
    xyz = points[faces]
    lengths = np.linalg.norm(xyz - np.roll(xyz, 1, axis=1), axis=2)
    depth = z[faces]
    area = np.linalg.norm(np.cross(xyz[:, 1]-xyz[:, 0], xyz[:, 2]-xyz[:, 0]), axis=1)
    longest = lengths.max(axis=1)
    common = votes[:, faces].all(axis=2).sum(axis=0)
    same_side = (front[faces] == front[faces[:, :1]]).all(axis=1)
    visible = ((common >= min_views) & same_side & (longest < 3.25*spacing)
               & (np.ptp(depth, axis=1) < 2.*pitch)
               & (area > .09*longest**2))
    faces = _flip_edges(points, uv, z, faces[visible], votes, pitch, min_views)
    # An apparent short edge can still cross an intervening silhouette or mask.
    tri = points[faces]
    probes = np.concatenate((tri.mean(axis=1, keepdims=True),
                             .5*(tri + np.roll(tri, 1, axis=1))), axis=1)
    xy, z = photo.project(probes)
    prior = photo.sample(xy)
    tolerance = np.maximum(.014*z, 2.5*photo.footprint(z))
    faces = faces[((prior > 0) & (np.abs(z-prior) <= tolerance)).all(axis=1)]
    if not len(faces):
        return faces
    # Suppress isolated stereo speckles without merging disconnected islands.
    i, j = faces.ravel(), faces[:, [1, 2, 0]].ravel()
    graph = csr_matrix((np.ones(len(i)), (i, j)), shape=(len(points), len(points)))
    _, labels = connected_components(graph, directed=False)
    group = labels[faces[:, 0]]
    return faces[np.bincount(group)[group] >= 3]


def _scaled(camera, size, scale, offset):
    w, h = size
    sx, sy = w/camera.width, h/camera.height
    if min(size) < 2 or abs(sx-sy)*min(camera.width, camera.height) > 1:
        raise ValueError("Incompatible camera and image aspect ratios")
    return Camera(w, h, sx*camera.fx, sy*camera.fy, sx*camera.cx, sy*camera.cy,
                  camera.rotation, scale*camera.translation - camera.rotation @ offset)


class AdaptiveSurface:
    """Bounded camera cache and local multiview proposal builder."""

    def __init__(self, cameras, load, *, depth_only=False):
        self.cameras = cameras
        self._load = lru_cache(maxsize=16)(load)
        self._depth_only = depth_only

    @classmethod
    def from_scene(cls, scene, depths, *, scale=1., offset=(0., 0., 0.), photo_root=None,
                   exclude=(), min_confidence=.08, strict_exclude=True, depth_only=False):
        """Load pixels lazily. Depth-only fitting uses the stereo validity mask."""
        offset = np.asarray(offset, float)
        if (offset.shape != (3,) or not np.isfinite(offset).all()
                or not np.isfinite(scale) or scale <= 0 or not 0 <= min_confidence <= 1):
            raise ValueError("Invalid scene transform or confidence")
        scene, depths = Path(scene), Path(depths)
        root = Path(photo_root) if photo_root is not None else scene
        frames, _ = read_scene(scene, with_points=False)
        lookup = {f.name: f for f in frames}
        info = depths / "depths.json"
        manifest = json.loads(info.read_text(encoding="utf-8")) if info.is_file() else {}
        rows = manifest.get("frames", [])
        listed = {r["file"]: r["name"] for r in rows}
        masks = manifest.get("use_masks", True)
        if not depth_only and masks and (scene / "masks").is_dir() and not (root / "masks").is_dir():
            raise ValueError("Alternate photos need their matching masks")
        excluded = {exclude} if isinstance(exclude, str) else set(exclude)
        files = {}
        for path in sorted(depths.glob("*.npz")):
            name = listed.get(path.name)
            if name is None:
                with np.load(path, allow_pickle=False) as data:
                    name = str(data["name"].item())
            if name not in lookup or name in files:
                raise ValueError(f"Unknown or duplicated depth camera: {name}")
            files[name] = path
        if not files:
            raise ValueError("No depth maps found")

        def load(name, photo_only=False):
            if not photo_only:
                if strict_exclude and excluded:
                    with np.load(files[name], allow_pickle=False) as data:
                        neighbors = data["neighbors"].tolist() if "neighbors" in data else []
                        if not neighbors or excluded.intersection(neighbors):
                            return None
                depth = _load_depth(files[name], lookup, min_confidence)
                if depth.name != name:
                    raise ValueError(f"Incorrect depth camera for {files[name].name}")
                if depth_only:
                    size = depth.camera.width, depth.camera.height
                    camera = _scaled(lookup[name].camera, size, scale, offset)
                    z = depth.depth * scale
                    # The stereo sweep has already removed invalid pixels.
                    # No grayscale or RGB decode is required for a geometric vote.
                    return _Photo(name, camera, None, z > 0, z, None, depth.confidence)
            image, mask = _raster_paths(root, name, masks)
            original = lookup[name].camera
            with Image.open(image) as source:
                size = source.size
            if root == scene and size != (original.width, original.height):
                raise ValueError(f"Photo size differs from calibration: {name}")
            camera = _scaled(original, size, scale, offset)
            gray = _sample_image(image, mask, size, size)
            if photo_only:
                return _Photo(name, camera, image, gray, None, None)
            _scaled(original, (depth.camera.width, depth.camera.height), scale, offset)
            z = depth.depth * scale
            return _Photo(name, camera, image, gray, z, minimum_filter(z, 3, mode="constant"),
                          depth.confidence)

        cameras = {n: _scaled(lookup[n].camera, (lookup[n].camera.width, lookup[n].camera.height),
                              scale, offset) for n in sorted(files) if n not in excluded}
        return cls(cameras, load, depth_only=depth_only)

    def _select(self, centers, normals, count, min_views, max_background, *, depth_only=False):
        idx = np.linspace(0, len(centers)-1, min(192, len(centers)), dtype=int)
        probes = centers[idx]
        ranked = []
        for name, camera in self.cameras.items():
            x, y, z = camera.project(probes).T
            inside = ((z > 0) & (x >= 3*z) & (x < (camera.width-3)*z)
                      & (y >= 3*z) & (y < (camera.height-3)*z))
            if not inside.any():
                continue
            facing = np.einsum("ij,ij->i", _unit(camera.center-probes), normals[idx])
            # Rank by overlap, resolution and incidence. Flipped patches can
            # still be reconstructed using image-defined winding.
            merit = (.2 + .8*np.abs(facing[inside])) * np.sqrt(camera.fx/z[inside])
            ranked.append((-merit.sum(), name))
        views, candidates, distant = [], [], []
        center = np.median(probes, axis=0)
        for _, name in sorted(ranked):
            direction = _unit(self.cameras[name].center-center)
            if any(abs(direction @ _unit(v.camera.center-center)) >= np.cos(np.deg2rad(2.))
                   for v in views):
                continue
            photo = self._load(name)
            if photo is None:
                candidates.append(name)
                continue
            uv, z = photo.project(probes)
            prior = photo.sample(uv)
            if not ((prior > 0) & (z > 0) & (np.abs(prior-z) < .10*z)).any():
                # A patch can be entirely in front of a measured background.
                # Keep a fallback when the caller explicitly extended its range.
                if (max_background is not None and len(distant) < count
                        and ((z > 0) & (prior > z) & (prior-z <= max_background)).any()):
                    distant.append(photo)
                continue
            views.append(photo)
            if len(views) == count:
                break
        if len(views) < min_views:
            views.extend(distant[:count-len(views)])
        if not views:
            return []
        # A high-resolution view with no stereo partner is a poor reference.
        # Rank by joint coverage and usable parallax, then fill the remaining
        # slots with independent neighbors. A discarded map does not disqualify
        # its *own* photograph when that photograph is not held out.
        pool = {v.name: v for v in views}
        names = list(pool) + ([] if depth_only or self._depth_only else candidates[:4*count])
        rays = _unit(np.array([self.cameras[n].center-center for n in names]))
        degrees = np.rad2deg(np.arccos(np.clip(rays @ rays.T, -1, 1)))
        affinity = np.exp(-((degrees-10.)/14.)**2)
        affinity[degrees < 2.] = 0
        merit = {n: -s for s, n in ranked}
        strength = np.array([merit[n] * (1. if n in pool else .8) for n in names])
        covisible = affinity * strength
        primary = np.argsort(covisible[:len(views)], axis=1)[:, -min(4, count):]
        value = np.take_along_axis(covisible[:len(views)], primary, axis=1).sum(axis=1)
        best = np.argmax(value * strength[:len(views)])
        order = np.argsort(-(covisible[best]+.1*strength), kind="stable")
        selected = [best]
        for i in order:
            if len(selected) == count:
                break
            if ((degrees[i, selected] >= 2.) & (degrees[i, selected] <= 178.)).all():
                selected.append(i)
        return [pool[names[i]] if names[i] in pool else self._load(names[i], True)
                for i in selected]

    def propose(self, vertices, faces, *, pitch=None, max_views=8, max_samples=12000,
                min_views=3, max_background=None):
        """Return measured sheets and conservative per-input-face deletion evidence."""
        if self._depth_only:
            raise ValueError("Photometric proposals require image pixels")
        if not all(type(n) is int for n in (max_views, max_samples, min_views)) or not (
                3 <= min_views <= max_views and max_samples > 0):
            raise ValueError("Need at least three views and a positive sample budget")
        if pitch is not None and (not np.isfinite(pitch) or pitch <= 0):
            raise ValueError("Expected a positive finite pitch")
        if max_background is not None and (not np.isfinite(max_background) or max_background <= 0):
            raise ValueError("Expected a positive finite background distance")
        mesh = Mesh(vertices, faces)
        triangles = mesh.vertices[mesh.faces]
        centers = triangles.mean(axis=1)
        normals = np.cross(triangles[:, 1]-triangles[:, 0], triangles[:, 2]-triangles[:, 0])
        area = .5*np.linalg.norm(normals, axis=1)
        if not (area > 0).any():
            raise ValueError("Expected at least one nondegenerate parent face")
        normals = _unit(normals)
        views = self._select(centers, normals, max_views, min_views, max_background)
        if pitch is None:
            edges = np.linalg.norm(triangles - np.roll(triangles, 1, axis=1), axis=2)
            footprint = [np.median(v.project(centers)[1])/min(v.camera.fx, v.camera.fy)
                         for v in views]
            pitch = max(.55*np.median(edges[area > 0]), 2.*min(footprint, default=0.))
        if max_background is None:
            max_background = 10*pitch
        gaps, support, veto = _gaps(views, triangles, pitch, min_views)
        gaps &= area > 0
        raw = int(gaps.sum())
        gaps = _regularize(mesh.faces, triangles, support, gaps, min_views)
        stats = dict(pitch=float(pitch), cameras=[v.name for v in views],
                     photo_only=[v.name for v in views if v.depth is None],
                     gaps=int(gaps.sum()), gap_candidates=raw, samples=0, missing_depth=0,
                     stereo_rejected=0,
                     displacement_rejected=0, measured=0, disconnected_rejected=0)
        pieces = []
        if len(views) >= min_views:
            pieces = _build(views, triangles, area, normals, gaps, pitch, max_samples,
                            min_views, max_background, stats)
        return _assemble(pieces, gaps, support, veto, stats)


def _build(views, triangles, area, normals, gaps, pitch, max_samples, min_views,
           max_background, stats):
    """Assign each parent once, then remesh within its best reference chart."""
    centers = triangles.mean(axis=1)
    assigned = np.zeros(len(centers), bool)
    charts = []
    for i, photo in enumerate(views):
        if photo.depth is None:
            continue
        uv, z = photo.project(centers)
        measured = photo.sample(uv)
        delta = np.abs(measured-z)
        # Favor changed depths, also retaining some samples at a thin feature
        # that is smaller than the depth-map pixels.
        extent = np.where(gaps & (measured > z), max_background, 10*pitch)
        available = ((z > 0) & (measured > 0) & ~assigned & (area > 0)
                     & (delta < np.maximum(extent, .03*z)))
        if not available.any():
            continue
        assigned |= available
        density = np.where(available, .25 + .75*np.minimum(1., delta/(2*pitch)), 0.)
        charts.append((i, density, float(area @ density)))
    total = sum(weight for _, _, weight in charts)
    if not total:
        return []
    pieces, used = [], 0
    allocated = 0.
    for ref, density, weight in charts:
        allocated += weight * min(max_samples/total, 2./pitch**2)
        count = min(max_samples, round(allocated)) - used
        used += count
        if count < 3:
            continue
        parents, anchors = _draw(triangles, area, density, count)
        stats["samples"] += count
        photo = views[ref]
        xy, zp = photo.project(anchors)
        z = photo.sample(xy)
        extent = np.where(gaps[parents] & (z > zp), max_background, 10*pitch)
        inside = (z > 0) & (zp > 0) & (np.abs(z-zp) <= np.maximum(extent, .03*zp))
        stats["missing_depth"] += int((~inside).sum())
        records = []
        ids = np.flatnonzero(inside)
        for start in range(0, len(ids), 512):
            j = ids[start:start+512]
            points, votes, valid, score, consistent, gain = _match(
                views, ref, xy[j], z[j], zp[j], pitch, min_views)
            stats["stereo_rejected"] += int((~valid).sum())
            offset = points-anchors[j]
            dist = np.linalg.norm(offset, axis=1)
            relief = np.abs(np.einsum("ij,ij->i", offset, normals[parents[j]]))
            # Background evidence only has utility where open space has
            # independently been proven. No duplicate coplanar overlays.
            foreground = photo.project(points)[1] < zp[j]
            keep = ((relief > .45*pitch) & (dist < np.where(foreground, 10*pitch, max_background))
                    & ((dist < 5*pitch) | (score > .82))
                    & (foreground | gaps[parents[j]]))
            stats["displacement_rejected"] += int((valid & ~keep).sum())
            good = valid & keep
            if good.any():
                records.append((j[good], points[good], votes[:, good].T, score[good],
                                consistent[good], gain[good]))
        if not records:
            continue
        sel, points, votes, confidence, consistent, gain = (
            np.concatenate(x) for x in zip(*records))
        stats["measured"] += len(sel)
        spacing = max(pitch, np.sqrt(weight/count))
        faces = _triangulate(photo, points, anchors[sel], votes.T, pitch, spacing, min_views)
        if not len(faces):
            continue
        ids, inverse = np.unique(faces.ravel(), return_inverse=True)
        faces = inverse.reshape(-1, 3).astype(np.int32)
        p = points[ids]
        anchor = anchors[sel[ids]]
        owner = parents[sel[ids]]
        uv = xy[sel[ids]]
        # Use actual calibrated photo samples; no generated leaf or branch color.
        with Image.open(photo.image) as image:
            rgb, valid = _bilinear(np.asarray(image.convert("RGB")), uv)
        if not valid.all():
            raise ValueError("Accepted a point outside the reference image")
        rgb = np.rint(rgb).astype(np.uint8)
        front = photo.project(p)[1] < photo.project(anchor)[1]
        pieces.append(dict(vertices=p, faces=faces, vertex_parents=owner, anchors=anchor,
                           colors=rgb, support=votes[ids].sum(axis=1),
                           reference=np.full(len(ids), photo.name, dtype=f"U{len(photo.name)}"),
                           confidence=confidence[ids], foreground=front,
                           primary_consistent=consistent[ids], photo_gain=gain[ids]))
    return pieces


def _assemble(pieces, gaps, support, veto, stats):
    if pieces:
        offsets = np.cumsum([0] + [len(p["vertices"]) for p in pieces[:-1]], dtype=np.int32)
        faces = np.concatenate([p["faces"] + k for p, k in zip(pieces, offsets)])
        fields = {name: np.concatenate([p[name] for p in pieces])
                  for name in pieces[0] if name != "faces"}
        # A new face may span several parent faces. Use the anchor nearest
        # its barycenter for ownership, keeping exact anchors for each vertex.
        a = fields["anchors"][faces]
        closest = np.linalg.norm(a-a.mean(axis=1, keepdims=True), axis=2).argmin(axis=1)
        parents = fields["vertex_parents"][faces[np.arange(len(faces)), closest]]
        order = np.argsort(parents, kind="stable")
        faces, parents = faces[order], parents[order]
    else:
        faces = np.empty((0, 3), np.int32)
        parents = np.empty(0, np.int32)
        fields = dict(vertices=np.empty((0, 3), float), anchors=np.empty((0, 3), float),
                      vertex_parents=np.empty(0, np.int32), support=np.empty(0, np.int32),
                      colors=np.empty((0, 3), np.uint8), reference=np.empty(0, "U1"),
                      confidence=np.empty(0, np.float32), foreground=np.empty(0, bool),
                      primary_consistent=np.empty(0, bool), photo_gain=np.empty(0, np.float32))
    pts = fields["vertices"]
    stats.update(vertices=len(pts), triangles=len(faces),
                 foreground=int(fields["foreground"].sum()),
                 primary_consistent=int(fields["primary_consistent"].sum()),
                 disconnected_rejected=stats["measured"]-len(pts))
    distances = np.linalg.norm(pts-fields["anchors"], axis=1)
    return SurfaceProposal(faces=faces, parents=parents, gaps=gaps, gap_support=support,
                           gap_veto=veto, displacement=distances, stats=stats, **fields)
