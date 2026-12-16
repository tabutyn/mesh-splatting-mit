"""Canonical face order and edge prediction shared by the MVD1 encoder and decoder."""

from dataclasses import dataclass
from functools import cached_property

import numpy as np


@dataclass(frozen=True)
class Patch:
    """Local indexed geometry. Corner UVs are relative to the original face chart."""

    vertices: np.ndarray
    faces: np.ndarray
    face_ids: np.ndarray
    parents: np.ndarray | None
    uv: np.ndarray | None


def base_patch(base, face_ids, *, charts=True):
    ids, inv = np.unique(base.faces[face_ids].ravel(), return_inverse=True)
    faces = inv.reshape(-1, 3).astype(np.int32)
    parents, uv = None, None
    if charts:
        parents = np.arange(len(faces), dtype=np.int32)
        uv = np.broadcast_to(np.array([[0, 0], [1, 0], [0, 1]], dtype=np.float32),
                             (len(faces), 3, 2))
    return Patch(base.vertices[ids], faces, face_ids, parents, uv)


def _templates():
    """AB, BC and CA map to bits 1, 2 and 4 and corner slots 3, 4 and 5."""
    result = np.zeros((8, 4, 3), dtype=np.int32)
    result[0, 0] = (0, 1, 2)
    for a in range(3):
        b, c = (a + 1) % 3, (a + 2) % 3
        m, n = a + 3, b + 3
        result[1 << a, :2] = ((a, m, c), (m, b, c))
        result[(1 << a) | (1 << b), :3] = ((a, m, c), (m, n, c), (m, b, n))
    result[7] = ((0, 3, 5), (3, 1, 4), (5, 4, 2), (3, 4, 5))
    return result


_TEMPLATES = _templates()
_MAX_RELIEF = 0.35


class Split:
    """Compute one topological step without a stored edge or child index buffer.

    The first occurrence of an unoriented edge determines its ordinal. Splitting
    only edges with two incident faces leaves the original outer ring intact.
    """

    def __init__(self, patch):
        self.patch = patch
        xyz, f = patch.vertices, patch.faces
        a, b = f.ravel(), f[:, [1, 2, 0]].ravel()
        keys = np.minimum(a, b).astype(np.int64) * len(xyz) + np.maximum(a, b)
        _, first, inv, counts = np.unique(keys, return_index=True, return_inverse=True,
                                          return_counts=True)
        inv = inv.reshape(-1)
        split = np.flatnonzero(counts == 2)
        split = split[np.argsort(first[split])]
        left = first[split]
        right = np.bincount(inv, weights=np.arange(len(inv)))[split].astype(np.int64) - left
        self.ids = np.column_stack((a[left], b[left]))
        self.endpoints = xyz[self.ids]
        self.mid = (self.endpoints[:, 0] + self.endpoints[:, 1]) * 0.5
        self.length = np.linalg.norm(self.endpoints[:, 1] - self.endpoints[:, 0], axis=1)

        x, y, z = xyz[f].transpose(1, 0, 2)
        self.area = np.cross(y - x, z - x)
        self.area2 = np.einsum("ij,ij->i", self.area, self.area)
        normals = self.area[left // 3] + self.area[right // 3]
        scale = np.linalg.norm(normals, axis=1)
        self.normals = np.divide(normals, scale[:, None], out=np.zeros_like(normals),
                                 where=scale[:, None] > 1e-20)
        # Collapsed base faces may occur after position quantization. Never
        # invent a new surface by moving an edge of one of these faces.
        self.usable = ((scale > 1e-20) & (self.area2[left // 3] > 1e-40)
                       & (self.area2[right // 3] > 1e-40))

        lookup = np.full(len(counts), -1, dtype=np.int32)
        lookup[split] = np.arange(len(split), dtype=np.int32)
        self.slots = lookup[inv].reshape(-1, 3)
        self.face_count = len(f) + 2 * len(self.ids)

    def _children(self, parents):
        slots = self.slots[parents]
        has_mid = slots >= 0
        code = has_mid @ np.array([1, 2, 4], dtype=np.int32)
        number = 1 + has_mid.sum(axis=1)
        source = np.repeat(np.arange(len(slots), dtype=np.int32), number)
        local = np.arange(len(source)) - (number.cumsum() - number)[source]
        corners = _TEMPLATES[code[source], local]
        mapping = np.column_stack((self.patch.faces[parents], len(self.patch.vertices) + slots))
        indices = mapping[source[:, None], corners]
        origin = source if isinstance(parents, slice) else parents[source]
        return indices, origin, corners

    @cached_property
    def _all(self):
        return self._children(slice(None))

    @property
    def faces(self):
        return self._all[0]

    @property
    def origin(self):
        return self._all[1]

    def positions(self, codes, step):
        new = self.mid + (codes.astype(np.float64) * step)[:, None] * self.normals
        return np.vstack((self.patch.vertices, new))

    def reconstruct(self, codes, step):
        """Advance the mesh exactly as the browser will, including UV seams."""
        xyz = self.positions(codes, step)
        parent, uv = None, None
        if self.patch.uv is not None:
            parent = self.patch.parents[self.origin]
            corners = self.patch.uv
            mids = (corners + corners[:, [1, 2, 0]]) * 0.5
            table = np.concatenate((corners, mids), axis=1)
            uv = table[self.origin[:, None], self._all[2]]
        return Patch(xyz, self.faces, self.patch.face_ids, parent, uv)

    def _guard(self, codes, step, *, swept=False):
        """Remove displacements that would invert a child in its parent's plane."""
        # Linear midpoints cannot invert an unmodified face. On sparse
        # relief, especially at the terminal level, avoid building those
        # child triangles altogether. Negative slots index the false sentinel.
        if np.count_nonzero(codes) * 4 < len(codes):
            active = np.r_[codes != 0, False]
            parents = np.flatnonzero(active[self.slots].any(axis=1))
            faces, origin, _ = self._children(parents)
        else:
            faces, origin, _ = self._all
        for _ in range(8):
            xyz = self.positions(codes, step)
            x, y, z = xyz[faces].transpose(1, 0, 2)
            projected = np.einsum("ij,ij->i", np.cross(y - x, z - x), self.area[origin])
            area2 = self.area2[origin]
            flipped = (area2 > 1e-40) & (projected < 1e-5 * area2)
            if swept:
                # Signed area is linear for a child with at most one moving
                # vertex. All other templates start at 1/4 of the parent.
                fixed = len(self.patch.vertices)
                moving = np.r_[np.zeros(fixed, bool), codes != 0]
                rows = np.flatnonzero((moving[faces].sum(axis=1) > 1) & (area2 > 1e-40))
                if len(rows):
                    delta = np.zeros_like(xyz)
                    delta[fixed:] = (codes.astype(np.float64) * step)[:, None] * self.normals
                    da, db, dc = delta[faces[rows]].transpose(1, 0, 2)
                    quadratic = np.einsum("ij,ij->i", np.cross(db-da, dc-da),
                                          self.area[origin[rows]])
                    start = .25 * area2[rows]
                    half = .5 * (start + quadratic - projected[rows])
                    # A(t) = start - 2*half*t + quadratic*t*t. Only an
                    # interior, convex minimum can beat both endpoints.
                    inner = (half > 0) & (half < quadratic)
                    t = half[inner] / quadratic[inner]
                    flipped[rows[inner]] |= start[inner] - t*half[inner] < 1e-5*area2[rows[inner]]
            if not flipped.any():
                return
            touched = self.slots[origin[flipped]]
            bad = touched[touched >= 0]
            if not codes[bad].any():
                return
            codes[bad] = 0
        # Pathological cascades on a highly folded strip should not trap the
        # encoder or emit an inside-out patch.
        codes.fill(0)

    def check_codes(self, codes, step, *, swept=False):
        """Check a decoded range. Optionally require safe intermediate shapes."""
        if not codes.any():
            return
        # The cap is applied before rounding. Even the lowest possible
        # unrounded value in an occupied quantization bin must fit.
        with np.errstate(over="ignore"):
            lower = (np.abs(codes.astype(np.float64)) - 0.5) * step
        if np.any(lower > _MAX_RELIEF * self.length + 1e-9):
            raise ValueError("Displacement exceeds the edge-length limit")
        checked = codes.copy()
        self._guard(checked, step, swept=swept)
        if not np.array_equal(codes, checked):
            raise ValueError("Displacement would invert a child triangle")

    def encode(self, level, provider, precision):
        """Ask the observation provider for signed corrections in world units."""
        values = np.zeros(len(self.ids), dtype=np.float64)
        use = self.usable
        observed = 0
        if use.any():
            offset, support = provider(level, self.endpoints[use], self.normals[use],
                                       ids=self.ids[use])
            offset, support = np.asarray(offset, dtype=float), np.asarray(support)
            if (offset.shape != (int(use.sum()),) or support.shape != offset.shape
                    or support.dtype != bool or not np.isfinite(offset[support]).all()):
                raise ValueError("Invalid displacement provider output")
            observed = int(support.sum())
            values[use] = np.where(support, offset, 0)
        cap = self.length * _MAX_RELIEF
        np.clip(values, -cap, cap, out=values)
        step = max(float(precision), float(np.abs(values).max(initial=0)) / 127.0)
        codes = np.rint(values / step).clip(-127, 127).astype(np.int8)
        before = codes.copy()
        if codes.any():
            self._guard(codes, step, swept=True)
        return codes, step, observed, int(np.count_nonzero(before != codes))
