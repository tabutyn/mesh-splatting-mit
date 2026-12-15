"""Turn aligned, Y-up Gaussian PLY tiles into shared-edge terrain meshes.

Each tile is reduced to a robust colored elevation grid. Overlapping sources
share that grid before any LOD sampling or slicing, so seams are identical.
"""

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import struct

import numpy as np
from scipy import ndimage
from scipy.special import expit


@dataclass
class Grid:
    """Rotated XZ grid in input units, with rows along the supplied axis."""

    origin: tuple
    axis: tuple
    bounds: tuple
    spacing: float

    def __post_init__(self):
        if not np.isfinite([*self.origin, *self.axis, *self.bounds, self.spacing]).all():
            raise ValueError("Grid parameters must be finite")
        x, z = self.axis
        norm = np.hypot(x, z)
        if norm == 0 or self.spacing <= 0:
            raise ValueError("Expected a nonzero axis and positive spacing")
        self.rotation = np.array([[x, z], [z, -x]]) / norm
        u0, v0, u1, v1 = self.bounds
        if u0 >= u1 or v0 >= v1:
            raise ValueError("Expected increasing grid bounds")
        self.shape = (int(np.ceil((u1-u0) / self.spacing)) + 1,
                      int(np.ceil((v1-v0) / self.spacing)) + 1)

    def indices(self, x, z):
        x, z = x - self.origin[0], z - self.origin[1]
        u = x * self.rotation[0, 0] + z * self.rotation[0, 1]
        v = x * self.rotation[1, 0] + z * self.rotation[1, 1]
        return (np.rint((u - self.bounds[0]) / self.spacing).astype(np.int64),
                np.rint((v - self.bounds[1]) / self.spacing).astype(np.int64))

    def location(self, row, col):
        uv = np.column_stack((row, col)) * self.spacing + self.bounds[:2]
        return uv @ self.rotation + self.origin


def _ply_schema(stream):
    """Read binary little-endian PLYs whose first element is a Gaussian table."""
    if stream.readline().strip() != b"ply" or stream.readline().strip() != b"format binary_little_endian 1.0":
        raise ValueError("Expected a little-endian binary PLY")
    fields = []
    count = None
    read_properties = False
    while True:
        line = stream.readline(4096)
        if not line or len(line) == 4096:
            raise ValueError("Invalid PLY header")
        words = line.decode("ascii").split()
        if not words:
            continue
        if words[0] == "end_header":
            break
        if words[0] == "element":
            if count is None:
                if words[1] != "vertex":
                    raise ValueError("Expected vertex data first")
                count = int(words[2])
                read_properties = True
            else:
                read_properties = False
        if read_properties and words[0] == "property":
            if words[1] not in ("float", "float32"):
                raise ValueError("Expected float32 Gaussian properties")
            fields.append(words[2])
    required = {"x", "y", "z", "opacity", "f_dc_0", "f_dc_1", "f_dc_2"}
    if not count or count < 0 or not required.issubset(fields):
        raise ValueError("Expected a nonempty Gaussian PLY with position, opacity and SH DC")
    dtype = np.dtype([(name, "<f4") for name in fields])
    if count * dtype.itemsize > Path(stream.name).stat().st_size - stream.tell():
        raise ValueError("Truncated PLY vertex table")
    return count, dtype


def _read_samples(path, grid, heights, min_opacity):
    """Keep one compact record per usable Gaussian, discarding SH and rotations."""
    with path.open("rb") as stream:
        count, schema = _ply_schema(stream)
        digest = hashlib.sha256()
        pos = stream.tell()
        stream.seek(0)
        digest.update(stream.read(pos))
        samples = np.empty(count, dtype=[("cell", "i4"), ("y", "f4"),
                                         ("alpha", "f4"), ("rgb", "f4", (3,))])
        cursor = 0
        batch = 256_000
        for start in range(0, count, batch):
            n = min(batch, count - start)
            block = stream.read(n * schema.itemsize)
            digest.update(block)
            data = np.frombuffer(block, dtype=schema, count=n)
            opacity = expit(data["opacity"])
            y = data["y"]
            good = ((opacity >= min_opacity) & np.isfinite(y) & (y >= heights[0]) & (y <= heights[1])
                    & np.isfinite(data["x"]) & np.isfinite(data["z"]))
            for c in range(3):
                good &= np.isfinite(data[f"f_dc_{c}"])
            ids = np.flatnonzero(good)
            i, j = grid.indices(data["x"][ids], data["z"][ids])
            inside = (i >= 0) & (j >= 0) & (i < grid.shape[0]) & (j < grid.shape[1])
            ids = ids[inside]
            target = samples[cursor:cursor + len(ids)]
            target["cell"] = i[inside] * grid.shape[1] + j[inside]
            target["y"] = y[ids]
            target["alpha"] = opacity[ids]
            for c in range(3):
                target["rgb"][:, c] = 0.5 + 0.28209479177387814 * data[f"f_dc_{c}"][ids]
            cursor += len(ids)
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return samples[:cursor], dict(file=path.name, count=count, accepted=cursor, sha256=digest.hexdigest())


def accumulate(sums, samples, spacing):
    """Use median elevation per cell to suppress floating outliers before blending."""
    if not len(samples):
        return
    size = sums.shape[1]
    # One sort per source. Pack the cell and quantized height into an integer
    # so the stable radix sort stays inexpensive even for large point clouds.
    keys = samples["cell"].astype(np.int64) << 32
    heights = np.rint((samples["y"] - samples["y"].min()) * 1000)
    if heights.max() >= 2**32:
        raise ValueError("Input vertical extent exceeds terrain quantization range")
    keys += heights.astype(np.int64)
    order = np.argsort(keys, kind="stable")
    del keys, heights
    counts = np.bincount(samples["cell"], minlength=size)
    active = np.flatnonzero(counts)
    ends = np.cumsum(counts[active])
    median = np.zeros(size, dtype=np.float32)
    lower = order[ends - (counts[active] // 2) - 1]
    upper = order[ends - (counts[active] + 1) // 2]
    median[active] = 0.5 * (samples["y"][lower] + samples["y"][upper])
    del order, counts
    for start in range(0, len(samples), 1_000_000):
        subset = samples[start:start + 1_000_000]
        cells = subset["cell"]
        delta = (subset["y"] - median[cells]) / (2.0 * spacing)
        weight = subset["alpha"] / (1 + delta**2)
        for result, value in zip(sums, (weight, weight * subset["y"],
                                         *(weight * rgb for rgb in subset["rgb"].T))):
            result += np.bincount(cells, weights=value, minlength=size)


def _large_components(mask, keep):
    components, _ = ndimage.label(mask)
    populations = np.bincount(components.ravel())
    populations[0] = 0
    return populations[components] >= max(keep, 1)


def surface(sums, grid, min_weight, min_component):
    """Close tiny gaps and suppress isolated elevation spikes without extrapolating."""
    valid = (sums[0] >= min_weight).reshape(grid.shape) & (sums[0].reshape(grid.shape) > 0)
    if not valid.any():
        raise ValueError("No usable Gaussian samples inside the requested bounds")
    support = ndimage.binary_closing(valid, iterations=2) | valid
    support = _large_components(support, min_component)
    if not support.any():
        raise ValueError("No connected surface meets the minimum size")
    nearest = ndimage.distance_transform_edt(~valid, return_distances=False, return_indices=True)
    nearest = tuple(nearest)
    fields = []
    for i in range(1, 5):
        field = (sums[i] / np.maximum(sums[0], 1e-12)).reshape(grid.shape)[nearest]
        if i == 1:
            local = ndimage.median_filter(field, size=3, mode="nearest")
            # Preserve cliff breaks and ridges, damp isolated spikes.
            field = local + np.clip(field - local, -2 * grid.spacing, 2 * grid.spacing) * 0.55
            field = ndimage.gaussian_filter(field, 0.57)
        else:
            field = ndimage.gaussian_filter(field, 0.48).clip(0, 1)
        fields.append(field)
    return np.stack(fields, axis=2), support


def triangulate(grid, fields, support, step=1, start=0, end=None):
    """Select a diagonal per quad and orient triangles toward positive Y."""
    end = grid.shape[0] - 1 if end is None else end
    present = support[start:end + 1:step, ::step]
    row, col = np.nonzero(present)
    row, col = row * step + start, col * step
    xz = grid.location(row, col)
    values = fields[row, col]
    vertices = np.column_stack((xz[:, 0], values[:, 0], xz[:, 1])).astype(np.float32)
    indices = np.full(present.shape, -1, dtype=np.int32)
    indices[present] = np.arange(len(row))
    a, b = indices[:-1, :-1], indices[1:, :-1]
    c, d = indices[1:, 1:], indices[:-1, 1:]
    if not len(vertices):
        raise ValueError("No vertices for this tile and grid spacing")
    height = vertices[:, 1]
    ac = ((a >= 0) & (c >= 0)
          & ((b < 0) | (d < 0) | (np.abs(height[a] - height[c]) <= np.abs(height[b] - height[d]))))
    triangles = []
    for mask, triple in ((ac, (a, b, c)), (ac, (a, c, d)), (~ac, (a, b, d)), (~ac, (b, c, d))):
        valid = mask & (triple[0] >= 0) & (triple[1] >= 0) & (triple[2] >= 0)
        triangles.append(np.column_stack([idx[valid] for idx in triple]))
    faces = np.concatenate(triangles)
    if not len(faces):
        raise ValueError("No triangles for this tile and grid spacing")
    used = np.zeros(len(vertices), dtype=bool)
    used[faces] = True
    remap = np.cumsum(used, dtype=np.int32) - 1
    return vertices[used], remap[faces], values[used, 1:]


def save_glb(path, vertices, faces, colors):
    """Write a self-contained glTF 2.0 scene with linear RGB vertex colors."""
    # GLB attributes are expressed in linear color space. Keep the terrain
    # unlit so its baked color can also be viewed without a light rig.
    linear = np.where(colors <= 0.04045, colors / 12.92, ((colors + 0.055) / 1.055)**2.4)
    sections = [vertices.astype("<f4"), linear.astype("<f4"), faces.astype("<u4").ravel()]
    lengths = [a.nbytes for a in sections]
    doc = {
        "asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}], "extensionsUsed": ["KHR_materials_unlit"],
        "materials": [{"extensions": {"KHR_materials_unlit": {}}, "doubleSided": True}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "COLOR_0": 1},
                                   "indices": 2, "material": 0}]}],
        "buffers": [{"byteLength": sum(lengths)}],
        "bufferViews": [{"buffer": 0, "byteOffset": sum(lengths[:i]), "byteLength": length,
                         "target": 34962 if i < 2 else 34963} for i, length in enumerate(lengths)],
        "accessors": [{"bufferView": i, "componentType": 5126 if i < 2 else 5125,
                       "count": len(a), "type": "VEC3" if i < 2 else "SCALAR"}
                      for i, a in enumerate(sections)],
    }
    doc["accessors"][0].update(min=sections[0].min(0).tolist(), max=sections[0].max(0).tolist())
    header = json.dumps(doc, separators=(",", ":")).encode()
    header += b" " * (-len(header) % 4)
    with Path(path).open("wb") as stream:
        stream.write(struct.pack("<4s4I", b"glTF", 2, 28 + len(header) + sum(lengths),
                                 len(header), 0x4E4F534A))
        stream.write(header)
        stream.write(struct.pack("<I4s", sum(lengths), b"BIN\0"))
        for section in sections:
            section.tofile(stream)


def build(args):
    grid = Grid(args.origin, args.axis, args.bounds, args.spacing)
    if grid.shape[0] * grid.shape[1] > 25_000_000:
        raise ValueError("Reduce the bounds or increase spacing to stay under 25M grid samples")
    if not 1 <= args.levels <= 8 or not args.scale > 0 or not np.isfinite(args.scale):
        raise ValueError("Expected 1 to 8 levels and a positive finite scale")
    stride = 2**(args.levels - 1)
    cuts = [0] + [round((u - args.bounds[0]) / args.spacing) for u in args.cuts] + [grid.shape[0]-1]
    if any(i >= j for i, j in zip(cuts, cuts[1:])) or any(i % stride for i in cuts[1:-1]):
        raise ValueError("Cuts must increase and align with the coarsest grid rows")
    args.out.mkdir(exist_ok=False, parents=True)
    manifest = dict(grid=vars(args).copy(), sources=[], meshes=[])
    manifest["grid"].pop("out")
    manifest["grid"].pop("sources")
    manifest["grid"]["cut_rows"] = cuts
    manifest["grid"]["frame"] = "GLB uses Y-up input units. GLB = scale * NPZ + translation"
    sums = np.zeros((5, grid.shape[0] * grid.shape[1]), dtype=np.float32)
    for i, path in enumerate(args.sources, 1):
        print(f"Reading source {i}/{len(args.sources)}", flush=True)
        samples, record = _read_samples(path, grid, args.heights, args.min_opacity)
        if not len(samples):
            raise ValueError(f"No in-bounds samples for {path}")
        print(f"Fusing {len(samples):,} of {record['count']:,} samples", flush=True)
        accumulate(sums, samples, args.spacing)
        del samples
        manifest["sources"].append(record)
    fields, support = surface(sums, grid, args.min_weight, args.min_component)
    del sums
    tiles = [(f"slice-{i:02}", lo, hi) for i, (lo, hi) in enumerate(zip(cuts, cuts[1:]), 1)]
    if len(tiles) > 1:
        tiles.append(("combined", 0, grid.shape[0] - 1))
    # Emit a mid-resolution preview first, then the remaining levels.
    for level in sorted(range(args.levels), key=lambda level: abs(level - 1)):
        for name, start, end in tiles:
            positions, faces, colors = triangulate(grid, fields, support, 2**level, start, end)
            target = args.out / name / f"lod-{level}"
            target.parent.mkdir(exist_ok=True)
            np.savez(target.with_suffix(".npz"), vertices=(positions - args.translation) / args.scale,
                     faces=faces, colors=colors)
            save_glb(target.with_suffix(".glb"), positions, faces, colors)
            record = dict(name=name, level=level, spacing=args.spacing * 2**level,
                          vertices=len(positions), faces=len(faces), min=positions.min(0).tolist(),
                          max=positions.max(0).tolist())
            manifest["meshes"].append(record)
            print(f"{name} LOD {level}: {len(positions):,} vertices, {len(faces):,} faces", flush=True)
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", nargs="+", type=Path, help="aligned Y-up Gaussian PLYs")
    parser.add_argument("--out", type=Path, required=True, help="a new output directory")
    parser.add_argument("--origin", nargs=2, type=float, default=[0., 0.], metavar=("X", "Z"))
    parser.add_argument("--axis", nargs=2, type=float, default=[1., 0.], metavar=("DX", "DZ"))
    parser.add_argument("--bounds", nargs=4, type=float, required=True, metavar=("U0", "V0", "U1", "V1"))
    parser.add_argument("--spacing", type=float, required=True, help="base grid pitch, in source units")
    parser.add_argument("--levels", type=int, default=3)
    parser.add_argument("--cuts", nargs="*", type=float, default=[], help="tile boundaries along U")
    parser.add_argument("--heights", nargs=2, type=float, default=[-1e10, 1e10])
    parser.add_argument("--min-opacity", type=float, default=0.05)
    parser.add_argument("--min-weight", type=float, default=0.25)
    parser.add_argument("--min-component", type=int, default=32, help="minimum connected grid samples")
    parser.add_argument("--scale", type=float, default=1., help="input units per NPZ scene unit")
    parser.add_argument("--translation", nargs=3, type=float, default=[0., 0., 0.])
    args = parser.parse_args(argv)
    try:
        build(args)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
