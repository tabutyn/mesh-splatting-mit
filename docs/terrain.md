# Converting Gaussian terrain to meshes

The terrain converter uses the installed CPU dependencies. It reads aligned
Gaussian PLYs, estimates elevation and color on a shared horizontal grid, and
exports a colored GLB and a NumPy archive per tile and level. All paths can
point outside the repository.

## Example

For a Y-up scene measured in meters, covering x from 0 to 1,024 and z from
−256 to 256, split it at x = 512 and generate four levels.

```sh
python -m meshsplat.terrain west.ply east.ply --out /path/to/new-meshes --bounds 0 -256 1024 256 --spacing 1 --cuts 512 --levels 4
```

Use an output directory that does not yet exist. The source files are read
only. The output includes `slice-01/lod-0.glb`, `slice-01/lod-0.npz`, matching
files for slice 02, and a `combined/` directory containing the full terrain.
Omit `--cuts` for a single `slice-01/` without a duplicate combined mesh.
The input tiles and output slices are independent. For example, one PLY
can produce three slices. Check `manifest.json` for the settings, input
hashes, accepted Gaussian counts, and bounds and triangle counts per mesh.

### Input conventions

Use binary little-endian PLY with a vertex table first, all properties
stored as float32, and at least these properties.

| Property | Interpretation |
| --- | --- |
| `x`, `y`, `z` | Position in a common Y-up frame |
| `opacity` | Opacity logit, converted with the sigmoid function |
| `f_dc_0`, `f_dc_1`, `f_dc_2` | RGB spherical harmonic DC coefficients, decoded as 0.5 + DC / √(4π) |

All other attributes are ignored. Ensure the same units and coordinate
system across sources. A point cloud in a different basis needs conversion
before fusion. The GLB stores linear RGB vertex colors in a two-sided,
unlit material. The NPZ contains float `vertices`, zero-based triangle
`faces`, and `colors` in encoded RGB from 0 to 1.

### Placement, tiling and scale

The horizontal axes are U and V. `--origin X Z` sets the horizontal origin.
`--axis DX DZ` sets U to the normalized direction (dx, dz). V points along
(dz, −dx), so +U crossed with +V points up. Defaults give U = X and V = −Z.
`--bounds U0 V0 U1 V1` specifies the extent on these axes. The grid rounds
the upper extent up to the next sample. Samples are assigned to their
nearest grid vertex.

`--spacing` is the finest grid pitch. LOD n samples every 2ⁿ rows and
columns. `--cuts` takes increasing U coordinates. Their nearest row index,
round((U − U0) / spacing), must be divisible by 2^(levels − 1). Every tile
uses the same filtered grid, so adjacent tiles at equal LOD share the same
seam positions and colors. Mixed LOD boundaries need stitching in the
consumer.

The GLB stays in the original PLY frame. For a normalized camera solve, use
`--scale S --translation TX TY TZ` when the relation is
`PLY = S * camera_world + [TX, TY, TZ]`. This applies the inverse mapping
to the NPZ vertices only. The defaults preserve the original coordinates.
The converter does not estimate a registration or a rotation.

### Filtering and limits

- `--heights LOW HIGH` clips the Y range. `--min-opacity` defaults to 0.05.
- Each source contributes a median elevation per occupied cell. The converter
  reduces the influence of points farther from that median, then combines
  elevation and DC color using the remaining opacity weights.
- `--min-weight` defaults to 0.25. After thresholding, a small morphological
  closing bridges narrow gaps, and `--min-component` excludes connected
  regions smaller than 32 samples by default. A local median and light
  Gaussian smoothing suppress spikes. Faces follow the smaller diagonal
  height difference in each cell.
- This is a heightfield. It cannot encode multiple layers at one horizontal
  position. Overhangs, caves, canopy and sheer cliffs may show flattened
  or stretched features. Large gaps remain open. The output has no
  underside or watertightness guarantee. The baked DC colors do not
  preserve directional highlights.
- Processing retains one source's compact samples and sort buffers plus the
  common grid. The grid is limited to 25 million samples. Start with larger
  spacing or smaller bounds when memory is tight. For very large source
  PLYs, split the input spatially before conversion.

Run `python -m pytest tests/test_terrain.py -q` to check filtering, oriented
faces, seams, frame conversion, binary GLB layout, and input validation.
