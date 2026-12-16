# Measuring incremental mesh transfer

Run the comparison against a base mesh, its MVD1 manifest and an
[MVD2 edit package](edit-codec.md).

```sh
python -m meshsplat.edit_benchmark scene.mvm detail/manifest.json edits/manifest.json
```

The Python entry point is `meshsplat.edit_benchmark.benchmark(edit_reader)`.
It reads the declared ranges through `EditReader`, checks their digests
and decodes one edited tile at a time. Pass the expected manifest descriptor
to `EditReader` when reading a package from outside your trust boundary.
An untouched tile contributes no bytes to any candidate.

## Reading the report

| JSON field | Bytes counted |
| --- | --- |
| `parentGeometryBytes` | Existing MVD1 L1 and L2 geometry ranges for the edited tiles |
| `geometryBytes` | MVD2 batch bytes actually stored, including headers |
| `fineBytes` | Optional precision ranges, including sparse vertex masks and padding |
| `payloadBytes` | Actual geometry plus fine ranges, checked against bundle lengths |
| `indexBytes` | Exact size of the MVD2 JSON manifest on disk |
| `packageBytes` | Actual payload plus MVD2 manifest |
| `parentPlusPayloadBytes` | MVD1 geometry and MVD2 payload if neither set of ranges is resident |
| `gzipBytes`, `ransBytes`, `autoBytes` | Re-encoded batch bytes under the same partition, **excluding** the common fine ranges |
| `changedGzipBytes` | One indexed changed-only packet per edited tile at final precision |
| `replacementGzipBytes` | One indexed full replacement per edited tile at final precision |

`actualMethods` counts stored batches of each kind. `autoMethods`
counts the smaller re-encoding for each batch, with ties assigned to gzip.
The number of vertices is the number of submitted edit records before
welding. `removed` and `added` count faces.

`payloadFractionOfChanged` and `payloadFractionOfReplacement` divide the
actual geometry **plus precision** bytes by each comparator's final
payload. A fraction above one means the comparator is smaller. An empty
package reports null fractions. These ratios assume a resident parent.
For a cold geometry request, compare `parentPlusPayloadBytes` to
`replacementGzipBytes`. A changed-only packet needs the parent too.
Neither comparison charges for the common base mesh, atlas and photo
textures, HTTP headers, or MVD1 index. The independent comparators have
no separate transport index or hashes. Use `packageBytes` when including
the edit index in a transfer allowance.

## What the two gzip alternatives contain

Each comparator has one gzip member per edited tile at compression level
six. It can share records across independently switchable MVD2 batches
and pays no precision-layer or random-access overhead. Fixed-width integer
columns use the narrowest lossless type among 8, 16, 32 and 64 bits.
For each tile the benchmark tries three layouts and counts the smallest
actual compressed payload.

* Literal row-major columns.
* Byte planes, with the least significant byte of the first component first.
* Byte planes after subtracting the preceding row modulo each integer
  width, or XORing successive float bit patterns. The first row is literal.

The compressed member includes a one-byte layout ID, little-endian uint32
counts and one byte per column for its element width. Empty arrays have
zero payload. Counts and the fixed column order determine all boundaries.

### Changed-only packet

This comparison gives the decoder the same canonical L2 parent. It
retains deletion IDs, shared local vertices and indexed additions. A
vertex with identical anchor, signed offset and sRGB can be shared across
batches. Unused vertices are dropped. A shared corner can still have
different material coordinates in each triangle.

Counts are removals, vertices, faces and the ratio between the manifest
step and the finest step used in the tile. Mixed precision levels are
converted to the finest integer grid by an exact factor of four. Columns
are removal IDs, anchor face IDs, anchor weight pairs, signed XYZ steps,
triangle indices, source face IDs, corner weight pairs, RGB triples and
confidence. This tests the benefit of mesh-specific prediction and
entropy coding against an already compact sparse representation.

### Full replacement

This alternative draws the final indexed patch without reconstructing
its MVD1 topology. It keeps only referenced positions, including their
original sharing at fixed seams. A welded position is split only when
two edited corners there require different RGB values. An unchanged face
may reference a painted vertex because it does not apply that color.
Only edited vertices and faces need color and confidence. Positions use
float32 rendering precision. Geometry for subsequent CPU measurements
may require the original float64 reconstruction.

Counts are live positions, retained faces, added faces, used charts and
painted positions. Columns are XYZ triples, triangle indices, local chart
IDs, corresponding original face IDs, per-face chart table indices,
retained UVs, low and high bits of added UVs, RGB triples and confidence.
Painted positions and added faces come last in their respective arrays.

The two MVD1 midpoint levels place retained material coordinates on the
quarter grid. Each corner's B and C fit in one byte as `B | (C << 3)`
after scaling by four. Edited UVs use the denominator `4 * 65535` to
preserve their exact rational value in the original chart. Store six
uint16 low words per triangle and pack the high two bits of each component
four per byte, least significant pair first. The benchmark checks these
coordinates against the decoded patch before counting bytes.

Run `python -m pytest -q tests/test_edit_benchmark.py` to regenerate
MVD1 and MVD2 examples, invert the selected gzip layouts and compare
positions, chart IDs, UVs, colors, confidence and deletion information.
This measures transfer. It provides no held-out evidence of better
reconstruction or a guarantee that the smaller package draws faster.
