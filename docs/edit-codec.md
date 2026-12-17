# MVD2 indexed edit batches

One batch replaces a set of parent faces with an independently indexed
triangle list. A removal may stand alone. An insertion may keep every
parent face. Shared vertex IDs, face order, winding, per-corner material
coordinates and all integer attributes survive both compression methods
exactly. No decoder needs an entropy model or an index buffer from a
preceding batch.

Application code identifies the canonical parent by its digest, verifies
each range, supplies the world-space step, and decides when to switch
geometry. The low-level codec checks the parent **count** and the encoded
arrays. It has no access to camera evidence, visibility or world positions
and cannot decide if an edit is geometrically sound.

## APIs

```python
from meshsplat.edit_codec import EditBatch, encode_batch, inspect_batch, decode_batch

batch = EditBatch(remove, anchors, delta, faces, sources, uv, colors, confidence)
data = encode_batch(batch, parent_faces=len(parent.faces), method="auto")
stats = inspect_batch(data)
decoded = decode_batch(data, parent_faces=len(parent.faces))
```

`inspect_batch` checks the header, size bounds and CRC. Only a successful
full decode validates the edit. `method="auto"` encodes both `"gzip"` and
`"rans"`, compares their complete byte counts and breaks ties in favor of
gzip. Use either explicit method to benchmark the same data.

```js
import {decodeEditBatch} from "./web/multiview-edit-codec.mjs";
const batch = await decodeEditBatch(bytes, {parentFaces, signal});
```

Pass an ArrayBuffer or Uint8Array. The optional signal cancels before
decoding or between native inflate reads. The decoder uses the Web Streams
`DecompressionStream("deflate-raw")` API for gzip payloads. The rANS path
runs synchronously in JavaScript. Run it in the streaming worker when
latency matters. The returned arrays are flat and in C order.

| Field | Type | Shape | Meaning |
| --- | --- | --- | --- |
| remove | uint32 | R | Strictly increasing parent face IDs |
| anchors | uint32 | N × 3 | Parent face ID and two integer barycentric weights B, C |
| delta | int32 | N × 3 | XYZ steps relative to the barycentric anchor |
| faces | uint32 | F × 3 | Three distinct indices in the new vertex array |
| sources | uint32 | F | Parent face for the material chart |
| uv | uint16 | F × 3 × 2 | B, C for each corner in its own source chart |
| colors | uint8 | N × 3 | Vertex sRGB |
| confidence | uint8 | F | Per-face confidence |

Divide both barycentric weights by 65535. The A weight is the remainder
to one. Every encoded pair must sum to at most 65535. Material sources
may differ from the geometric anchors. For a parent triangle with points
`a, b, c` and normalized weights, reconstruct each vertex as
`A*a + B*b + C*c + step*delta`.

## Framing

All multi-byte words are little-endian. The 36-byte header has no alignment
padding. The 32 MiB codec caps below are safety limits. A transport may
impose a smaller limit on each independent range.

| Offset | Type | Field |
| --- | --- | --- |
| 0 | 4 bytes | ASCII MVD2 |
| 4 | uint8 | Revision 1 |
| 5 | uint8 | 0 for gzip, 1 for rANS |
| 6 | uint16 | Prediction mode 0 for UV planes, 1 for simplex UVs, 2 for same-face corrections, 3 for inherited connectivity |
| 8 | uint32 | Parent face count P, 1 through 1,048,576 |
| 12 | uint32 | R, at most P |
| 16 | uint32 | N, at most 262,144 |
| 20 | uint32 | F, at most 262,144 |
| 24 | uint32 | Predicted byte length, at most 32 MiB |
| 28 | uint32 | Coded payload length, at most 32 MiB |
| 32 | uint32 | CRC-32 of bytes [0,32) followed by bytes [36,end) |

A batch has F > 0 and N ≥ 3, or has only removals with R > 0 and
N = F = 0. For the default UV mode the inclusive predicted length bounds
are `R + 8N + 16F + 3` to `3R + 25N + 26F + 3`. For mode 1, require F > 0,
subtract 12F from the lower bound and add `ceil(9F/8)` to both. Mode 2
requires R = F > 0 and N ≤ 3F. Its bounds are `R + 2F + 5` through
`3R + 15N + 10F + 3`. A mismatch at
any stage rejects the whole batch. CRC-32 detects accidental corruption.
The enclosing index supplies the stronger content digests.

## Prediction

Unsigned integers use canonical unsigned LEB128, up to five bytes. Map a
signed value x to `2*x` for x ≥ 0 and `-2*x-1` otherwise. The predicted
payload for modes 0 and 1 concatenates nine streams in this order.

1. **Removals** use unsigned gaps from the preceding ID plus one. The first
   value is the first ID.
2. **Anchor IDs** use signed differences from the preceding ID, starting
   at zero.
3. **Anchor weights** store all B low bytes, B high bytes, C low bytes and
   C high bytes in four successive planes.
4. **XYZ residuals** encode X, Y and Z separately. For each axis choose
   either the supplied steps or their differences from the previous vertex
   starting at zero. Zigzag the signed values. Choose the shortest of these
   two predictors combined with either LEB128 or bitplanes. A one-byte tag
   sets bit 6 for differencing. Bits 0–5 are zero for LEB128, or one plus
   the number of bitplanes. Zero planes encode an all-zero axis. At most
   33 planes are needed for differences of signed int32 values. Send
   planes most significant first, with vertex zero in bit 7 of each first
   byte and zero padding at the end of each plane. Bit 7 of the tag is
   reserved. These planes are internal to the batch. A separately requested
   precision range can refine a fully validated coarse batch.
5. **Connectivity** starts each face with a byte. A zero byte sends all
   three local IDs. For tag `1 + 3*j + k`, copy the preceding triangle's
   corners j and (j−1) mod 3 to this triangle's corners k and (k+1) mod 3.
   Send only the remaining ID. Both j and k are in [0,2]. Each transmitted
   ID uses a signed difference from one plus the maximum ID in all previous
   faces, or zero for the first triangle. Update this predictor after all
   three corners. Edge reuse preserves the original corner order.
6. **Source IDs** use the same signed prediction as anchor IDs.
7. **Material UVs** in mode 0 subtract the corresponding vertex's anchor
   weights modulo 65536. Send the resulting 3F pairs in four planes as
   in step 3. Mode 1 encodes simplex coordinates as described below.
8. **Colors** transform RGB into (R−G, G, B−G), then subtract the previous
   transformed vertex, starting at zero. Store the three channels
   separately with all arithmetic modulo 256.
9. **Confidence** sends F literal bytes.

### UV prediction on the barycentric simplex

Many corners reuse a previously seen UV or land exactly on a chart
edge. Mode 1 first sends a three-bit tag for each corner in face order,
least significant bit first within both the tag and the byte. The final
byte has zero high padding. Then send the listed literal uint16 words,
in the same corner order. Initialize each vertex's previous pair from its
anchor. Every corner updates its own vertex's previous pair, even across
chart changes. Reuse requires exact equality. There is no rounding.

| Tag | Pair (B, C) | Words sent |
| --- | --- | --- |
| 0 | Previous pair for this vertex | None |
| 1 | (0, 0) | None |
| 2 | (65535, 0) | None |
| 3 | (0, 65535) | None |
| 4 | (B, 0) | B |
| 5 | (0, C) | C |
| 6 | (B, 65535 − B) | B |
| 7 | (B, C) | B then C |

The encoder compares compressed lengths under both UV modes for each
requested entropy method. Equal lengths prefer mode 0. The decoder
reports the chosen mode as `planes` or `simplex` in `inspect_batch`.

### Same-face corrections

An edit that moves existing vertices while retaining the parent chart
at every corner can use mode 2. The encoder checks all of the following
before omitting any field.

* The strictly increasing removals equal the material sources in order.
* Every face uses B,C pairs (0,0), (65535,0), (0,65535) in corner order.
* Every color and confidence byte is zero.
* Visiting the triangle indices in order introduces vertex IDs 0 through
  N−1 consecutively. Each vertex's anchor is its first occurrence's source
  face and that corner's B,C pair.

The entire predicted payload now consists of removal gaps, XYZ residuals
and connectivity, using streams 1, 4 and 5 above in that order. The
decoder copies removals into sources, restores the fixed chart pairs and
zero attributes, then assigns anchors on first use. An ID out of sequence
or an unused vertex rejects the batch. A later corner sharing that vertex
keeps its own source chart. No parent positions are needed for entropy
decoding. The caller still verifies the parent digest before use.

`inspect_batch` reports `uvCoding="identity"` for this mode. All other
edits retain one of the general encodings. Mixing a correction with a
material-changing edit in one atomic batch prevents this optimization.

### Inherited connectivity

Mode 3 encodes same-face corrections against the exact parent L2
triangle indices. It requires gzip and a nonempty replacement.
Renumber the selected parent faces in first-use order to recover the
local index array. The stream carries a CRC of this parent topology.
It omits the triangle array and stores an activity mask over vertices.
For each group of up to 512 active vertices, each coordinate uses only
the bit planes required by its largest zigzag value. Padding must be zero.
Separate precision ranges still apply after decoding the coarse batch.

Pass the canonical L2 indices as `parent_indices` to the Python batch API.
The package reader supplies these from its bound parent. The encoder
compares complete payload lengths against the ordinary modes when
the correction can be represented exactly. General topology changes
continue to use explicit connectivity.

## Entropy coding

Gzip stores the concatenated streams in one member without optional
fields. Both decoders cap decompressed output, check the trailer, and
reject trailing members.

The rANS method assigns one independent byte context to each predicted
stream, three for mode 2 and nine otherwise. A context starts with its predicted byte length as unsigned
LEB128 and a one-byte mode. Mode 0 sends that many literals. Mode 1 sends
one byte repeated at least twice. Mode 2 sends a static histogram and a
byte-normalized rANS stream. High-entropy contexts may use literals to
avoid histogram overhead.

For mode 2 send the alphabet size minus one in a byte, then its 2–256
symbols in strictly increasing order. Each symbol except the last is
followed by its positive unsigned LEB128 frequency. The last frequency
completes the sum to 4096. The encoder reserves one slot per used symbol,
then apportions the rest proportionally by largest remainder. Break ties
in ascending symbol order.

Read a uint32 initial state in [2²³, 2³¹). For each byte, find the
symbol whose cumulative frequency interval contains `slot = state % 4096`.
With the symbol's interval start and frequency, compute
`state = frequency * floor(state / 4096) + slot - start`. While state
is below 2²³, read a byte and set `state = 256 * state + byte`. The final
state must be 2²³. All contexts together must end at the exact coded and
predicted lengths.

## Reproducing the checks

Run `python -m pytest -q tests/test_edit_codec.py` with Node 22 or newer
on PATH for the cross-language cases. The test uses a synthetic triangle
strip with shared edges, discontinuous material coordinates and random
colors. It also exercises signed extremes, insertions, removals and
corrupt payloads whose outer checksum was recomputed. Its compression
checks measure the codec on a controlled topology. Assess field transfer
costs separately with the actual edits, their index and precision ranges.
