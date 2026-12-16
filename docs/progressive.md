# Progressive delivery of fitted meshes

Use MSP1 when an application needs a renderable mesh before all the fitted
color data has arrived. It stores every vertex position and triangle in the
base, including winding and face order. A separate stream progressively
improves the color seen from a given camera. The original NPZ remains the
training checkpoint. For browser geometry LODs, use the [mesh stream](lod.md).

## Encode and render

```sh
meshsplat demo --steps 0 --out runs/fixed
meshsplat pack runs/fixed/model.npz --scene runs/fixed/scene --holdout 9 --out runs/fixed/model.msp
meshsplat render runs/fixed/model.msp runs/fixed/scene --image orbit-09.png --max-bytes 40000 --out runs/early.png
meshsplat export runs/fixed/model.msp --out runs/mesh.obj
```

The command reports three absolute offsets in bytes. Use `base_bytes` for
directional vertex shading, `coarse_bytes` for the first complete pass over
the textures and `total_bytes` for all available precision. Both `render`
and `export` accept intermediate limits. A cap smaller than the base raises
an error. OBJ export bakes the constant term and available face color.

For other scenes, reuse the training selection, mask flags, image scale and
holdout interval from `fit`. The encoder sees the checkpoint and the views
you explicitly select. It cannot infer a prior train/test split from NPZ.
Omit `--scene` to use texel error without reading photographs. For radial
cameras, [rectify](method.md#radial-cameras) consistently.

## How the packets are chosen

[MeshSplatting](https://arxiv.org/abs/2512.06818) motivates keeping an
opaque shared surface. [T²-Splat](https://arxiv.org/abs/2611.06974) and
[Beyond Vertex Interpolation](https://arxiv.org/abs/2612.14535) motivate
giving appearance its own capacity on that surface. Following the distinction
between geometry, connectivity and properties in the [Peng, Kim and Kuo
survey](https://mcl.usc.edu/wp-content/uploads/2014/01/200503-Technologies-for-3D-triangular-mesh-compression-a-survey.pdf),
we code these quantities separately. The packet format, priority rule and
measurements below are specific to this implementation.

1. Compress exact float64 coordinates in byte planes. Try both raw vertex
   indices and first differences modulo 2³², keeping the smaller compressed
   representation. Quantize the constant and optional three directional RGB
   terms. The base includes the background, the packet directory and a CRC.
2. Use the model's per-face coordinates (b₁, b₂). In an R×R tile, all taps
   with nonzero bilinear weight inside a triangle satisfy x + y ≤ R for
   zero-based texel indices. Keep the extra diagonal at R. Omitting it
   changes colors near the edge. Unreachable entries decode as zero.
3. Round each retained correction to the nearest multiple of `--step`
   (default 1/2048). Let q be that signed integer and s = 2^bits. Encode
   c = floor((q + s/2) / s) in a coarse packet, then q − sc as signed
   refinement in a later packet. The default reserves six bits for refinement.
   `--bits` accepts 1 through 8. Larger values usually send less data in
   the coarse pass and give it less accuracy. All-zero packets are omitted.
4. Group consecutive faces in blocks of 16 by default. For each training
   camera, rasterize the opaque surface once. Evaluate the quantized base,
   coarse and full colors at the same unmasked nearest hits. For each
   transition, sum the decrease in squared RGB error after clipping and
   divide by that packet's actual compressed bytes. The directory has
   already been paid for in the base. Without views, estimate the decrease
   directly on the retained texels before clipping.
5. Within each pass, send higher benefit per byte first. Break ties by
   block index. All coarse packets precede the refinements. A block with
   zero coarse content can have a fine packet. Sending all packets preserves
   the same quantized result for every schedule, including unseen faces.

This is a greedy schedule. It can leave a few bytes unused and does not
guarantee a PSNR increase on every packet or every camera. A schedule tuned
for one viewing distribution can be worse on another. Each face belongs to
one block, so scheduling leaves geometry, visibility and barycentrics intact.

For a hit inside a triangle, normalized directional components have L1 norm
at most √3. Interpolation weights are nonnegative and sum to one. The final
absolute channel error relative to the fitted model is therefore bounded
by (2 + √3) × step / 2, apart from floating-point roundoff. This includes
the constant, directional and face terms. It assumes valid barycentrics and
a unit or shorter direction. The encoder rejects out-of-range values instead
of silently saturating. Quantized magnitudes must fit within 32767.

## Range decoding

```python
from pathlib import Path
from meshsplat.progressive import Reader

path = Path("runs/fixed/model.msp")
with path.open("rb", buffering=0) as stream:
    def read(offset, length):
        stream.seek(offset)
        return stream.read(length)

    reader = Reader(read, path.stat().st_size)
    print(reader.layout, reader.bytes_read)
    # Render reader.model here using any compatible pinhole camera.
    reader.advance(reader.layout.coarse_bytes)
    reader.advance()
```

A transport can implement the same callback with byte ranges over an
immutable object of known total size. Return exactly the requested bytes.
The decoder reads the header and base, then batches consecutive complete
packets up to 256 KiB per request. A single larger packet is read alone.
Each `advance` limit is an absolute offset. The optional constructor
`max_bytes` permanently caps that reader. The reader updates the same
model in place, so render or copy it before advancing. Inspect
`reader.bytes_read` to measure consumption. A failed packet can be retried
from its start. Earlier successfully applied packets stay committed.

Range decoding limits transfer. The first nonzero detail packet allocates
the dense residual array required by the existing renderer. The default
512 MiB guard covers final model arrays, excluding temporary work buffers.
Set `max_decoded_bytes` on `Reader` or `meshsplat.progressive.load` for a
larger trusted model. The writer keeps compressed packets until sorted.

## Browser decoding

The [ES module](../web/progressive.mjs) accepts both diffuse and directional
models. It requires the browser's deflate `DecompressionStream`. Give it the
header, directory and compressed base as one byte array. The total size is
the size of the entire object. If the prefix size is unknown, pass the first
76 bytes to `mspHeader(headerBytes, totalBytes)` and read `baseBytes` from
the return value. Include those 76 bytes in the prefix.

```js
import {openMSP} from './web/progressive.mjs';

const mesh = await openMSP(prefix, totalBytes);
// Positions, indices and quantized vertex coefficients are available now.
while (!mesh.complete) {
  const start = mesh.bytesRead;
  const chunk = await readRange(start, mesh.nextBytes);
  await mesh.append(chunk, {start, onPacket: updateFaces});
}
```

Supply your own byte transport and rendering callback. A chunk may contain
multiple consecutive complete packets. The decoder rejects gaps, duplicates
at the wrong offset and partial packets. It updates the same typed arrays
throughout the transfer. The callback receives the group, first face, face
count, precision pass and committed byte offset. Positions and coefficients
are float64, indices uint32. Coefficients are already scaled. Residuals are
signed integer codes with RGB triples in `mesh.support` order on each face.
Multiply them by `mesh.header.step`. Each entry in `support` is a row-major
texel index into the model's original square grid.

### A worker for existing textured overviews

The optional [overview encoder](../src/meshsplat/overview.py) converts an
MVM1 or MVM2 mesh with 4×4 face charts. This is a specific diffuse profile
of MSP1. It retains the source integer grid, vertex and face ordering and
reconstructs the reachable RGB8 chart samples. It fits the shared constant
vertex colors to corner samples, then codes the remaining per-face colors.
This conversion does not add photographic evidence or change geometry.

```python
from pathlib import Path
import json
from meshsplat.overview import encode_overview

desc = encode_overview("overview.mvm", "overview.msp")
Path("overview.json").write_text(json.dumps(desc), encoding="utf-8")
```

Host the three `progressive*.mjs` modules alongside each other. Start
[`progressive-worker.mjs`](../web/progressive-worker.mjs) as a module worker.
Send `{type: "start", desc, lod, url}` with the trusted descriptor, the
original overview's counts and SHA-256 in `lod`, and an absolute same-origin
URL. The worker requests the base, then streams the remaining packet ranges.
It also accepts servers that return the complete body to the first request.
Each range is verified against the descriptor before decoding.

- On a `page` event, use `page.group` to identify a GPU page. Base messages
  include expanded unsigned-short positions and UVs. World positions are
  `min + extent * xyz / 65535` per axis. Divide the UV coordinates by four
  times the corresponding texture dimension. Upload the RGBA8 pixels in
  top-to-bottom order with sRGB color, bilinear filtering and no mipmaps.
- Return one `{type: "credit"}` after each upload. The worker allows six
  outstanding pages. A renderer can therefore spread uploads across frames
  without queuing an entire model. Later passes replace pixel data only.
- Publish the mesh when `base` arrives. `done` means all precision passes
  are committed. Handle `error` or worker startup failure by retaining a
  verified preview or loading the source mesh. Terminate the worker on
  cancellation, failure and completion.

An MSP1 overview can be larger than its WebP-compressed source. Compare
first usable bytes and total bytes independently when choosing a format.

## Binary layout

All fixed fields use little-endian byte order, with no padding.

| Section | Contents |
| --- | --- |
| Header, 76 bytes | Magic `MSP1`, nine uint32 values (vertices, faces, terms, R, faces per block, refinement bits, coarse count, fine count, base payload length), float64 step and background RGB, uint32 CRC32 |
| Directory | One pair of uint32 values per packet, block index and compressed byte length, in transmission order |
| Base payload | Two uint32 section lengths for positions and connectivity, then those sections and the remaining coefficient bytes. Each section uses zlib over byte planes. Connectivity starts with a separate predictor byte, 0 for raw or 1 for differences. Positions are float64 triples, indices are uint32 triples and coefficients are int16 RGB in vertex and basis order. |
| Coarse packets | One zlib stream per block over byte planes of int16 RGB, in face and row-major supported texel order |
| Fine packets | Zigzag signed values to unsigned integers. Store one plane per bit from least to most significant, first sample in the high bit of each byte. Pad each plane with zero low bits and compress all its planes together with zlib. |

CRC32 covers the header preceding the CRC, directory and base payload.
Each zlib stream has its own checksum and exact decoded size. Counts,
unique block IDs within each pass, packet sizes, padding, stream endings
and total length are validated. These checks detect accidental corruption.
Use transport authentication when the source is untrusted.

## Benchmark

```sh
python examples/benchmark_progressive.py --out runs/comparison --all
```

The script refits the demo nine times, reserving a different camera on
each run. It compares three packet orders with identical geometry, fitted
parameters and compressed packet contents within each split. The 192×144
images include background pixels. Each score below is an arithmetic mean
of the nine held-out RGB PSNR values in dB. Budgets include the entire base
plus the indicated fraction of the remaining bytes. Consumed bytes can
differ slightly because the last packet must fit. The settings were explored
on this synthetic scene, so these numbers describe the example only.

| Budget | Mean bytes read, training order | Face order | Texel error | Training image error |
| --- | ---: | ---: | ---: | ---: |
| Base | 16,986 | 23.65 | 23.65 | 23.65 |
| Base + 25% | 38,976 | 25.51 | 26.70 | 27.67 |
| All coarse | 56,049 | 28.56 | 28.56 | 28.56 |
| Base + 50% | 60,726 | 28.56 | 28.57 | 28.57 |
| Base + 75% | 82,827 | 28.59 | 28.60 | 28.60 |
| Full | 105,439 | 28.61 | 28.61 | 28.61 |

The input NPZ averaged 504,834 bytes and 28.61 dB. The largest absolute
channel difference from a full-precision render across all nine views was
0.000634. Full decoded images were identical across packet orders. The base
uses the joint fit's vertex terms. A separately refitted vertex-only model
can give a different score.

### What progression costs

NPZ preserves floating-point appearance. To isolate the cost of progressive
access, the script also estimates a single-payload size at **identical color
precision**. Keep the header and compressed base, remove the directory and
compress all supported int16 corrections together in byte planes with zlib.
The script checks the quantized samples against the full decoder. This
comparison averaged 93,597 bytes. The progressive version cost 12.65% more
in exchange for early rendering and incremental refinement. The single
payload is a size estimate without its own file reader.

Use `--block` to compare packet sizes. Larger groups amortize directory
entries and zlib headers. Smaller groups let the scheduler prioritize a
small region and leave fewer bytes unused near a budget boundary. Compare
the recorded `consumed` values alongside PSNR when changing the block size.

Omit `--all` to reserve just the last camera. Supply `--scene` and `--mesh`
together for a custom calibrated scene with a fixed OBJ. The script uses
a black background for custom scenes and evaluates valid pixels including
uncovered ones. It saves per-fold byte counts, scores and peak RGB errors
in `metrics.json`. Keep the benchmark directory private for private inputs.
