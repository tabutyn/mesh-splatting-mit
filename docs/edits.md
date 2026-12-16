# Experimental progressive topology over measured L2

An MVD2 package adds local, reversible geometry changes to an existing
[MVD1 mesh](lod.md). The base mesh, geometry levels and photo tiles stay
byte-for-byte unchanged. Clients without the optional package can keep
using the existing hierarchy. All geometry is opaque. No location names,
vegetation models, height maps or light removal are required.

## Author a pilot

Start from calibrated, undistorted pinhole photographs, named stereo
depth maps, a textured MVM and its **final** MVD1 manifest. Use the index
from photo packing if you have one. Even a formatting change to that
index changes the parent hash. Run the following commands from a source
checkout with the multiview dependencies installed.

```sh
meshsplat-lod enhance runs/scene.mvm runs/stream/manifest.json data/scene runs/depths --out runs/edits --tile 0 --max-views 12 --max-samples 24000 --fit-surface
meshsplat-lod verify runs/scene.mvm runs/stream/manifest.json --edits runs/edits/manifest.json
python -m meshsplat.edit_benchmark runs/scene.mvm runs/stream/manifest.json runs/edits/manifest.json
```

Choose a tile with two levels. Repeat `--tile` to sample more, or omit
it to process all L2 tiles. Use a new output directory for each experiment.
The command prints a `topology` descriptor with the index size and SHA-256.
Point its URL at the deployed manifest and keep the bundles beside it.
The [local inspector](inspector.md#inspect-a-topology-package) can read
the package directly.

### Stream the directory by tile

For a large scene, build a browser directory after checking the original
manifest with `meshsplat-lod verify`. This step leaves every geometry and
precision byte unchanged.

```sh
python -m meshsplat.edit_index runs/edits/manifest.json --out runs/web-edits
```

The command prints the descriptor for `index.json`. Serve that file,
`edit-pages.bin` and the copied edit bundles side by side. Support HTTP
byte ranges with identity encoding on the binary files. Omitting `--out`
adds the two directory files beside the originals and refuses to overwrite
an existing directory file. Keep `manifest.json` for the Python reader,
validation and benchmarks.

The small root binds the base, parent, bundle lengths and digests. A bitmap
marks active tile IDs, so a missing tile costs no further reads. The page
table gives each contiguous range in `edit-pages.bin` its own SHA-256.
Every row in the page retains its parent digest, canonical face count,
error bounds, batch counts and per-range digests. The reader reconstructs
offsets by walking the checked lengths from the page's starting byte in
the concatenated bundles. No earlier page is required.

The default groups up to 16 active tile rows per page, splitting earlier
at 32 KiB between rows. A single large row stays intact. Choose
`--rows-per-page 2` for a sparse pilot where the camera reaches only one
or two edited patches. The allowed range is 1 to 64. Count the root,
all requested page ranges, geometry and precision when comparing transfer
budgets. The [benchmark](edit-benchmark.md) reports the original JSON
index separately. Substitute the root and requested page sizes for that
index when evaluating the paged version.

Use the scale and offset from the original bake when mesh coordinates
differ from the camera solve. The default final step is 0.002 mesh units.
Choose `--precision` from the accuracy of the observations. A fine grid
cannot restore details absent in all photos. Use `--photo-root` for matching
calibrated photographs at a different resolution. `--pitch` sets the
sampling scale. `--max-background` limits the search behind verified
openings. The default is ten sampling pitches.

### Evaluate on unused cameras

Reserve camera names before the sweep. For example, use a JSON list of
relative image names for each file.

```sh
meshsplat-depth data/scene --out runs/training --reference-file references.json --exclude-file held-out.json --max-side 1024 --planes 256 --supports 4 --backend cuda
```

The optional reference list restricts which depth maps are produced.
An exclusion applies to both references and stereo partners. With existing
depths, pass repeated `--exclude` image names to `enhance`. This also
discards dependent depth priors. A photograph outside the holdout may still
provide a photometric comparison without its discarded depth. An existing
base may already incorporate held-out information. In that case the test
measures the incremental edits only.

Compare fixed camera paths before and after decoding. Report the same
supported rays, missing hits, depth error, foreground contours, false
openings and nearby transfer bytes. A projected depth discontinuity is a
proxy for a silhouette. Use independent masks for a true silhouette score.
Inspect oblique close-ups for detached sheets and transition artifacts.
Keep separate control areas with walls, fine edges and smooth surfaces.
Reusing the same views while tuning makes these development measurements.
Use another split for a release decision.

## How a patch changes

1. [Local multiview stereo](adaptive-surface.md) samples high-resolution
   photo patches near depth priors. A hypothesis needs at least three
   angularly distinct supporting views. A graph cut regularizes eligible
   openings. A surface observation at the original depth vetoes a cut.
2. Delaunay triangles can connect samples within a measured layer. Interior
   diagonals can flip when the projected quad is convex, the new diagonal
   is shorter, both triangles improve their worst shape, and the same
   cameras support all four points. Edges and centers are tested against
   the reference depth and mask.
3. A small relief change can split a face or its shared interior edge.
   Larger foreground sheets need a contact with retained geometry within
   the sampling uncertainty. Broad shallow changes use local splits or
   surface fitting. Unconnected foreground fragments are rejected.
   A verified rear layer is encoded before its opening. Carving is limited
   to the measured footprint and up to two adjacent edges through confirmed
   free space. The player can
   expand it behind the old surface, then shrink retiring faces. On retreat
   it must close the opening before releasing that background.
4. `--fit-surface` robustly estimates normal displacements on the remaining
   mesh. The compiler locks patch borders, uncertain edges, other edits and
   seams between streamed groups. A projected-area bound checks the full
   mixture of original, coarse and fine positions, including a reversed
   morph. This local fold check cannot rule out every global self-intersection.
5. `--min-views`, `--min-component` and `--min-confidence` control support.
   Optional `--validation-views N` reprojects proposed surfaces into up to N
   additional cameras and requires a measurable improvement in two or more.
   Without sufficient evidence it keeps the existing surface.

## Streaming and precision

The UTF-8 JSON index binds the base and the exact parent manifest by
SHA-256. Each sparse row binds the tile's canonical L2 face count and
payload digest. Every removal and geometric anchor refers to the original
face order. Decoding another batch never renumbers those faces. Use the
canonical GPU packet for edited tiles. The compact draw can combine parent
faces and has a different index space.

A range has a bundle number, offset, length and SHA-256. Verify the exact
length and digest before decoding. Each [edit packet](edit-codec.md)
is independently bounded to 64 KiB on the wire. A batch replaces complete
parent faces. Only insertion-only draws may be split within a sheet.
Whole-surface correction batches derive unchanged material data and
predict local connectivity. The encoder measures gzip and byte-context
rANS and selects the smaller packet. Force either with `--method` for
experiments.

By default the coarse step is four times the final step. For a signed
final code `q`, store `floor((q+2)/4)` in the coarse packet. An optional
precision range stores `(q+2) mod 4` in XYZ order, four codes per byte,
least significant first. Padding bits are zero. In sparse mode, first
read one low-bit-first mask bit per vertex, padded to a byte. Only marked
vertices have XYZ codes. An omitted vertex keeps four times its coarse
integer on the fine grid. The range carries the fine step. It is attached
to the original packet by its authenticated record and never resends faces
or colors. `--single-pass` stores final codes in the main packet instead.

The browser's `client.openEdits(indexBytes, descriptor, readRange)`
requires an authenticated MVD1 index from `readIndex`. Use the same
range transport signature as MVD1, rooted at the MVD2 directory. Its
async iterator yields whole coarse batches first, then updates with the
same index and `fine: true`. Stop iteration to stop fetching. Apply
precision updates to the existing draw. Never display both copies.
The same call opens a paged directory. Use
`stream.edits(id, {signal, onRow: row => inspect(row.batches)})` to receive
the validated row before the first batch. In paged mode `stream.index.tiles`
stays empty. The iterator retains up to eight parsed pages for nearby
requests in an internal cache. A scheduler managing its
own cache can use `editIndexPage` and `readEditPage` in `web/edit-stream.mjs`.
For renderer integration see [WebGL2 edits](gpu-mesh.md#reversible-mvd2-edits).
For an in-memory CPU comparison use the following.

```python
from meshsplat.lod import Reader
from meshsplat.edit_stream import EditReader

parent = Reader("runs/scene.mvm", "runs/stream/manifest.json")
edits = EditReader(parent, "runs/edits/manifest.json")
before = parent.decode(0)
coarse = edits.decode(0, precision=False)
after = edits.decode(0)
```

The materialized CPU patch preserves indexed geometry and chart ancestry.
Per-vertex sRGB observations and per-face confidence remain on the batches
returned by `edits.batches(0)`. They are applied in the GPU viewer.

## Design references

The [mesh compression survey by Peng, Kim and Kuo](https://mcl.usc.edu/wp-content/uploads/2014/01/200503-Technologies-for-3D-triangular-mesh-compression-a-survey.pdf)
distinguishes connectivity, geometry and progressive coding.
[Progressive simplicial complexes](https://www.hhoppe.com/psc.pdf)
describes changes in topology. [View-dependent progressive meshes](https://hhoppe.com/pvdrpm.pdf)
motivates smooth transitions and reuse of an existing representation.
The packet format and implementation here are independent of these papers'
code. This implementation precomputes alternatives offline and selects them
at runtime. It does not run stereo or unconstrained remeshing in a shader.
