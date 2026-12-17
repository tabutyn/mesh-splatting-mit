# Progressive delivery

The viewer can display a small preview while downloading the full base.
The full base can be an [MVM1 or MVM2](baking.md#compact-browser-delivery)
object or an [MVM3](hierarchy.md) object with optional parent dependencies.
After that, request only visible [MVD1](lod.md) patches and, separately,
the [photo tiles](photos.md) that improve their appearance.

## One transfer for the base

The encoder returns a `stream` member with `format` set to `MVS1`, the
complete base SHA-256 and an ordered `segments` array. Each segment has a
positive `bytes` length and a lowercase hexadecimal `sha256`. To index an
existing base without changing its bytes, run the following code.

```python
from meshsplat.webmesh import stream_index

transfer = stream_index("scene.mvm")
print(transfer["sha256"], len(transfer["segments"]))
```

Publish this descriptor through the same trusted channel as the base
digest and size. A digest supplied by the file it authenticates is
insufficient. Check that the descriptor identifies the expected base and
the segment lengths sum to the complete byte count. Read one response in
order and cut it at these boundaries, independently of HTTP packet sizes.

Authenticate the **entire descriptor**, including the ordered segment list.
The browser checks each segment's length and SHA-256. It uses the top-level
`sha256` as the publisher's identity for the complete file when matching
the detail manifest. It does not compute a second SHA-256 over the complete
download. An application with only a trusted whole-file digest must
authenticate the file separately or obtain the matching trusted descriptor.
Publish the result of `stream_index` atomically with the base it describes.

1. The first segment covers the eight-byte prefix and JSON header. Verify
   its hash before parsing the sizes. Check page dimensions, cumulative
   counts, total bytes and device limits before allocating.
2. For MVM3, authenticate the second segment's block directory and decode
   each block as it arrives. A dependent stream requires the verified
   parent basis. See [the hierarchy example](hierarchy.md#decode-and-morph).
   For MVM1 and MVM2 the second segment is one gzip member. Verify its hash, inflate with a
   strict output limit of `6 * vertices + 12 * triangles` bytes, and check
   the index range. For MVM2, reverse the [block predictor](baking.md#mvm2-byte-layout)
   before checking indices. Later image segments can still be in transit.
3. Each remaining segment covers one WebP or compact AVIF page. Verify its hash and
   dimensions, upload the texture and release its decoded pixels.
4. Require exact end of stream. On cancellation, a hash error or unexpected
   EOF, release all incomplete resources. Keep the previous mesh visible
   until the replacement is ready.

The descriptor is optional. Legacy readers can continue to authenticate
the entire object before decoding. Do not HTTP-compress binary bundles
whose byte offsets are used for range requests.

## Stop after one patch level

Keep the base and a trusted copy of its MVD1 manifest locally. Supply the
HTTPS directory containing the geometry and photo bundles. The example
below chooses the first tile with two available refinements. A viewer
would choose by camera distance, projected edge size and available memory.

```python
from meshsplat.stream import HttpsRanges, StreamReader

with HttpsRanges("https://example.org/scene/detail/") as fetch:
    reader = StreamReader("scene.mvm", "manifest.json", fetch, cache_bytes=8 << 20)
    tile = next(t["id"] for t in reader.tiles if len(t["levels"]) == 2)
    levels = reader.refinements(tile)
    first, parent = next(levels)
    print(first, len(parent.faces), reader.received_bytes)
    # Stop here by calling levels.close(), or continue from this exact parent.
    second, child = next(levels)
    print(second, len(child.faces), reader.received_bytes)
    levels.close()
    image = reader.texture(tile, second)
    if image is not None:
        print(image.size)
        image.close()
```

Advancing the iterator is what fetches the next geometry range. If a
later request fails, a previously returned patch remains usable. A base-only
tile yields level zero. A skipped image level may reuse a cached lower
resolution. Geometry decoding never requests a texture implicitly.

## Combine neighboring requests

For several visible patches, sort the camera's working set by distance
and choose a batch that fits the compressed cache. The reader groups
adjacent ranges in storage order. Request the first level before the
second so a change of camera can cancel the more expensive work.

```python
def visible_batch(reader, visible_ids, still_visible):
    ids = list(visible_ids)
    reader.prefetch_geometry(ids, level=1)
    parents = {}
    for i in ids:
        if reader.tiles[i]["levels"]:
            parents[i] = reader.refinements(i)
            yield i, next(parents[i])
    near = [i for i in parents if still_visible(i) and len(reader.tiles[i]["levels"]) == 2]
    reader.prefetch_geometry(near, level=2)
    for i in near:
        yield i, next(parents[i])
```

Prefetch only retrieves compressed geometry. It skips resident records
and duplicates. Every requested record in a response must pass its own
hash check before any of those records enter the cache. The default
maximum request size is 256 KiB. By default no bytes between disjoint
ranges are transferred. For a high-latency connection, try `gap=1024`
to combine ranges separated by at most 1 KiB. The returned byte count
includes gaps, which are discarded. A batch larger than `cache_bytes`
or a single missing record larger than `max_bytes` fails before any
network activity. Keep batches small enough for the decoded parents too.

`HttpsRanges` expects a single directory selected by the caller and plain
bundle filenames. It requires an exact HTTP 206 response with matching
`Content-Range` and identity encoding, rejects redirects and closes partial
responses. The reader checks each compressed range against its manifest
SHA-256. The hash does not protect against an untrusted manifest. A custom
transport must implement `fetch(filename, offset, length, bundle_bytes)`
and return a `bytes` object with exactly the requested length.

The cache holds compressed bytes only and evicts least recently used
ranges. Set `cache_bytes=0` to disable retention. Use `resident_bytes`,
`requests`, `cache_hits` and `received_bytes` to inspect the transfer.
Budget separately for the base, live patches, staging buffers, Python
objects, decoded image data and GPU resources. The reference reader is
synchronous. Use one connection per worker. For offline verification,
run `meshsplat-lod verify` and `meshsplat-photos verify` on a complete
local package.

## Browser worker

Serve [web/stream.mjs](../web/stream.mjs),
[the range and photo decoder](../web/detail-stream.mjs),
[its geometry decoder](../web/multiview-refinement-codec.mjs) and
[the patch data module](../web/multiview-gpu-data.mjs) in the same
directory. The decoder imports the data module in either rendering mode.
Use a module worker in a secure context
with Web Crypto, Streams and `DecompressionStream`. No renderer is required.
The example consumes a trusted MVS1 descriptor from the encoder and a
trusted `{bytes, sha256}` descriptor for the exact manifest file. In this
example `uploadPage` decodes into a temporary set of textures. The caller
publishes that set only after `load` succeeds and releases it on any error.

```js
import {readBase, readIndex, openDetail, httpsRanges} from "./web/stream.mjs";

export async function load(baseUrl, transfer, indexUrl, descriptor, uploadPage, signal) {
  const response = await fetch(baseUrl, {signal});
  if (!response.ok) throw new Error("Base download failed");
  let header, source;
  for await (const item of readBase(response.body, transfer, {signal})) {
    if (item.type === "header") header = item.header;
    if (item.type === "geometry") source = item.source;
    if (item.type === "page") await uploadPage(item.page, item.bytes, header.pages[item.page]);
  }
  const listing = await fetch(indexUrl, {signal});
  if (!listing.ok) throw new Error("Index download failed");
  const index = await readIndex(listing.body, descriptor, {signal});
  const client = openDetail(header, source, transfer, index, httpsRanges(indexUrl));
  return {header, source, index, client};
}

export async function refine(client, id, display, stillNear, signal) {
  for await (const patch of client.refinements(id, {signal})) {
    await display(patch);
    if (!stillNear(id)) break;
  }
}
```

Keep the original `header` and indexed `source` buffer together in the same
worker. Treat the buffer and manifest as read-only. `openDetail` checks
that they refer to a completed transfer. A cloned or transferred buffer
loses this association. The geometry can be staged as soon as it arrives,
but a failed final page or unexpected trailing byte invalidates the load.
The first iteration requests only the compressed parent.
Advancing the same iterator uses the cached topology and downloads the
child. Base-only tiles yield no changes. A failed refinement leaves the
last successfully displayed patch usable. Request a photo separately using
`await client.photo(id, level, signal)`. It returns the highest available
image at or below that level, or `null`. Check decoded image dimensions
before uploading. The browser reader checks the static WebP container and
coded frame dimensions. Image decoding can still fail. The application
owns caching, eviction and disposal of staged and published GPU resources.

* `parents` identifies the page-local triangles replaced by this patch.
  Hide exactly those faces when displaying the patch, and restore them
  on eviction.
* `position` is a nonindexed Float32 corner buffer. Apply the base
  transform `min + position * extent` per component.
* `uv` is a Uint16 base-page corner buffer normalized by 65,535.
  `detailUv` and `fallbackUv` are quarter-texel integers. Divide their
  components by four times the corresponding image dimensions. Use a
  top-left origin. When image layouts match, both levels share `detailUv`.

### Stream fine detail

Start with a [photo-augmented MVD1 package](photos.md). Use a Pillow build
with AVIF support for the encoder and Python photo reader.

```sh
python -m pip install -e ".[stream]"
meshsplat-detail-stream runs/scene.mvm runs/stream/manifest.json --out runs/packed --workers 4 --min-psnr 36
meshsplat-lod verify runs/scene.mvm runs/packed/manifest.json
meshsplat-photos verify runs/packed/manifest.json
```

Add `--search-speeds 6 4 3 2` to the packing command to spend more
offline time reducing fine photos. Each trial starts from the original
WebP source and decodes both AVIF bands. A replacement must reduce
the total bytes and meet or exceed both the first accepted encode's
overall PSNR and its first-percentile chart score. The test covers
live taps including the bilinear diagonal apron. It skips unused cells.
The first band stays independently verifiable.

Publish the packed manifest and its bundles together. Update the trusted
manifest size and digest. Build any [MVD2 edits](edits.md) against this
final manifest because the parent digest changes. The packer places the
original, independently hashed L1 and L2 geometry members next to one
another when they fit. Tile order, geometry codes, positions and face IDs
are preserved. A request for L1 alone still reads only L1.

For each unique photo the encoder tries two independent AVIF images of
complete chart rows. It strips the repeated one-pixel gutters, measures
RGB PSNR on reachable chart taps, and keeps the original WebP if either
quality or size savings would be insufficient. The comparison uses the
decoded input WebP, so this is a lossy optimization. The CLI reports
photo payload bytes before and after, excluding geometry and metadata.
The optional overview setting `encode_overview(..., color_step=4)` separately
quantizes color corrections in units of four 8-bit code values. The default
step is one. Neither setting changes geometric precision.

Use a module worker with the client from the example above. Serve strict
HTTP 206 responses using identity encoding. `streamTile` needs the streaming
`open` method on `httpsRanges` or an equivalent function returning a
`ReadableStream<Uint8Array>`. The callbacks may be asynchronous. Here
`publishGeometry`, `publishPhoto` and `decodeWebP` are application hooks.

```js
import {decodeBands} from "./web/detail-stream.mjs";

const cache = new Map();
async function streamNear(client, id, signal, publishGeometry, publishPhoto, decodeWebP) {
  await client.streamTile(id, {
    level: 2, signal, gpu: true, gpuCompact: true,
    onLevel: patch => publishGeometry(id, patch),
    async onPhoto({level, bytes, layout, prefix}) {
      const image = layout.codec === "avif-rows-v1"
        ? (await decodeBands(bytes, layout, {prefix, cache})).pixels
        : await decodeWebP(bytes, layout);
      signal.throwIfAborted();
      await publishPhoto(id, level, image, prefix);
    }
  });
}
```

Each geometry callback receives a complete verified patch before decoding
the next level. The optional photo callback requests only the best chart
at or below the requested level. For AVIF it receives the authenticated
first band, then the authenticated full record from the same HTTP response.
The first image uses zero alpha for missing charts. Keep the parent texture
visible there until the replacement is ready. WebP produces one callback.
If AVIF decoding is unavailable, keep the last verified texture. Retain the
last good geometry on errors and cancel stale requests with an AbortSignal.
The lower-level `readDetailRange` supports grouped requests across tiles.
Cap in-flight work and GPU uploads per frame separately from network reads.

### Smooth level changes

Pass `{morph: true}` to `client.refinements` to reconstruct a child's
starting shape as it decodes. Each new vertex starts at the midpoint of
its parent edge. The measured displacement moves that vertex to the
decoded position. Existing corners and the unsplit patch boundary stay
fixed. This works independently for each spatial patch. No motion vectors
or additional index ranges travel over the network.

Keep a [transition clock](../web/multiview-transition.mjs) per patch on
the render thread. Keep the decoded intermediate level until the finer
one has finished retiring. A near request may become a far request
before decoding completes.

```js
import {MeshTransition} from "./web/multiview-transition.mjs";

const clock = new MeshTransition(210); // milliseconds per level, or 0 for reduced motion
const children = [];
async function fetchPatch(client, id, signal) {
  for await (const child of client.refinements(id, {signal, morph: true})) {
    children[child.level - 1] = child;
  }
}

function frame(requested, elapsedMs, drawBase, drawChild) {
  const {level, amount} = clock.advance(requested, children.length, elapsedMs);
  if (level === 0) drawBase();
  else drawChild(children[level - 1], amount);
  while (children.length > Math.max(requested, level)) children.pop();
}
```

In a renderer, cancel stale fetches and release the buffers of removed
children. Draw exactly one representation of the patch. When a child
owns the patch, exclude its `parents` from the base page. Use the same
transition amount to blend the previous photo chart and the new one
in linear light. Keep the parent image if the new image is still loading.
For a level overlay, blend the two level colors with this amount too.

Bind `parentDelta` as a **normalized signed 16-bit** three-component
attribute and `parentScale` as a three-component uniform. The attribute
costs 18 bytes per expanded triangle. The default reader omits both.
Apply this interpolation before the base transform in the vertex shader.

```glsl
vec3 localPosition = position + parentDelta * parentScale * (1.0 - amount);
vec3 worldPosition = baseMin + localPosition * baseExtent;
```

At amount zero, the finer topology coincides with its immediate parent
to within residual rounding and float precision. At one, the original
decoded positions are unchanged. Intermediate frames are animation
states, never new observations. The distinction between measured and
interpolated edges is recorded by [the encoder](lod.md).

### Cancellation and budgets

Pass the same `AbortSignal` to `fetch`, `readBase`, `readIndex` and any
outstanding level and photo requests. Aborting releases a reader even
while it waits for the next packet or the consumer pauses after a yield.
Breaking out of a loop also cancels an unfinished transfer. For a pending
`next()`, abort the signal first. JavaScript queues `return()` behind that
pending call. A custom range transport should respect its signal to stop
the underlying request. The reader stops waiting even when that transport
ignores cancellation.

`readBase` defaults to `maxGeometryBytes = 128 * 1024 * 1024` for each of the
compressed and inflated geometry buffers and `maxPagePixels = 8192 ** 2`
for one image. Change these limits in the options object for the target
device. The maxima are 512 MiB and 16,383² pixels respectively. A compressed
page is limited to 96 MiB and the JSON index to 32 MiB. These limits apply
to individual allocations. Allow room for compressed bytes, native crypto
and inflate buffers, the indexed base, decoded pixels, GPU uploads and
renderer data at the same time. A single 4096² RGBA8 texture takes 64 MiB
before mipmaps. Bound the number of live refinement iterators since each
can retain its own parent topology while paused.

Opening the detail client validates tile counts per page and checks
metadata for bundle ranges, aliases, geometry levels and atlas layouts.
It fetches no patches. The requested levels are authenticated and checked
for topology, displacement counts, inverted triangles and consistency with
the tile's bounds. These local checks cannot establish the exact global
face assignment without downloading all ranges. Run the offline geometry
and photo verification commands before publishing.

For cross-origin requests expose the `Content-Range` response header
and allow byte ranges. The HTTPS helper rejects redirects and non-206
responses. Pass an alternative asynchronous range reader with signature
`(filename, offset, size, bundleBytes, signal) => Promise<Uint8Array>`
for another transport. Running the test suite with Node 22+ installed
checks the JavaScript output against geometry generated by Python.
