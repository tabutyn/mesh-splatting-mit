# Inspect your own progressive mesh

The [example viewer](../examples/inspect.mjs) runs locally. It uses
the package's authenticated MVM reader, byte-range MVD1 decoder, WebGL2
triangle drawing and optional MVL1 light field. It includes a small
loopback server for inspecting a finished export during development.

## Start with the generated example

From the repository root, install the project and its multiview and CPU
extras. The project needs Python 3.10 or newer. The viewer uses a local
copy of Three.js r180. Use your own build, or install it with npm.

```sh
python -m pip install -e ".[multiview,cpu]"
npm install --prefix build/inspector --ignore-scripts --no-save --package-lock=false three@0.180.0
```

Run the [two-level demo commands](lod.md#try-both-levels-without-a-dataset)
inside a fresh `runs` directory. Return to the repository root to
launch the inspector with the original texture.

```sh
python examples/inspect_mesh.py runs/scene.mvm runs/stream/manifest.json --three build/inspector/node_modules/three/build
```

Open the printed loopback URL in a WebGL2 browser. Stop the local server
with Ctrl+C. The generated scene exercises both geometry transitions.
It is useful for checking the controls and data flow. Use a real survey
with calibrated camera poses to assess photometric accuracy.

## Use another export

Pass a textured `.mvm`, its MVD1 manifest, and the directory containing
`three.module.js` and `three.core.js`. Both `meshsplat-lod encode` and
`meshsplat-photos pack` write usable manifests. Keep the corresponding
`.bin` bundles next to the selected manifest. Use the packed version for
finer photographs. The experimental `--light` path requires its adjacent
`.mvl.json` descriptor. Leave it off for photographic comparisons.

The server binds to 127.0.0.1, chooses a free port by default and prints
a fresh URL for each session. It serves the chosen package, local viewer
and renderer files. It does not list the working directory or load any
third-party assets over the network. Use trusted local inputs. The
integrity checks bind the files to one another. They cannot establish
the provenance of a package you received from someone else.

## Inspect a topology package

After [encoding MVD2 edits](edits.md), add their index to the command.

```sh
python examples/inspect_mesh.py runs/scene.mvm runs/stream/manifest.json --edits runs/edits/manifest.json --three build/inspector/node_modules/three/build
```

For a [paged directory](edits.md#stream-the-directory-by-tile), pass
`--edits runs/web-edits/index.json`. The inspector fetches the relevant
directory page when its tile reaches L2. Nearby tiles can reuse that page.

Zoom to L2 and use **Topology detail** to expose a prefix of the edits.
At zero the original L2 is visible. At 100% the inspector requests all
available coarse draws and their optional precision ranges. Scrubbing
backwards reuses the resident draws. Leaving L2 releases them. The panel
shows resident ranges and cumulative bytes including the edit index.
**Edit coverage** shows geometry-only edits in cyan and edits with sampled
color in green. Pink marks opening triangles during their collapse. Unedited
faces retain their original appearance. The wireframe and displaced-vertex controls also
apply to edits. This development tool can request every nearby edit.
Set explicit byte and residency limits when integrating a production viewer.

## Read the view

- Drag to orbit. Pinch or scroll to approach or retreat. With keyboard
  focus on the mesh, use the arrow keys to orbit and + or − to zoom.
  **Fit** or the Home key restores the initial viewpoint.
  Camera distance and projected edge size determine
  which patches the viewer requests.
- **Wireframe** shows filled triangles with an antialiased edge overlay.
  **Displaced vertices** marks splits with nonzero encoded offsets.
  A split can still be necessary to connect two displaced neighbors.
- **Color by LOD** uses blue for the base, green for the first refinement
  and amber for the second. Counts show submitted triangles. The GPU
  omits redundant planar splits where permitted.
- **Triangle area** colors faces by their projected area in render
  pixels. Red shows one square pixel or less, amber marks four, green
  marks sixteen, and blue shows 256 or more. Use it to spot dense
  triangles even where antialiased wire lines have faded away.
- **LOD position** limits the target without fetching a second copy of
  a resident patch. Stop at 0 to see the base, 1 to see the first level,
  or 1.5 to see the second level halfway through its displacement.
  For a [dependent base](hierarchy.md), pass
  `--parent runs/parent.mvm --links runs/ancestry.bin` to the inspector.
  The slider then extends down to −1 for overview geometry. The inspector
  keeps the child texture during this morph so you can isolate movement.
  Return to 2 for automatic selection. A distant or unmeasured patch
  can remain coarse at any setting. The slider controls geometry. Both
  child levels use the best photo selected for the current camera, even
  while the other level's geometry is visible. If a fine photo fails,
  the viewer can still refine the geometry and use a coarser photo.
- **Original texture** bypasses lighting. **Shadow reduced** applies the
  estimated inverse gain. **Directional sun** lights that surface from
  an adjustable direction, with an estimated correction for light already
  in the photo. **Reset sun** returns to the profile's angles.

This is a small inspection example. It decodes the base and nearby
patches on the browser thread and limits active transfers to two. Tiles
keep their compressed geometry until they leave the active set. As the
camera retreats, they release unused fine GPU buffers after the reverse
transition. Reversing a photo fade reuses the same image. Allow extra
memory during transfers, transitions and texture uploads. For large
scenes, move decoding to a [worker](streaming.md#browser-worker), add
frustum culling, budget retained maps and pending uploads separately,
and start with a preview. The example does not apply optional visibility
masks. See [coverage handling](occlusion.md) for integrating those.

## Run the optional browser checks

Use the **generated demo** from the first section. Generate the additional
test fixture with `meshsplat-relight runs/scene.mvm --out runs/scene.mvl`.
The controls test expects that scene's views and level
changes. Keep private exports out of this test. From the repository root,
install the test extra and the locked browser dependencies. Set
`MESHSPLAT_CHROME` to your installed Chromium executable.

```sh
python -m pip install -e ".[test]"
npm ci --prefix tests/browser --ignore-scripts --no-audit --no-fund
export MESHSPLAT_CHROME=/path/to/chromium
export MESHSPLAT_THREE="$PWD/tests/browser/node_modules/three/build"
export MESHSPLAT_DEMO="$PWD/runs"
python -m pytest -q -s tests/test_inspector.py tests/test_gpu_mesh.py
```

In PowerShell, set the three variables with `$env:MESHSPLAT_CHROME`,
`$env:MESHSPLAT_THREE` and `$env:MESHSPLAT_DEMO` before running pytest.
