# Relight a mesh in a WebGL2 viewer

Use the [lighting estimator](illumination.md) to write an MVL1 file and
its JSON descriptor. Each vertex contributes four bytes before compression.
The first two store an octahedral normal. The others describe the inverse
lighting gain and visible sky. The file changes neither the photo atlas
nor the topology. An independently simplified preview needs its own field.

This example targets the same Three.js materials and expanded base pages
as the [progressive mesh example](gpu-mesh.md). Supply the modules under
`web/` from the source checkout. The renderer needs WebGL2, Web Crypto and
`DecompressionStream("gzip")`. Use HTTPS or localhost.

## Load the optional field

Bind the descriptor to the verified mesh in the host's trusted manifest.
The descriptor contains `url`, `bytes`, `sha256`, `baseSha256`, `vertices`
and `profile`. An untrusted descriptor downloaded with a file cannot
establish the file's authenticity. The following function accepts an
absolute descriptor URL and a verified base record with its digest
and vertex count.

```js
import {fetchLightField, lightPage} from "./web/multiview-light-field.mjs";
import {createLighting, installLighting, lightProfile} from "./web/multiview-lighting.mjs";
import {installBaseWire} from "./web/multiview-gpu.mjs";

async function loadField(descriptorURL, spec, base, signal) {
  const url = new URL(spec.url, descriptorURL);
  const profile = lightProfile(spec.profile);
  const fields = await fetchLightField(url, spec, base, {signal});
  return {fields, profile};
}
```

Start that request alongside the base mesh. Bound how long a completed
mesh waits for lighting. Use an `AbortController` to cancel a late request.
If optional validation, decoding or texture allocation fails, keep the
ordinary textured mesh and release any partially created light textures.

`lightPage` reads a DataView of the **decoded** geometry. It expects six
bytes per quantized XYZ followed by three little-endian uint32 indices
per face. Build the field textures before transferring that buffer to a
worker. The page order, vertex order and triangle order must exactly
match the encoded base. In this example `group.children` contains only
the base pages and each page material is a textured `MeshBasicMaterial`.

```js
function prepareLighting(THREE, renderer, group, base, decoded, layouts, data, style) {
  let first = 0;
  for (const [i, page] of group.children.entries()) {
    const layout = layouts[i];
    page.userData.mvdLayout = layout;
    page.userData.lightField = lightPage(
      THREE, data.fields, decoded, base.vertices, first, layout.triangles
    );
    first += layout.triangles;
  }
  const rig = createLighting(THREE, renderer, group, data.profile, {
    shadowSize: 2048, chromaRecovery: 0, settings: {mode: "relit"},
  });
  for (const page of group.children) {
    const material = page.material;
    material.onBeforeCompile = shader => {
      shader.fragmentShader = shader.fragmentShader.replace(
        "#include <map_fragment>",
        "#include <map_fragment>\n// MVD_FRAGMENT_BEFORE_TINT"
      );
    };
    installLighting(material, rig, page, "base");
    installBaseWire(material, style);
  }
  rig.setVisible(group.visible);
  return rig;
}
```

The page positions are normalized to a unit box. Set `group.scale` to the
three metric extents before calling `createLighting`. Light directions
stay in that metric frame even if a parent transform moves the entire
model. North is negative Z, east is positive X and up is positive Y.
Azimuth increases clockwise from north. Elevation is above the horizon.

When composing existing material hooks, leave the literal
`// MVD_FRAGMENT_BEFORE_TINT` **after** blending linear photo colors
and **before** any debug tint. Keep Three's `#include <project_vertex>`
in the base vertex shader. Hook installation order matters. A pulled
patch returned by `createGpuPatch` already has both insertion points.
Call `installLighting(part.mesh.material, rig, page, "gpu")` on each patch
before its first render. An expanded CPU child uses `"attribute"` and an
extra `mvlChartUv` attribute containing its original normalized uint16 base
UVs, independent of the current photo map. All levels borrow the base
page's light texture.

## Change the sun and inspect the result

```js
rig.set({mode: "original"});
rig.set({mode: "neutral", strength: 1});
rig.set({mode: "relit", azimuth: 240, elevation: 25, power: 1.2});
rig.set({azimuth: null, elevation: null, power: 1});
console.log(rig.snapshot());
```

The three example modes show the unmodified texture, estimated relative
surface color, and the surface under a directional light. Strength ranges
from 0 to 1 and power from 0 to 2. An angle of `null` selects the fitted
angle. Manual azimuth spans 0–360° and elevation spans 2–90°. A descriptor
marked `profileSource: "fallback"` uses an assumed lighting environment.

At the fitted sun, the shader retains half of the photographed brightness
residual and the observed color relationship. Its weight falls smoothly
to zero at 45° from that direction. The reference irradiance is evaluated
at unit power, so increasing power cannot darken an illuminated point.
The result remains an estimate. Wet highlights, deep shade and color from
nearby trees often persist.

If blending registered views has dulled the colors, `chromaRecovery`
optionally scales the distance from neutral gray in linear RGB. The
default is zero. Values up to 0.05 are accepted. For example, 0.04
adds up to 4% to that distance in directional mode, before highlight
rolloff. The adjustment preserves linear luminance and tapers near
black, white and saturated colors. Check it against several flights
before choosing a value. It cannot restore spatial detail.

The rig draws an orthographic depth map from the stable base. It borrows
the position buffers and ignores the dynamic page index. This avoids
holes as children replace their parents. Fine ridges can receive shade
but cannot cast new silhouettes from the streamed detail alone.
Direction changes are coalesced. While the new depth map is pending,
directional shading follows the updated sun without sampling an old
shadow. A replacement map fades in over 140 ms by default. Set
`shadowFadeMs: 0` for a discontinuous update. Reduced motion disables
the fade. If a framebuffer is incomplete the rig retries at half the
size down to 256 pixels, then leaves cast shadows off. Inspect
`shadowReady`, `shadowError`, `shadowDraws`, `shadowRetries` and
`shadowBytes` in `snapshot()`. The byte count covers the requested
depth and color storage and excludes driver overhead.

Call `rig.setVisible(false)` when hiding a model. When retiring it,
dispose all patches, call `rig.dispose()`, and dispose each
`page.userData.lightField` and owned atlas once. Removing the group from
its parent also disposes the rig. Dispose any material that still points
at its uniforms.

## Validate against photographs

Register the comparison with the original camera intrinsics, pose,
crop and aspect ratio. Display the same image rectangle from the
photograph and renderer. Changing a CSS crop or a divider should leave
projection and LOD selection alone. Let streaming and all map fades
finish before capturing a result. Compare all three modes at the same
camera, detail budget and exposure, then rotate the sun. A fixed dark
patch can be a dark material or an uncorrected baked shadow.

Score brightness and chromaticity separately on pixels with consistent
stereo depth. Report silhouettes, newly opened holes and unsupported
pixels separately. Moving water, reflections and vegetation can change
between captures. A low image error at the fitted sun does not by itself
validate the appearance under a different sun. See the
[coverage pass](occlusion.md#optional-fallback-for-uncovered-pixels) for handling
disputed surfaces at a silhouette.
