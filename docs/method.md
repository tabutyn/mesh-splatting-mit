# Method and research sources

This is an independent implementation of selected ideas. Its equations,
optimization schedule and file formats differ from the authors' systems.

| Source | Used here | Difference from the paper |
| --- | --- | --- |
| Held et al., [MeshSplatting](https://arxiv.org/abs/2512.06818), CVPR 2026 | Shared vertex positions, differentiable triangle coverage, opaque final mesh | Start with an OBJ or co-visible points. A compact pixel-space kernel replaces learned opacity and soup-to-restricted-Delaunay training. |
| Fang and Zhao, [CF-Splat](https://arxiv.org/abs/2610.22108), Oct 2026 | Fit multi-view colors by regularized linear least squares and preconditioned conjugate gradients | Use sparse observation rows and a diagonal preconditioner. The paper uses triangle-local operations and vertex blocks. |
| Tang et al., [T²-Splat](https://arxiv.org/abs/2611.06974), Nov 2026 | Refine topology before fitting residual RGB grids in barycentric coordinates | Split longest edges by accumulated squared error. Omit collapse, learned topology scheduling, mirror packing and mip filtering. |
| Pan et al., [Beyond Vertex Interpolation](https://arxiv.org/abs/2612.14535), Dec 2026 | Attach an additive correction to the visible surface and optimize it with the vertex appearance | Nearest opaque hit and explicit per-face bilinear grids. The full BVI method uses a multiresolution hash encoder, an MLP and directional residuals. |

## Progressive representation

The [coarse mesh](baking.md#compact-browser-delivery) is quantized once in a
common coordinate frame. [Refinements](lod.md) reconstruct shared interior
edges deterministically, carrying signed normal offsets and sparse face
indices. The following work provides context for the design tradeoffs.

| Research | Design question | Implementation here |
| --- | --- | --- |
| Peng, Kim and Kuo, [Technologies for 3D mesh compression](https://mcl.usc.edu/wp-content/uploads/2014/01/200503-Technologies-for-3D-triangular-mesh-compression-a-survey.pdf), 2005 | Which streams must arrive together for the first usable reconstruction? | [MSP1](progressive.md) separates position, connectivity and appearance coding. Connectivity and positions are complete in the base. Only appearance is progressive here. |
| Kuth et al., [Towards Practical Meshlet Compression](https://arxiv.org/abs/2404.06359) | How much work belongs in the real-time decoder? | Store independent byte ranges. Generate child connectivity from the parent topology on demand. No mesh shaders or optimized triangle strips are required. |
| Zhang et al., [DJM](https://arxiv.org/abs/2606.22880), June 2026 | How does displacement interact with triangle distortion? | Preserve the input base and reject local winding reversals after rounding. This check cannot guarantee global injectivity or prevent all self-intersections. |
| Kim et al., [Transformer-Based Joint Entropy Modeling for Progressive Lossless Triangle-Mesh Compression](https://arxiv.org/abs/2612.09555), December 2026 | What is the cost of progressive access compared with compressing once? | Benchmark independently compressed levels against a complete pre-expanded stream. Select among dense and sparse encodings by their actual compressed size. Quantization is lossy and there is no learned decoder. |

These are related approaches. No results from their benchmarks are
attributed to this implementation. See [the local comparison protocol](lod.md#compare-transfer-and-decoding-costs)
for payload definitions and limits.

## From calibrated views to a mesh

The camera convention is world-to-camera `R X + t`, with x right, y down,
z forward. Pixel centers are `(i+0.5, j+0.5)`. The full [multiview
pipeline](multiview.md) estimates depth from calibrated image patches and
fuses cross-checked observations in a sparse 3D volume.

The lightweight `fit` initializer uses a different sampling strategy for
small experiments. Points visible together are
triangulated in each image plane. Candidate faces receive votes across views.
A local 3D spacing threshold and triangle quality test reject some bridges
and slivers. A directed edge can occur only once. This constrains edge
incidence but cannot guarantee a watertight or intersection-free surface.

When tracks have been stripped, a 3×3 pixel depth buffer picks one point per
cell in each selected training view. This fallback relies on the scene being
locally well sampled. A supplied OBJ bypasses both initializers.

### Radial cameras

The optional `--rectify` path in `inspect`, `fit`, `pack` and `render` reads
the [COLMAP radial camera parameters](https://github.com/colmap/colmap/blob/main/src/colmap/sensor/models/radial.h)
from binary or text models. For each output pinhole pixel center, take the
normalized ray (x, y) and set t = x² + y². Sample the source at the projection
of (x, y) scaled by 1 + k₁t + k₂t², with k₂ = 0 for `SIMPLE_RADIAL`.
The RGB image is resized before bilinear resampling. Masks use nearest
neighbors. Rays outside the input or past a radial fold are excluded even
when `--no-masks` is set. The derivative 1 + 3k₁t + 5k₂t² must remain positive
from the principal point to the ray.

The rectified camera keeps the scaled focal length and principal point.
No raw files change. Renders use this pinhole grid, so compare them with
rectified references. The stereo, fusion, survey and baking commands still
require undistorted inputs. Other distortion models need external rectification.

## Geometry gradients

For a triangle, let H have rows equal to its three homogeneous image points.
For pixel p = [u, v, 1], compute q = p H⁻¹. The sum of q is inverse depth.
Dividing q by its sum gives perspective-correct barycentric weights. Each
component qᵢ is a linear edge function. Its signed pixel distance is qᵢ
divided by the length of the first two entries of column i of H⁻¹.

The nearest edge distance controls a smoothstep coverage kernel. The radius
decreases from 1.8 to 0.45 pixels. Fragments are sorted per pixel and composited
front to back. Color interpolation outside the triangle clamps negative
weights and normalizes again. The backward pass uses the inverse matrix
derivative, including the edge normal's length, interpolation and the effect
of foreground opacity on later layers. Depth order and edge selection are
piecewise constant. Tests compare all position derivatives against centered
finite differences on shared and overlapping triangles.

Adam moves vertices within 30% of their shortest incident seed edge. The
training phase periodically refits diffuse colors. Optional midpoint splits
then update all faces incident to each selected edge together to avoid
T-junctions. One pass selects nonconflicting edges and respects the face
budget. The final renderer uses the nearest opaque surface at each pixel.

## Appearance and export

Each visible sample contributes three barycentric weights multiplied by a
constant or the basis [1, dx, dy, dz], with d pointing from each vertex to
the camera. These span real spherical harmonics through degree one, up to
scaling and ordering. The face grid adds four bilinear weights evaluated
at (b₁, b₂). This yields a sparse matrix A shared by RGB.

Minimize `||A X - Y||² + ||D^(1/2) (X - X₀)||²`. X₀ is mid-gray for
the constant term and zero elsewhere. The streamed `survey` command uses
the fused mesh's RGB as the constant prior. D is diagonal, with weights 0.02
for constant color, 2.0 for direction and 0.15 for texture. Each solve
uses up to 64 Jacobi-preconditioned CG steps, applying the normal operator
through sparse products. Sampling is deterministic. Images use normalized
encoded RGB values without linearization or exposure correction.

After masking and sampling, the CPU fitter removes empty columns of A
from the iterative solve. Their only remaining cost is the positive
diagonal prior, so their exact minimizer is X₀. A single expansion restores
the full arrays for export and [progressive coding](progressive.md).
This also removes unused texels and coefficients on invisible geometry
from the CG vectors. The CUDA solver is unchanged.

The baked atlas assigns one padded tile per triangle. UVs address texel
centers and flip the vertical axis for OBJ. The diffuse bake discards
directional shading. Residuals on neighboring faces are independent, so
seams and aliasing are possible. Mesh export does not decimate or repair
the input topology.
