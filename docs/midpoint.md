# Measuring an edge when its endpoints are obscured

A thin object, a depth discontinuity, or a moving branch can hide one
endpoint while several photographs still agree on the middle of an edge.
The usual [curvature test](detail.md) needs the endpoints to cancel
registration and slope errors. Two optional searches can help in these
areas. Both default to off.

```sh
meshsplat-lod encode runs/scene.mvm runs/cameras runs/depths --out runs/detail \
  --max-views 7 --fallback-views 13 --paired-curvature \
  --alternate-primary --midpoint-consensus
```

Pass the same scale, offset and image calibration used to bake the base
mesh. Use a new output directory. The Python options are
`alternate_primary=True` and `midpoint_consensus=True` on
`PhotoDetail.from_scene`.

## Decision order

1. Keep any supported full profile, including a measured zero. If enabled,
   try the extra camera pairs, paired curvature and the second image scale
   on unresolved edges.
2. With `--alternate-primary`, try another reference at the finest
   available scale. Exclude the failed reference direction from both
   camera roles. This can help when the first photo is blurred or partly
   occluded.
3. With `--midpoint-consensus`, consider the remaining edges. Work within
   one reference and image scale at a time. At least three distinct
   supporting cameras must agree with the reference, giving at least
   four photographs in total. A second resolution of the same photo
   never adds a vote. Prefer the finer scale and the original reference
   within each scale.

The matcher measures signed normal depth along the reference rays. In
units of edge length, accept votes within 0.085 of the median and require
a strict majority of the valid midpoint matches. Reject the estimate if
the standard error exceeds 0.037 or the absolute mean reaches 0.36.
The absolute mean must also exceed both 0.045 and twice the standard
error. Apply 70% of the remaining estimate to limit the effect of shared
registration error. The encoder still checks child orientation throughout
the transition and quantizes the final displacement.

## Assessing a capture

Compare the same patches with and without each option. Record both the
fraction of moved edges and the magnitude in scene units. In the provider
report, `midpoint_consensus.pending` counts unresolved edges after all
full-profile attempts. `selected` and `moved` describe the final fallback
before encoding. The package's `movedEdges` count includes quantization
and inversion checks. A zero code can indicate a flat measurement or
insufficient evidence.

For a stronger check, split cameras by capture group, estimate with one
group, and compare signed depths against a group excluded from the fit.
Report how many proposals the second group could check. Agreement on
that subset alone cannot establish complete coverage or survey accuracy.
The estimates within a group share a reference and can share bias.

This method can bring out relief in a continuous surface such as a
canopy. It cannot split a connected patch into separate branches, create
holes between leaves, or recover an obscured underside. Those changes
require new base topology. Unresolved edges retain the parent surface.
