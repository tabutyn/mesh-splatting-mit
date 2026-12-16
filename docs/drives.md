# Reconstruct roads from a calibrated drive

This workflow uses images, intrinsics and metric camera poses. It accepts a
synchronized rig or a moving single camera. Supply rectified pinhole images
and the pose at exposure time. The importer does not estimate odometry,
correct rolling shutter or track moving objects. A sparse point cloud is
optional for the other workflows and unnecessary here.

## Run a complete small example

```sh
python -m pip install -e ".[multiview,stream]"
python -m meshsplat.drive_demo --out runs/road
```

Open `runs/road/textured/combined.glb` in a glTF viewer. The example renders
eight images of a marked road from two cameras and four timestamps, writes
the input specification to `input/rig.json`, estimates depth, fuses the
views, and projects the photos. Only the evaluation uses the known height
of the plane. `metrics.json` reports the median and 95th percentile absolute
height error across mesh vertices. This checks the pipeline on a synthetic
surface. It cannot predict accuracy on an actual road.

## Prepare your own drive

Use a new output folder for each run. This minimal example shows one
synchronized exposure. For reconstruction, supply a sequence of frames
with increasing times. A single stereo exposure has only two views, so it
cannot satisfy a three-view consistency test.

```json
{
  "cameras": {
    "left": {
      "width": 1280, "height": 720, "fx": 820, "fy": 820, "cx": 640, "cy": 360,
      "camera_to_rig": [[1,0,0,0],[0,1,0,0],[0,0,1,0]]
    },
    "right": {
      "width": 1280, "height": 720, "fx": 820, "fy": 820, "cx": 640, "cy": 360,
      "camera_to_rig": [[1,0,0,0.54],[0,1,0,0],[0,0,1,0]]
    }
  },
  "frames": [
    {
      "time": 0.0,
      "rig_to_world": [[1,0,0,500000],[0,1,0,0],[0,0,1,4000000]],
      "images": {"left": "left/000.png", "right": "right/000.png"},
      "masks": {"left": "valid/left/000.png", "right": "valid/right/000.png"}
    }
  ]
}
```

- Use camera coordinates with X right, Y down and Z forward. Focal lengths
  are in pixels. The first pixel center is at (0.5, 0.5). Add 0.5 to
  principal points given in integer-center coordinates.
- Matrices are row-major 3×4 or homogeneous 4×4 rigid transforms acting on
  column vectors. The camera pose is `rig_to_world @ camera_to_rig`.
  Translations are in meters. Convert latitude and longitude to a Cartesian
  metric frame first. The output keeps the world axes and subtracts the
  first selected rig position to preserve precision. Add `origin_m` from
  `scene/drive.json` in double precision to recover world coordinates.
- Times are in seconds. Include only the cameras that exposed at each time.
  Images and optional masks are relative to the JSON directory and must
  match the calibrated resolution. Use binary lossless masks with zero
  for invalid pixels and white for valid pixels. Mask the vehicle hood,
  moving traffic, pedestrians and sky when possible. Missing masks allow
  all pixels. The importer copies images unless you pass `--link` for
  same-filesystem hard links. Treat linked inputs as read-only.

```sh
meshsplat-drive capture/rig.json --out runs/scene --near 2 --far 45 --window 0.6
```

### KITTI odometry alternative

Use the [KITTI odometry layout](https://www.cvlibs.net/datasets/kitti/eval_odometry.php)
with `calib.txt`, `times.txt`, and rectified PNGs in `image_2` and `image_3`.
Supply one camera-zero-to-world 3×4 matrix per line of the poses file,
including frames outside the chosen interval. The importer solves the
rectified projection matrices for each camera center and converts principal
points automatically. For grayscale stereo choose `--cameras 0 1`. Optional
`--masks valid` reads `valid/image_2/000000.png` and corresponding files
under the sequence directory. Dataset terms apply separately.

```sh
meshsplat-drive dataset/sequences/00 --poses dataset/poses/00.txt --cameras 2 3 --start 0 --stop 24 --out runs/scene --near 2 --far 45 --window 0.6
```

## Fuse and texture either input

```sh
meshsplat-depth runs/scene --out runs/depths --max-side 768 --planes 192 --supports 4
meshsplat-fuse runs/scene runs/depths --out runs/mesh --voxel-size 0.08 --min-views 3
meshsplat-bake runs/scene runs/mesh/mesh.npz --out runs/textured
meshsplat-webmesh runs/mesh/mesh.npz runs/textured --predict --out runs/road.mvm
```

These settings are a starting point. Depth uses the near and far distances
along each camera's optical axis. The `drive.json` sidecar selects a local
time window around each reference, checks overlap and parallax, and reserves
one useful simultaneous stereo partner when available. It ranks the
remaining views by baseline, angle, overlap and elapsed time. For low speed
or stops, widen the window or use stereo. Repeated views taken without
translation cannot triangulate depth. A large window can admit changed
traffic or poorly overlapping images at high speed.

For a long route, process overlapping intervals using zero-based `--start`,
exclusive `--stop` and optional `--stride`. Include at least one pairing
window on either side of each interior boundary. Keep separate output
folders, restore each origin and inspect overlap before trimming or
stitching. Fusion and baking still run per interval. There is no automatic
global pose correction or seamless stitching across independent runs.

Check painted lines, poles, curbs and road grade in held-out cameras.
Textureless pavement, glare, moving shadows and calibration drift can
produce holes or double surfaces. Check independent surveyed or lidar
measurements before drawing conclusions about metric accuracy. These are
visual reconstruction tools with no driving or navigation guarantees.

For additional measured geometry, follow the [LOD guide](lod.md) using the
same scene and depths, then [stream the refinements](streaming.md#stream-fine-detail).
