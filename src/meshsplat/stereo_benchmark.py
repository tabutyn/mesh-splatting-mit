"""Compare CPU and CUDA stereo on one calibrated photo group, without writing files."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .colmap import read_scene, read_view
from .cuda import device_info
from .stereo import estimate


def benchmark(reference, neighbors, near, far, planes=96):
    """Time a CPU solve, first GPU solve and three subsequent GPU solves."""
    def run(backend):
        start = perf_counter()
        result = estimate(reference, neighbors, near, far, planes=planes, backend=backend)
        return perf_counter()-start, result

    cpu_time, (cpu, cpu_q) = run("cpu")
    first, _ = run("cuda")
    times = []
    for _ in range(3):
        dt, (gpu, gpu_q) = run("cuda")
        times.append(dt)
    common = (cpu_q >= 0.1) & (gpu_q >= 0.1)
    if not common.any():
        raise ValueError("No common confident depth. Check view overlap, baseline and depth bounds")
    relative = np.abs(cpu[common] - gpu[common]) / cpu[common]
    valid = reference.mask.sum() if reference.mask is not None else cpu.size
    return dict(device=device_info(), width=cpu.shape[1], height=cpu.shape[0],
                supports=len(neighbors), planes=planes, cpu_seconds=cpu_time,
                cuda_first_seconds=first, cuda_seconds=times,
                speedup=float(cpu_time/np.median(times)),
                cpu_coverage=float(np.sum(cpu_q >= 0.1)/valid),
                cuda_coverage=float(np.sum(gpu_q >= 0.1)/valid),
                both_confident=int(common.sum()),
                confidence_disagreements=int(np.sum((cpu_q >= 0.1) != (gpu_q >= 0.1))),
                median_relative_depth_difference=float(np.median(relative)),
                p99_relative_depth_difference=float(np.quantile(relative, 0.99)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=Path, help="undistorted COLMAP scene root")
    parser.add_argument("--reference", required=True, help="reference camera image name")
    parser.add_argument("--supports", nargs="+", required=True, help="support image names")
    parser.add_argument("--near", type=float, required=True)
    parser.add_argument("--far", type=float, required=True)
    parser.add_argument("--max-side", type=int, default=384)
    parser.add_argument("--planes", type=int, default=96)
    args = parser.parse_args()
    try:
        frames, _ = read_scene(args.scene, with_points=False)
        by_name = {f.name: f for f in frames}
        views = [read_view(args.scene, by_name[name], args.max_side)
                 for name in [args.reference, *args.supports]]
        result = benchmark(views[0], views[1:], args.near, args.far, args.planes)
    except (KeyError, OSError, RuntimeError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
