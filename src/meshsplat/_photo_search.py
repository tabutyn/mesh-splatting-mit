"""Optional rate search for independent MVD1 two-band photo ranges."""

from io import BytesIO
import math

import numpy as np
from PIL import Image


def score(reference, candidate, resolution, count):
    """Report whole-page and first-percentile per-chart RGB PSNR in dB."""
    h, w = reference.shape[:2]
    r = resolution
    if (candidate.shape != reference.shape or h % r or w % r
            or not 1 <= count <= h*w//(r*r)):
        raise ValueError("Invalid photo cells")
    delta = candidate.astype(np.float32)-reference
    squared = np.einsum("ijk,ijk->ij", delta, delta)
    charts = squared.reshape(h//r, r, w//r, r).transpose(0, 2, 1, 3).reshape(-1, r, r)
    y, x = np.indices((r, r))
    # Include the extra diagonal taps used by bilinear filtering.
    error = charts[:count, x+y <= r].mean(axis=1, dtype=np.float64)/3

    def db(value):
        return 10*math.log10(65025/max(float(value), 1e-12))

    return db(error.mean()), db(np.quantile(error, .99))


def extend(reference, resolution):
    """Continue the nearest addressable diagonal into the unused triangle."""
    h, w = reference.shape[:2]
    r = resolution
    cells = reference.reshape(h//r, r, w//r, r, 3).transpose(0, 2, 1, 3, 4).copy()
    y, x = np.indices((r, r))
    y, x = np.where(x+y > r)
    gap = x+y-r
    a, b = gap//2, (gap+1)//2
    cells[:, :, y, x] = ((cells[:, :, y-a, x-b].astype(np.uint16) + cells[:, :, y-b, x-a])//2)
    return cells.transpose(0, 2, 1, 3, 4).reshape(reference.shape)


def _band(array, quality, speed):
    output = BytesIO()
    Image.fromarray(array).save(output, "AVIF", quality=quality, speed=speed,
                                max_threads=1, subsampling="4:4:4")
    data = output.getvalue()
    with Image.open(BytesIO(data), formats=["AVIF"]) as image:
        return data, np.asarray(image.convert("RGB"))


def search(reference, resolution, count, target, *, speed=6, seed=None, trials=3):
    """Try nearby quantizers. Never trade off one quality floor for the other.

    Use source pixels every time. A new candidate must clear both floors
    after actual AVIF decoding, even when encoder speed changes.
    """
    if (not 0 <= speed <= 10 or not 1 <= trials <= 12 or not 4 <= resolution <= 32
            or not all(math.isfinite(x) for x in target)):
        raise ValueError("Invalid fine photo search settings")
    pixels = extend(reference, resolution)
    cut = len(pixels)//resolution//2*resolution
    if cut == 0:
        return None
    q = int(seed) if seed is not None else (66 if resolution <= 8 else 55)
    lower, upper = 0, 101
    best = None
    for _ in range(trials):
        if not lower < q < upper:
            break
        top, a = _band(pixels[:cut], q, speed)
        bottom, b = _band(pixels[cut:], q, speed)
        whole, p01 = score(reference, np.vstack((a, b)), resolution, count)
        margin = min(whole-target[0], p01-target[1])
        if margin >= 0:
            if best is None or len(top)+len(bottom) < len(best[0])+len(best[1]):
                best = top, bottom, q, whole, p01
            upper = q
        else:
            lower = q
        if upper-lower <= 1:
            break
        if lower and upper < 101:
            q = (lower+upper)//2
        else:
            step = max(1, min(8, math.ceil(abs(margin)*4)))
            q = min(100, max(1, q-step if margin >= 0 else q+step))
    return best
