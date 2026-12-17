"""Decode and optionally compress four-sample triangle charts for MVM bases."""

from io import BytesIO
import math

import numpy as np
from PIL import Image

from .predict import CHARTS


def pixels(payload, page):
    """Return a compact RGB atlas, retaining raster order and every chart."""
    w, h = page["width"], page["height"]
    compact = page.get("codec") == CHARTS
    with Image.open(BytesIO(payload)) as image:
        if (image.size != (w, h) or image.format != ("AVIF" if compact else "WEBP")
                or getattr(image, "n_frames", 1) != 1):
            raise ValueError("Base texture dimensions or format changed")
        data = np.asarray(image.convert("RGB"))
    if compact:
        return data
    cells = data.reshape(h//6, 6, w//6, 6, 3)
    return cells[:, 1:5, :, 1:5].reshape(h//6*4, w//6*4, 3)


def _extend(src):
    """Fill the three unreachable taps to simplify the AV1 predictor.

    Inside the triangle x+y <= 3. Even with bilinear filtering the largest
    integer x+y with nonzero weight is 4. Keep all 13 reachable samples.
    """
    out = src.copy()
    center = src[2::4, 2::4].astype(np.uint16)
    out[2::4, 3::4] = (src[1::4, 3::4] + center) // 2
    out[3::4, 2::4] = (src[3::4, 1::4] + center) // 2
    out[3::4, 3::4] = center
    return out


def quality(reference, candidate, count):
    """PSNR in RGB code values, page-wide and at the first chart percentile."""
    if (candidate.shape != reference.shape or reference.ndim != 3 or reference.shape[2] != 3
            or reference.shape[0] % 4 or reference.shape[1] % 4
            or not 1 <= count <= reference.shape[0]*reference.shape[1]//16):
        raise ValueError("Invalid chart comparison")
    errors = []
    cols = reference.shape[1] // 4
    for start in range(0, len(reference), 256):
        diff = reference[start:start+256].astype(np.float32) - candidate[start:start+256]
        squared = np.sum(diff*diff, axis=2).reshape(-1, 4, cols, 4)
        squared[:, 2, :, 3] = 0
        squared[:, 3, :, 2:] = 0
        errors.append(squared.sum(axis=(1, 3)).ravel() / 39)
    mse = np.concatenate(errors)[:count]

    def db(value):
        return 10 * math.log10(255**2 / max(1e-12, float(value)))

    return dict(psnr=db(mse.mean(dtype=np.float64)), p01=db(np.quantile(mse, .99)))


def compress(payload, page, *, min_psnr=38., min_p01=34., speed=6, threads=1):
    """Bound quality loss against the decoded source, or keep its exact bytes.

    Only a measured candidate that is smaller and passes both quality floors
    is eligible. Rate control can be nonmonotone, so keep the best tested
    candidate rather than assuming the lowest quality parameter wins.
    """
    if (not 0 < min_psnr <= 100 or not 0 <= min_p01 <= 100 or not 0 <= speed <= 10
            or not 1 <= threads <= 64):
        raise ValueError("Invalid AVIF quality or effort setting")
    if "codec" in page:
        return payload, page, {}
    Image.init()
    if "AVIF" not in Image.SAVE:
        raise ValueError("Install mesh-splatting-mit[stream] with AVIF support")
    src = pixels(payload, page)
    image = Image.fromarray(_extend(src))
    best = payload, page, {}
    lo, hi, q = 1, 100, 90
    while lo <= hi:
        stream = BytesIO()
        image.save(stream, "AVIF", quality=q, subsampling="4:4:4",
                   speed=speed, max_threads=threads, range="full")
        candidate = stream.getvalue()
        spec = dict(page, codec=CHARTS, width=image.width, height=image.height,
                    bytes=len(candidate))
        score = quality(src, pixels(candidate, spec), page["triangles"])
        if score["psnr"] >= min_psnr and score["p01"] >= min_p01:
            if len(candidate) < len(best[0]):
                best = candidate, spec, dict(score, quality=q)
            hi = q-1
        else:
            lo = q+1
        q = (lo+hi)//2
    return best
