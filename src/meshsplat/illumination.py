"""Estimate and attenuate illumination baked into a photographed surface.

The fit compares nearby patches of similar chromaticity and different
orientations. A robust log-ratio loss cancels a shared albedo and exposure.
The result is a bounded scalar correction, not a recovered reflectance map.
All intensities and gains in this module are in linear light.
"""

import argparse
from calendar import isleap
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.special import stdtrit

from .sky import vertex_frames


_LUMA = np.array([.2126, .7152, .0722])
_BATCH = 100_000
_SCALE = .27


def _unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1.e-20)


def _dot(x, y):
    return np.einsum("...i,...i->...", x, y)


def _measurements(values):
    """Accept real measurements and avoid unsigned or half-precision arithmetic."""
    a = np.asarray(values)
    if a.dtype.kind not in "iuf":
        raise ValueError("Expected real numeric measurements")
    return a if a.dtype.kind == "f" and a.itemsize >= 4 else a.astype(float)


def _axis(azimuth, elevation):
    ce = np.cos(elevation)
    return np.array([ce*np.sin(azimuth), np.sin(elevation), -ce*np.cos(azimuth)])


def sun_direction(latitude, longitude, when):
    """Approximate geometric sunlight direction in an east/up/south frame.

    Angles are degrees, with longitude positive east. Use a timezone-aware
    datetime. Negative Y means the sun is below the horizon. This implements
    NOAA's fractional-year approximation without atmospheric refraction.
    """
    if (not isinstance(when, datetime) or when.utcoffset() is None
            or not -90 <= latitude <= 90 or not -180 <= longitude <= 180):
        raise ValueError("Expected latitude, longitude and a timezone-aware capture time")
    utc = when.astimezone(timezone.utc)
    hours = utc.hour + utc.minute/60 + utc.second/3600
    day = utc.timetuple().tm_yday-1 + (hours-12.)/24.
    phase = 2*np.pi*day/(365+isleap(utc.year))
    harmonics = phase*np.arange(1, 4)
    c, s = np.cos(harmonics), np.sin(harmonics)
    minutes = 229.18*(.000075 + c[:2]@[.001868, -.014615] + s[:2]@[-.032077, -.040849])
    dec = .006918 + c@[-.399912, -.006758, -.002697] + s@[.070257, .000907, .00148]
    angle = np.deg2rad(15.*(hours-12.) + longitude + minutes/4.)
    lat = np.deg2rad(latitude)
    meridian = np.cos(dec)*np.cos(angle)
    return np.array([-np.cos(dec)*np.sin(angle),
                     np.sin(lat)*np.sin(dec) + np.cos(lat)*meridian,
                     np.sin(lat)*meridian - np.cos(lat)*np.sin(dec)])


def encode_gain(stops):
    """Pack linear-light correction in stops into one byte per vertex."""
    values = _measurements(stops)
    if not np.isfinite(values).all():
        raise ValueError("Expected finite log gains")
    return np.rint(96 + 80*np.clip(values, -1., 1.5)).astype(np.uint8)


def decode_gain(data):
    """Unpack bytes to multiplicative linear RGB gains. Byte 96 is unity."""
    code = np.asarray(data)
    if code.dtype != np.uint8 or np.any((code < 16) | (code > 216)):
        raise ValueError("Expected encoded gains in [16,216]")
    return np.exp2((code.astype(np.float32)-96)/80)


@dataclass(frozen=True)
class Lighting:
    """A positive ambient, sky and directional light fit, in relative units.

    direction points from the surface toward the source, with Y up.
    cast is the fraction of the direct component subject to occlusion.
    """

    ambient: float = 1.
    sky: float = 0.
    direct: float = 0.
    direction: tuple = (0., 1., 0.)
    cast: float = 0.
    shadow_direction: tuple | None = None

    def irradiance(self, normals, sky, visible=1.):
        cosine = np.maximum(0., _dot(normals, self.direction))
        return self.ambient + self.sky*sky + self.direct*cosine*(1-self.cast*(1-visible))


def _loss(x):
    """Pseudo-Huber loss in log luminance, quadratic near zero."""
    return np.sqrt(_SCALE**2 + x**2) - _SCALE


def _solve(residual, initial, lower, upper):
    return least_squares(residual, initial, bounds=(lower, upper), loss="soft_l1",
                         f_scale=_SCALE, max_nfev=50, ftol=1.e-6)


def _source(a, b, ha, hb, target):
    """Start from the linear brightness gradient, then fit the terminator."""
    gradient = np.linalg.lstsq(a-b, target.clip(-2, 2), rcond=None)[0]
    azimuth = np.arctan2(gradient[0], -gradient[2])

    def residual(x):
        sky, direct, az, el = x
        source = _axis(az, el)
        la = sky*ha + direct*np.maximum(0., _dot(a, source))
        lb = sky*hb + direct*np.maximum(0., _dot(b, source))
        return np.log1p(la) - np.log1p(lb) - target

    # Solve from the gradient and two flanking directions. Around a
    # terminator, launching only on either side can switch between two
    # suboptimal basins after a tiny change in the visibility table.
    starts = ((0., .5), (.3, .7), (-.3, .3))
    trials = [_solve(residual, [1., 2., azimuth+da, el], [0., 0., -np.inf, .04],
                     [15., 15., np.inf, np.pi/2]) for da, el in starts]
    x = min(trials, key=lambda r: r.cost).x
    return _axis(*x[2:])


@dataclass
class _Visibility:
    directions: np.ndarray
    bits: np.ndarray

    def sample(self, index, source):
        # Interpolate nearby rays in angular space. An exact ray always
        # wins, including when additional observations are supplied.
        distance = np.sum((self.directions-source)**2, axis=1)
        keys = np.argsort(distance)[:3]
        if distance[keys[0]] < 1.e-10:
            keys = keys[:1]
        weights = 1./np.maximum(distance[keys], 1.e-10)
        result = np.zeros(index.shape, np.float32)
        for k, weight in zip(keys, weights/weights.sum()):
            result += ((self.bits[index, k//8] >> int(k % 8)) & 1)*float(weight)
        return result


def _direct(normal, axis, sky, visible):
    d = np.maximum(0., _dot(normal, axis))
    if visible is None:
        return np.column_stack((sky, d))
    return np.column_stack((sky, d, d*visible))


def _components(a, b, target, direction, shadow_direction=None):
    # If all lit samples see the same fraction of the sun, the last
    # column is proportional to the broad directional response. Their
    # split is unobservable. Fold it into the broad response instead of
    # allowing the optimizer's initial guess to set a shadow strength.
    if a.shape[1] == 3:
        direct, visible = np.vstack((a[:, 1:], b[:, 1:])).T
        scale = direct@visible/max(direct@direct, 1.e-20)
        if np.linalg.norm(visible-scale*direct) <= 1.e-5*np.linalg.norm(direct):
            a, b = a[:, :2], b[:, :2]

    # A constant feature belongs in the ambient intercept. In particular,
    # an open sky table of all ones contains no information about skylight.
    active = np.ptp(np.vstack((a, b)), axis=0) > 1.e-7
    if not active.any():
        return Lighting()

    def residual(x):
        return np.log1p(_dot(left, x)) - np.log1p(_dot(right, x)) - target

    left, right = (a, b) if active.all() else (a[:, active], b[:, active])
    result = _solve(residual, np.ones(left.shape[1]), 0., 15.)
    c = np.zeros(a.shape[1])
    c[active] = result.x / (1.+result.x.sum())
    direct = float(c[1:].sum())
    cast = float(c[2]/direct) if len(c) == 3 and direct > 0 else 0.
    return Lighting(float(1.-c.sum()), float(c[0]), direct, tuple(map(float, direction)), cast,
                    shadow_direction)


def _fold(cells):
    # A spatial hash gives independently gathered observations of the same
    # location the same train / tuning / evaluation assignment.
    x, y, z = cells.astype(np.int64).T
    bucket = ((x*73856093) ^ (y*19349663) ^ (z*83492791)) % 1009
    return np.where(bucket < 605, 0, np.where(bucket < 807, 1, 2))


def _pair_indices(cells, normals, rgb, y, groups):
    """Select pairs inside cells and assign whole cells to disjoint folds."""
    order = np.lexsort(cells.T)
    starts = np.r_[True, np.any(np.diff(cells[order], axis=0) != 0, axis=1)]
    key = np.cumsum(starts)
    folds = _fold(cells)
    chroma = np.log2((rgb+.002)/(y[:, None]+.002))
    rows = []
    # The samples were shuffled before grouping. Several offsets improve
    # the range of orientations in a cell without a quadratic all-pairs fit.
    for step in (1, 3, 6, 11):
        local = np.flatnonzero(key[:-step] == key[step:])
        a, b = order[local], order[local+step]
        similarity = _dot(normals[a], normals[b])
        keep = ((similarity < .975) & (similarity > -.45) & (groups[a] == groups[b])
                & (np.linalg.norm(chroma[a]-chroma[b], axis=1) < .45))
        rows.append(np.column_stack((a[keep], b[keep], folds[a[keep]])))
    cell_ids = np.empty(len(order), np.int32)
    cell_ids[order] = key
    return np.vstack(rows).astype(np.int32), cell_ids


def _supported_gain(delta, cells):
    """Require an improvement across independent tuning neighborhoods.

    A one-sided Student cutoff is a conservative screening heuristic.
    Paired errors in one cell can be strongly correlated, so use the
    larger of the cell-clustered and ordinary standard errors.
    """
    _, ids = np.unique(cells, return_inverse=True)
    sums = np.bincount(ids.ravel(), weights=delta-delta.mean())
    size = len(sums)
    if size < 2:
        return False
    clustered = np.linalg.norm(sums)/len(delta)*np.sqrt(size/(size-1))
    ordinary = np.std(delta, ddof=1)/np.sqrt(len(delta))
    return delta.mean() > stdtrit(size-1, .95)*max(clustered, ordinary)


@dataclass
class _Samples:
    corners: np.ndarray
    normals: np.ndarray
    log_y: np.ndarray
    sky: np.ndarray
    groups: np.ndarray
    pairs: np.ndarray
    visibility: _Visibility | None
    origin: np.ndarray
    pitch: float
    cells: np.ndarray
    rgb: np.ndarray

    def model(self, pairs, rng, shadow_direction=None):
        train = pairs[pairs[:, 2] == 0]
        tune = pairs[pairs[:, 2] == 1]
        if len(train) < 128 or len(tune) < 32:
            return Lighting(), 0., 1.
        if len(train) > 24000:
            train = train[rng.choice(len(train), 24000, replace=False)]
        i, j = train[:, :2].T
        diff = self.log_y[i]-self.log_y[j]
        axis = _source(self.normals[i], self.normals[j], self.sky[i], self.sky[j], diff)

        def features(index):
            visible = None
            if self.visibility is not None:
                visible = self.visibility.sample(self.corners[index], shadow_direction or axis).mean(1)
            return _direct(self.normals[index], axis, self.sky[index], visible)

        model = _components(features(i), features(j), diff, axis, shadow_direction)
        # Reject light that cannot explain new neighborhoods. The tuning
        # fold chooses the maximum safe fraction of the inverse correction.
        i, j = tune[:, :2].T
        target = self.log_y[i]-self.log_y[j]
        pred = self.log_light(i, model)-self.log_light(j, model)
        costs = np.array([_loss(target-k*pred).mean() for k in (0., .25, .5, .75, 1.)])
        strength = float(costs.argmin()*.25)
        if strength and not _supported_gain(_loss(target)-_loss(target-strength*pred), self.cells[i]):
            strength = 0.
        improvement = 1.-costs.min()/max(costs[0], 1.e-10)
        strength *= np.clip((improvement-.003)/.035, 0., 1.)
        # A common exposure reference per group avoids a global brightness
        # shift when changing the number of training samples or orientations.
        reference = np.exp(np.median(self.log_light(train[:, 0], model)))
        return model, float(strength), float(reference)

    def log_light(self, index, model):
        visible = 1.
        if model.cast:
            axis = model.shadow_direction or model.direction
            visible = self.visibility.sample(self.corners[index], axis).mean(1)
        return np.log(model.irradiance(self.normals[index], self.sky[index], visible))


def _samples(vertices, faces, normals, colors, groups, sky, visibility, count, rng):
    ids = rng.choice(len(faces), min(count, len(faces)), replace=False)
    corners = faces[ids]
    points = vertices[corners]
    cross = np.cross(points[:, 1]-points[:, 0], points[:, 2]-points[:, 0])
    length = np.linalg.norm(cross, axis=1)
    typical = np.median(length)
    normal = _unit(normals[corners].sum(1))
    rgb = colors[ids]
    y = _dot(rgb, _LUMA)
    g = groups[ids]
    valid = ((y > .003) & (y < .8) & (g >= 0) & (length > .07*typical)
             & (_dot(normal, _unit(cross)) > .65))
    if valid.sum() < 64 or typical <= 0:
        return None
    mid = points[valid].mean(1)
    corners = corners[valid]
    pitch = 14.*np.sqrt(typical)
    origin = mid.min(0)-rng.random(3)*pitch
    cells = np.floor((mid-origin)/pitch)
    pairs, cell_ids = _pair_indices(cells, normal[valid], rgb[valid], y[valid], g[valid])
    return _Samples(corners, normal[valid].astype(float), np.log(y[valid]),
                    sky[corners].mean(1, dtype=float), g[valid], pairs, visibility,
                    origin, float(pitch), cell_ids, rgb[valid])


def _audit(samples, pairs, stops):
    """Compare the actual quantized vertex correction on untouched cells."""
    test = pairs[pairs[:, 2] == 2]
    if not len(test):
        return dict(pairs=0)
    i, j = test[:, :2].T
    target = samples.log_y[i]-samples.log_y[j]
    correction = (stops[samples.corners[i]].mean(1) - stops[samples.corners[j]].mean(1))
    adjusted = target + np.log(2.)*correction
    return dict(pairs=len(test), original=float(_loss(target).mean()),
                corrected=float(_loss(adjusted).mean()),
                originalMAE=float(np.abs(target).mean()), correctedMAE=float(np.abs(adjusted).mean()))


def _smooth(lo, hi, x):
    t = np.clip((x-lo)/(hi-lo), 0., 1.)
    return t*t*(3.-2.*t)


def _color_shift(features, beta, y):
    # Use the same guard on linear luminance as the renderer. A wide
    # low-light taper would undo the correction in the shadows themselves.
    gate = _smooth(.001, .006, y)*(1.-_smooth(.65, .9, y))
    return np.clip(features@beta, -.16, .16)*gate[..., None]


def compensate_chroma(rgb, stops, sky, gain_chroma, sky_chroma, *, strength=1.):
    """Apply an optional profile's color adjustment in linear RGB.

    stops is the interpolated log2 gain, sky is the visible sky fraction.
    Both have the same leading dimensions as rgb. The two coefficients
    in each profile field act on log2 R/G and B/G. This operation leaves
    luminance unchanged. Apply the scalar lighting correction separately.
    """
    color, gain, h = map(_measurements, (rgb, stops, sky))
    beta = _measurements([gain_chroma, sky_chroma])
    if (color.shape != gain.shape+(3,) or gain.shape != h.shape or beta.shape != (2, 2)
            or not np.isfinite(color).all() or np.any((color < 0.) | (color > 1.))
            or not np.isfinite(gain).all() or not np.isfinite(h).all()
            or np.any((h < 0.) | (h > 1.)) or not np.isfinite(beta).all()
            or np.any(np.abs(beta) > .25) or not 0. <= strength <= 1.):
        raise ValueError("Invalid color, gain, sky fraction, chroma profile or strength")
    if strength == 0. or not beta.any():
        return color.copy()
    y = color@_LUMA
    features = np.stack((gain.clip(-.8, .8), h-.7), axis=-1)
    delta = _color_shift(features, beta, y)
    multiplier = np.ones_like(color, dtype=float)
    multiplier[..., (0, 2)] = np.exp2(delta)
    changed = color*multiplier
    changed *= (y/np.maximum(changed@_LUMA, 1.e-12))[..., None]
    return np.where(np.any(delta != 0., axis=-1, keepdims=True),
                    color+strength*(changed-color), color)


def _cast_pairs(samples, models):
    """Parallel, nearby surfaces under different visibility of the same sun.

    Reserve these controls for the tuning and evaluation cells. Their
    orientation agreement reduces confusion between color on a sloping
    material boundary and a change in illumination.
    """
    cells, pairs = samples.cells, samples.pairs
    folds = np.zeros(cells.max()+1, np.int8)
    folds[cells[pairs[:, 0]]] = pairs[:, 2]
    ids = np.flatnonzero(folds[cells])
    groups, n = samples.groups, samples.normals
    order = ids[np.lexsort((groups[ids], cells[ids]))]
    visible = np.zeros(len(cells))
    cosine = np.zeros(len(cells))
    for key, (model, _, _) in models.items():
        rows = ids if key is None else ids[groups[ids] == key]
        source = model.shadow_direction or model.direction
        visible[rows] = samples.visibility.sample(samples.corners[rows], source).mean(1)
        cosine[rows] = _dot(n[rows], source)
    y = np.exp(samples.log_y)
    chroma = np.log2((samples.rgb+.002)/(y[:, None]+.002))
    controls = []
    for offset in (1, 3, 6, 11, 17, 33):
        a, b = order[:-offset], order[offset:]
        mask = ((cells[a] == cells[b]) & (groups[a] == groups[b])
                & (np.abs(visible[a]-visible[b]) > .65) & (np.minimum(cosine[a], cosine[b]) > .2))
        a, b = a[mask], b[mask]
        keep = ((_dot(n[a], n[b]) > .90) & (np.linalg.norm(chroma[a]-chroma[b], axis=1) < .55))
        controls.append(np.column_stack((a[keep], b[keep], folds[cells[a[keep]]])))
    return np.vstack(controls)


def _fit_chroma(samples, models, stops, sky):
    """Test an optional two-feature correction using only existing vertex fields."""
    report = dict(enabled=False)
    if samples.visibility is None or not models[None][1]:
        return report
    colors, y = samples.rgb, np.exp(samples.log_y)
    c = np.log2(np.maximum(.0005, colors))
    ratios = c[:, (0, 2)]-c[:, 1:2]
    g = stops[samples.corners].mean(1).clip(-.8, .8)
    h = np.rint(255.*sky[samples.corners]).mean(1)/255.
    features = np.column_stack((g, h-.7))
    # Training uses well-exposed measurements on both sides of the pair.
    weight = (_smooth(.005, .03, y)*(1.-_smooth(.56, .8, y))
              * _smooth(.00075, .00575, colors.min(1)))
    pairs = samples.pairs
    a, b = pairs[pairs[:, 2] == 0, :2].T
    confidence = weight[a]*weight[b]
    if np.sum(confidence) < 128:
        return report
    # The adjustment added to a must cancel its measured excess over b.
    x, target = features[a]-features[b], ratios[b]-ratios[a]
    # A robust joint regression downweights material and exposure changes
    # without favoring either chromatic axis. RGB magnitudes cancel.
    w = confidence
    for _ in range(6):
        m = x.T*w
        beta = np.linalg.solve(m@x + 1.e-5*np.eye(2), m@target)
        residual = target-x@beta
        w = confidence/np.sqrt(1.+_dot(residual, residual)/.11**2)
    beta = beta.clip(-.25, .25)
    correction = _color_shift(features, beta, y)
    controls = _cast_pairs(samples, models)

    def score(rows, fold):
        i, j = rows[rows[:, 2] == fold, :2].T
        if not len(i):
            return dict(pairs=0, supported=False)
        def loss(values):
            return np.sqrt(.12**2 + _dot(values, values))-.12
        difference = ratios[i]-ratios[j]
        before = loss(difference)
        after = loss(difference+correction[i]-correction[j])
        ok = len(i) >= 128 and _supported_gain(before-after, samples.cells[i])
        return dict(pairs=len(i), original=float(before.mean()), corrected=float(after.mean()),
                    supported=bool(ok))

    report["tuning"] = dict(surface=score(pairs, 1), cast=score(controls, 1))
    if all(item["supported"] for item in report["tuning"].values()):
        report.update(enabled=True, gainChroma=beta[0].tolist(), skyChroma=beta[1].tolist(),
                      validation=dict(surface=score(pairs, 2), cast=score(controls, 2)))
    return report


def _stops(index, normals, sky, visibility, fit):
    model, power, reference = fit
    if not power:
        return np.zeros(len(index))
    visible = 1.
    if model.cast:
        visible = visibility.sample(index, model.shadow_direction or model.direction).mean(1)
    normal = _unit(normals[index].sum(1))
    light = model.irradiance(normal, sky[index].mean(1), visible)
    return power*np.log2(reference/light)


@dataclass(frozen=True)
class CapturePairs:
    """Matched linear luminances from two cameras looking at each face.

    faces has shape (N,); cameras, groups, luminance have shape (N, 2).
    Repeated views of the same surface provide an albedo-independent
    check on differences between the estimated illumination conditions.
    """

    faces: np.ndarray
    cameras: np.ndarray
    groups: np.ndarray
    luminance: np.ndarray


def _validate_views(observations, faces):
    if not isinstance(observations, CapturePairs):
        raise ValueError("Expected paired camera observations")
    ids, cameras, groups = map(np.asarray, (observations.faces, observations.cameras,
                                           observations.groups))
    y = _measurements(observations.luminance)
    if (ids.ndim != 1 or ids.dtype.kind not in "iu" or np.any((ids < 0) | (ids >= len(faces)))
            or cameras.shape != (len(ids), 2) or groups.shape != cameras.shape
            or cameras.dtype.kind not in "iu" or groups.dtype.kind not in "iu"
            or np.any(cameras < 0) or np.any(groups < 0) or np.any(cameras[:, 0] == cameras[:, 1])
            or y.shape != cameras.shape or not np.isfinite(y).all() or np.any((y < 0) | (y > 1))):
        raise ValueError("Expected valid paired camera indices, capture groups and luminances")
    index = np.argsort(cameras, axis=None)
    cam = cameras.ravel()[index]
    group = groups.ravel()[index]
    if np.any((cam[1:] == cam[:-1]) & (group[1:] != group[:-1])):
        raise ValueError("Each camera must belong to one capture group")
    return ids, cameras, groups, y


def _conservative_weight(errors, clusters):
    """Minimize predicted loss plus uncertainty relative to the pooled fit."""
    loss = _loss(errors)
    excess = loss-loss[:, 0, None]
    mean = excess.mean(0)
    # Nearby points photographed by the same pair are correlated. Estimate
    # uncertainty from the sums within camera pairs, not from individual taps.
    groups, idx = np.unique(clusters, return_inverse=True)
    sums = np.zeros((len(groups), loss.shape[1]))
    np.add.at(sums, idx, excess-mean)
    sem = np.linalg.norm(sums, axis=0)/len(errors)
    sem *= np.sqrt(len(groups)/max(1, len(groups)-1))
    risk = mean+sem
    best = int(risk.argmin())
    if best == 0 or best == len(risk)-1:
        return float(best/(len(risk)-1))
    # Interpolate the local risk minimum. A hard cutoff at one standard
    # error can otherwise change the whole field by one grid interval.
    a, b, c = risk[best-1:best+2]
    offset = (a-c)/(2.*max(a-2.*b+c, 1.e-20))
    return float((best+np.clip(offset, -.5, .5))/(len(risk)-1))


def _check_views(observations, samples, vertices, faces, normals, sky, models):
    ids, cameras, groups, y = observations
    use = (groups[:, 0] != groups[:, 1]) & ((y > .004) & (y < .8)).all(1)
    corners = faces[ids[use]]
    cells = np.floor((vertices[corners].mean(1)-samples.origin)/samples.pitch)
    fold = _fold(cells)
    cameras, groups, y = cameras[use], groups[use], y[use]
    # Use the pooled fit for unsupported groups. Avoid a full pass per
    # unique camera label when only a few groups have a usable model.
    common = _stops(corners, normals, sky, samples.visibility, models[None])
    predicted = np.repeat(common[:, None], 2, axis=1)
    for key, fit in models.items():
        if key is None:
            continue
        i, j = np.nonzero(groups == key)
        predicted[i, j] = _stops(corners[i], normals, sky, samples.visibility, fit)
    # Reversal of a camera pair changes both log-ratio signs.
    sign = np.where(cameras[:, 0] < cameras[:, 1], 1., -1.)
    ratio = sign*np.log(y[:, 0]/y[:, 1])
    correction = sign*np.log(2.)*(predicted[:, 0]-predicted[:, 1])
    weights = np.linspace(0., 1., 9)
    errors = ratio[:, None]+weights*correction[:, None]
    key = np.sort(cameras, axis=1)
    order = np.lexsort(key.T)
    breaks = np.flatnonzero(np.any(np.diff(key[order], axis=0), axis=1))+1
    cluster = np.full(len(fold), -1)
    count = 0
    controls = []
    for rows in np.split(order, breaks):
        # A camera pair may have a constant log exposure difference. Its
        # median is estimated strictly from the training cells.
        training = rows[fold[rows] == 0]
        if len(training) >= 8 and len(rows) > len(training):
            errors[rows] -= np.median(errors[training], axis=0)
            cluster[rows] = count
            controls.append((training, rows[fold[rows] == 2]))
            count += 1
    tune = (cluster >= 0) & (fold == 1)
    held = errors[(cluster >= 0) & (fold == 2)]
    weight = 0.
    if len(np.unique(cluster[tune])) >= 8 and tune.sum() >= 128:
        weight = _conservative_weight(errors[tune], cluster[tune])
    report = dict(cameraPairs=count, tuning=int(tune.sum()), validation=len(held),
                  groupWeight=weight)
    if len(held):
        # Re-estimate the training offset at the exact interpolated weight.
        selected = ratio+weight*correction
        values = np.concatenate([selected[test]-np.median(selected[train])
                                 for train, test in controls if len(test)])
        report.update(original=float(_loss(held[:, 0]).mean()),
                      corrected=float(_loss(values).mean()),
                      unshrunk=float(_loss(held[:, -1]).mean()))
    return weight, report


def _blend_boundaries(faces, normals, sky, seam, residual):
    """Diffuse only changes in capture condition, never the camera colors."""
    current = residual
    affected = seam.astype(np.float32)
    for level in (.85, .45):
        total = 2.*current
        weight = np.full(len(current), 2.)
        ring = np.zeros(len(current), bool)
        for start in range(0, len(faces), _BATCH):
            block = faces[start:start+_BATCH]
            for k in range(3):
                a, b = block[:, k], block[:, k-1]
                # A shared edge occurs twice, a boundary edge only once.
                dot = _dot(normals[a], normals[b]).clip(0., 1.)
                w = .5*dot**4/(1.+20.*(sky[a]-sky[b])**2)
                for i, j in ((a, b), (b, a)):
                    np.add.at(total, i, w*current[j])
                    np.add.at(weight, i, w)
                    ring[i[(w > 0) & (affected[j] > 0)]] = True
        current = total/weight
        affected[ring] = np.maximum(affected[ring], level)
    return residual + affected*(current-residual)


def _apply(vertices, faces, colors, groups, normals, sky, visibility, models, mix):
    """Share one correction at chart boundaries. Preserve local RGB ratios."""
    weight = np.zeros(len(vertices))
    total = np.zeros(len(vertices))
    local_fit = mix > 0 and len(models) > 1
    if local_fit:
        baseline = np.zeros(len(vertices))
        low = np.full(len(vertices), groups.max(), groups.dtype)
        high = np.full(len(vertices), groups.min(), groups.dtype)
    for begin in range(0, len(faces), _BATCH):
        sl = slice(begin, begin+_BATCH)
        f = faces[sl]
        p, q, r = vertices[f].transpose(1, 0, 2)
        area = np.linalg.norm(np.cross(q-p, r-p), axis=1)
        sample = _stops(f, normals, sky, visibility, models[None])
        sample[groups[sl] < 0] *= .5
        headroom = np.minimum(1.5, np.maximum(0., -np.log2(np.maximum(colors[sl].max(1), .001))))
        if local_fit:
            original = np.clip(sample, -1., headroom)
            for key in np.unique(groups[sl]):
                if int(key) in models:
                    rows = np.flatnonzero(groups[sl] == key)
                    local = _stops(f[rows], normals, sky, visibility, models[int(key)])
                    sample[rows] += mix*(local-sample[rows])
        # Avoid turning near-white areas into clipped highlights. This guard
        # never selectively boosts a dark albedo or alters chromaticity.
        sample = np.clip(sample, -1., headroom)
        for k in range(3):
            np.add.at(total, f[:, k], area*sample)
            np.add.at(weight, f[:, k], area)
            if local_fit:
                np.add.at(baseline, f[:, k], area*original)
                np.minimum.at(low, f[:, k], groups[sl])
                np.maximum.at(high, f[:, k], groups[sl])
    weight = np.maximum(weight, 1.e-20)
    if local_fit and np.any(low < high):
        blend = _blend_boundaries(faces, normals, sky, low < high, (total-baseline)/weight)
        return encode_gain(baseline/weight + blend)
    return encode_gain(total/weight)


def _inputs(vertices, faces, colors, groups, normals, sky, directions, visibility):
    v, f, rgb = np.asarray(vertices, dtype=float), np.asarray(faces), _measurements(colors)
    if (v.ndim != 2 or v.shape[1] != 3 or not len(v) or not np.isfinite(v).all()
            or f.ndim != 2 or f.shape[1] != 3 or not len(f) or f.dtype.kind not in "iu"
            or f.min() < 0 or f.max() >= len(v)):
        raise ValueError("Expected finite vertex positions and indexed triangles")
    if (rgb.shape != (len(f), 3) or not np.isfinite(rgb).all()
            or rgb.min() < 0 or rgb.max() > 1.):
        raise ValueError("Expected linear RGB in [0,1] per triangle")
    if groups is None:
        groups = np.zeros(len(f), dtype=np.int32)
    groups = np.asarray(groups)
    if groups.shape != (len(f),) or groups.dtype.kind not in "iu" or groups.min() < -1:
        raise ValueError("Expected integer capture group IDs per face, or -1 for unknown")
    if normals is None:
        normals, _ = vertex_frames(v, f)
    normals = _measurements(normals)
    if (normals.shape != v.shape or not np.isfinite(normals).all()
            or not np.allclose(np.linalg.norm(normals, axis=1), 1., atol=1.e-4)):
        raise ValueError("Expected unit normals at every vertex")
    if sky is None:
        sky = (.5+.5*normals[:, 1]).clip(0., 1.)
    sky = _measurements(sky)
    if sky.shape != (len(v),) or not np.isfinite(sky).all() or sky.min() < 0 or sky.max() > 1.:
        raise ValueError("Expected sky irradiance in [0,1] at every vertex")
    vis = None
    if directions is not None or visibility is not None:
        dirs, bits = _measurements(directions), np.asarray(visibility)
        if (dirs.ndim != 2 or dirs.shape[1] != 3 or not len(dirs)
                or not np.isfinite(dirs).all() or bits.dtype != np.uint8
                or bits.shape != (len(v), (len(dirs)+7)//8)
                or not np.allclose(np.linalg.norm(dirs, axis=1), 1., atol=1.e-4)):
            raise ValueError("Expected unit directions and one packed visibility bit per ray")
        vis = _Visibility(dirs, bits)
    return v, f, rgb, groups, normals, sky, vis


def calibrate(vertices, faces, colors, *, groups=None, normals=None, sky=None, directions=None,
              visibility=None, observations=None, shadow_directions=None, max_samples=490000,
              seed=8274901, chroma=False):
    """Return (gain_bytes, report) from an indexed mesh and per-face linear RGB.

    Optional integer groups describe frames taken under similar lighting.
    Group -1 denotes unlabelled faces. The sky and visibility arrays follow
    the convention in meshsplat.sky.sky_field. An unoccluded hemisphere is
    used when sky data is absent. Optional CapturePairs select the amount
    of group-specific correction. Optional shadow_directions is a mapping
    of group IDs to known source directions for casting rays. The broad
    brightness lobe is still estimated from the observations. All parameter
    fitting is CPU-only. With chroma=True, the report can also provide
    a validated log-color correction. It never changes the gain bytes.
    """
    if type(max_samples) is not int or max_samples < 64 or type(seed) is not int or seed < 0:
        raise ValueError("Expected at least 64 samples and a nonnegative integer seed")
    args = _inputs(vertices, faces, colors, groups, normals, sky, directions, visibility)
    v, f, rgb, labels, norm, h, vis = args
    if observations is not None:
        observations = _validate_views(observations, f)
    shadows = {}
    if shadow_directions is not None:
        if vis is None:
            raise ValueError("Known shadow directions require measured visibility")
        for key, axis in shadow_directions.items():
            direction = np.asarray(axis, dtype=float)
            if (not isinstance(key, (int, np.integer)) or key < 0 or direction.shape != (3,)
                    or direction[1] <= 0 or not np.isclose(np.linalg.norm(direction), 1.)):
                raise ValueError("Expected a unit direction above the horizon for each group")
            shadows[int(key)] = tuple(map(float, direction))
    rng = np.random.default_rng(seed)
    samples = _samples(v, f, norm, rgb, labels, h, vis, max_samples, rng)
    neutral = Lighting(), 0., 1.
    models = {None: neutral}
    report = dict(samples=0, groups={}, validation=dict(pairs=0))
    if chroma:
        report["chroma"] = dict(enabled=False)
    if samples is None or not len(samples.pairs):
        return np.full(len(v), 96, np.uint8), report
    report["samples"] = len(samples.normals)
    pairs = samples.pairs
    tag = samples.groups[pairs[:, 0]]
    keys, counts = np.unique(tag, return_counts=True)
    pooled_shadow = shadows.get(int(keys[0])) if len(keys) == 1 else None
    models[None] = samples.model(pairs, rng, pooled_shadow)
    if len(keys) > 1:
        # Even before splitting the data we need 128 training + 32
        # tuning pairs. Sparse captures inherit the pooled estimate.
        for key in keys[counts >= 160]:
            models[int(key)] = samples.model(pairs[tag == key], rng, shadows.get(int(key)))
    mix = 1.
    if observations is not None:
        mix, report["crossView"] = _check_views(observations, samples, v, f, norm, h, models)
    result = _apply(*args, models, mix) if models[None][1] else np.full(len(v), 96, np.uint8)
    stops = (result.astype(float)-96.)/80.
    report["validation"] = _audit(samples, pairs, stops)
    if chroma:
        report["chroma"] = _fit_chroma(samples, models, stops, h)
    for key, (model, strength, reference) in models.items():
        row = dict(light=asdict(model), strength=strength, reference=reference)
        if key is not None:
            row["validation"] = _audit(samples, pairs[tag == key], stops)
        report["groups"]["pooled" if key is None else str(key)] = row
    return result, report


def chart_colors(path):
    """Mean linear RGB over the ten triangular samples in each MVM chart."""
    from .photos import _base_charts
    x = np.arange(256)/255.
    lut = np.where(x <= .04045, x/12.92, ((x+.055)/1.055)**2.4).astype(np.float32)
    pages = []
    for charts in _base_charts(Path(path)):
        result = np.empty((len(charts), 3), np.float32)
        for i in range(0, len(charts), _BATCH):
            sl = slice(i, i+_BATCH)
            result[sl] = lut[charts[sl]].mean(axis=1)
        pages.append(result)
    return np.concatenate(pages)


def transfer_gain(vertices, normals, codes, target_vertices, target_normals, lengths):
    """Resample a calibrated log-gain field onto a simplified mesh.

    Both meshes must be in the same frame. lengths contains a positive
    local edge-length scale per target vertex. Ignore opposed surfaces
    and fade back to neutral outside the support of the source mesh.
    """
    from scipy.spatial import cKDTree

    v, n, dst, dn, pitch = map(np.asarray, (vertices, normals, target_vertices,
                                           target_normals, lengths))
    for p, normal in ((v, n), (dst, dn)):
        if (p.ndim != 2 or p.shape[1] != 3 or not len(p) or normal.shape != p.shape
                or not np.isfinite(p).all() or not np.isfinite(normal).all()
                or not np.allclose(np.linalg.norm(normal, axis=1), 1., atol=1.e-4)):
            raise ValueError("Expected finite positions and unit normals in a common frame")
    if pitch.shape != (len(dst),) or not np.isfinite(pitch).all() or pitch.min() < 0:
        raise ValueError("Expected nonnegative target edge lengths")
    decoded = np.log2(decode_gain(codes))
    if decoded.shape != (len(v),):
        raise ValueError("Expected one gain per source vertex")
    tree = cKDTree(v)
    output = np.zeros(len(dst))
    for begin in range(0, len(dst), 32768):
        sl = slice(begin, begin+32768)
        distance, ids = tree.query(dst[sl], k=np.arange(1, min(16, len(v))+1))
        radius = np.maximum(pitch[sl, None], 1.e-12)
        cosine = _dot(n[ids], dn[sl, None]).clip(0., 1.)
        weight = np.exp(-2.*(distance/radius)**2) * cosine**2
        denominator = weight.sum(1)
        output[sl] = _dot(weight, decoded[ids])/np.maximum(denominator, 1.e-12)
        output[sl] *= np.minimum(1., denominator/.25)
    return encode_gain(output)


def write_gain(path, source, codes, report):
    """Write a raw stream in source vertex order plus its JSON binding."""
    path = Path(path)
    if path.suffix.lower() != ".bin":
        raise ValueError("Expected a .bin output path")
    values = decode_gain(codes)
    if values.shape != (len(source.vertices),):
        raise ValueError("Expected one gain per mesh vertex")
    data = np.asarray(codes).tobytes()
    result = dict(report, baseSha256=source.sha256, vertices=len(values),
                  bytes=len(data), sha256=sha256(data).hexdigest(), unity=96, codesPerStop=80,
                  gainPercentiles=dict(zip(("p05", "p50", "p95"),
                                           np.percentile(values, [5, 50, 95]).tolist())))
    text = json.dumps(result, allow_nan=False, indent=2)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    path.with_suffix(".json").write_text(text+"\n", encoding="utf-8")
    return result


def load_inputs(base, *, groups=None, pairs=None, sun=None, sky=None):
    """Read optional side inputs in the decoded MVM face and vertex orders."""
    options = {}
    if groups is not None:
        options["groups"] = np.load(groups, allow_pickle=False)
        labels = options["groups"]
        if (not isinstance(labels, np.ndarray) or labels.shape != (len(base.faces),)
                or labels.dtype.kind not in "iu" or labels.min() < -1):
            raise ValueError("Expected a group ID per face in a NumPy array")
    if sun is not None:
        angles = json.loads(Path(sun).read_text(encoding="utf-8"))
        if (not isinstance(angles, dict) or not angles
                or any(not k.isdecimal() or str(int(k)) != k for k in angles)):
            raise ValueError("Expected a mapping from capture group IDs to unit directions")
        options["shadow_directions"] = {int(k): v for k, v in angles.items()}
    if pairs is not None:
        with np.load(pairs, allow_pickle=False) as data:
            fields = ("faces", "cameras", "groups", "luminance")
            options["observations"] = CapturePairs(*(data[k] for k in fields))
    if sky is not None:
        with np.load(sky, allow_pickle=False) as field:
            if field["source"].item() != base.sha256:
                raise ValueError("Sky measurements belong to a different mesh")
            options.update(normals=field["normals"], sky=field["sky"],
                           directions=field["dirs"], visibility=field["visibility"])
    return options


def main(argv=None):
    """Generate a gain field from MVM charts and optional visibility measurements."""
    from .lod import read_base

    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("mesh", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--groups", type=Path, help="Integer .npy group IDs in face order")
    parser.add_argument("--sky", type=Path, help="Visibility .npz bound to the base SHA-256")
    parser.add_argument("--pairs", type=Path, help="Camera pairs with matched linear luminances")
    parser.add_argument("--sun", type=Path, help="JSON mapping of group IDs to sun directions")
    args = parser.parse_args(argv)
    try:
        if ({args.out.resolve(), args.out.with_suffix(".json").resolve()}
                & {p.resolve() for p in (args.mesh, args.groups, args.pairs, args.sun, args.sky)
                   if p is not None}):
            raise ValueError("Select distinct input and output files")
        base = read_base(args.mesh)
        options = load_inputs(base, groups=args.groups, pairs=args.pairs, sun=args.sun, sky=args.sky)
        codes, report = calibrate(base.vertices, base.faces, chart_colors(args.mesh), **options)
        result = write_gain(args.out, base, codes, report)
        print(json.dumps(result, indent=2))
    except (ValueError, OSError, KeyError, TypeError, EOFError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
