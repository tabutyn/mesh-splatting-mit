import hashlib
import json
from datetime import datetime, timedelta, timezone

import numpy as np
from PIL import Image
import pytest

from meshsplat.bake_export import Surface
from meshsplat.core import Mesh
from meshsplat.illumination import (CapturePairs, Lighting, _Visibility, _blend_boundaries,
                                    _conservative_weight, calibrate, chart_colors,
                                    compensate_chroma, decode_gain, encode_gain, main,
                                    sun_direction, transfer_gain, write_gain)
from meshsplat.lod import read_base
from meshsplat.webmesh import pack


def _unit(a):
    return a/np.linalg.norm(a, axis=-1, keepdims=True)


def _panels(side=64):
    # Small oriented diffuse targets with known lighting. Each target has
    # its own three vertices so its true normal is unambiguous.
    rng = np.random.default_rng(2605)
    x, z = np.mgrid[:side, :side].reshape(2, -1)
    mid = np.column_stack((x, x*0, z))
    n = rng.normal(size=mid.shape)
    n[:, 1] = np.abs(n[:, 1])
    n = _unit(n)
    u = _unit(np.cross(n, [1., 0., 0.]))
    v = np.cross(n, u)
    p = mid-(u+v)*.15
    points = np.stack((p, p+.45*u, p+.45*v), axis=1).reshape(-1, 3)
    faces = np.arange(len(points)).reshape(-1, 3)
    light = _unit(np.array([.43, .65, .63]))
    return points, faces, n, light


def _triangle_surface(path):
    v = np.array([[0., 0., 0.], [1., 0., 0.], [0., 0., 1.], [1., 0., 1.]])
    surface = Surface(Mesh(v, [[0, 2, 3], [0, 3, 1]]), 4, [])
    surface.textures = [Image.new("RGB", (w, h), (100, 100, 100))
                        for _, _, w, h in surface.charts()]
    pack(surface, path)
    return read_base(path)


def test_recovers_known_sun_and_preserves_albedo_in_linear_light():
    v, f, n, source = _panels()
    albedo = np.array([.25, .18, .09])
    intensity = .4 + .6*np.maximum(0., n@source)
    colors = intensity[:, None]*albedo
    code, report = calibrate(v, f, colors)
    model = report["groups"]["pooled"]
    assert np.dot(model["light"]["direction"], source) > .999
    assert abs(model["light"]["direct"]-.6) < .01
    assert model["strength"] == pytest.approx(1.)
    val = report["validation"]
    assert val["pairs"] > 500 and val["corrected"] < .01*val["original"]
    corrected = colors*decode_gain(code)[f].mean(1, keepdims=True)
    np.testing.assert_allclose(corrected/np.median(corrected, axis=0), 1., atol=.01)
    np.testing.assert_allclose(corrected[:, 0]/corrected[:, 1], albedo[0]/albedo[1])


def test_occluded_panels_use_sky_and_visibility_without_inventing_contrast():
    v, f, n, source = _panels()
    rng = np.random.default_rng(220)
    vis = (rng.random(len(f)) > .33).astype(np.uint8)
    sky = rng.uniform(.12, 1., len(f))
    light = Lighting(.31, .29, .4, tuple(source), .84)
    s = light.irradiance(n, sky, vis)
    colors = s[:, None]*np.array([.36, .31, .26])
    visible = np.repeat(vis, 3)[:, None]
    normals = np.repeat(n, 3, axis=0)
    opts = dict(sky=np.repeat(sky, 3), normals=normals)
    code, report = calibrate(v, f, colors, directions=source[None], visibility=visible, **opts)
    _, without = calibrate(v, f, colors, **opts)
    model = report["groups"]["pooled"]["light"]
    assert model["cast"] > .7
    assert report["validation"]["corrected"] < .15*without["validation"]["corrected"]
    flat, _ = calibrate(v, f, np.full_like(colors, .24), directions=source[None],
                        visibility=visible, **opts)
    np.testing.assert_array_equal(flat, 96)
    assert np.ptp(code) > 50


@pytest.mark.parametrize("visibility", [0, 1])
def test_constant_visibility_does_not_invent_a_cast_fraction(visibility):
    v, f, n, source = _panels(32)
    colors = (.41+.59*(n@source).clip(0., 1.))[:, None]*np.array([.17, .21, .23])
    _, report = calibrate(v, f, colors, normals=np.repeat(n, 3, axis=0),
                          directions=source[None], sky=np.ones(len(v), np.uint8),
                          visibility=np.full((len(v), 1), visibility, np.uint8))
    fit = report["groups"]["pooled"]["light"]
    assert fit["cast"] == 0. and fit["sky"] == 0.
    assert fit["direct"] == pytest.approx(.59, abs=.01)


@pytest.mark.parametrize("seed", [27, 53, 66])
def test_random_albedo_with_few_independent_cells_preserves_original(seed):
    v, f, _, _ = _panels(24)
    rng = np.random.default_rng(seed)
    y = np.minimum(1., .2*np.exp(rng.normal(0., .45, (len(f), 1))))
    code, report = calibrate(v, f, y*np.ones(3))
    assert report["groups"]["pooled"]["strength"] == 0.
    np.testing.assert_array_equal(code, 96)
    assert report["validation"]["original"] == report["validation"]["corrected"]


def test_identical_cameras_under_one_sky_reject_spurious_group_changes():
    v, f, n, source = _panels(76)
    group = np.arange(len(f)) % 2
    other = source*np.array([-1., 1., 1.])
    factors = np.where(group == 0, n@source, n@other)
    rgb = (.48+.52*factors.clip(0., 1.))[:, None]*np.array([.15, .25, .19])
    # Independent repeated measurements disagree with the apparent
    # difference in light sources. Only a constant exposure offset remains.
    ids = np.arange(len(f))
    camera = (ids//2) % 10
    y = .13+.1*n[:, 1]
    records = CapturePairs(ids, np.c_[camera, camera+10], np.c_[group*0, group*0+1],
                           np.c_[y, y*1.15])
    code, report = calibrate(v, f, rgb, groups=group, observations=records)
    checks = report["crossView"]
    assert checks["validation"] > 128
    assert checks["groupWeight"] == 0.
    assert checks["corrected"] < checks["unshrunk"]
    assert code.shape == (len(v),)


def test_genuine_change_between_capture_groups_predicts_held_out_views():
    v, f, n, source = _panels(76)
    ids = np.arange(len(f))
    group = ids % 2
    y = .15 + .25*np.maximum(0., n@np.stack((source, source*[-1., 1., 1.])).T)
    rgb = np.repeat(y[ids, group, None], 3, axis=1)
    cam = (ids//2) % 12
    observations = CapturePairs(ids, np.c_[cam, cam+12], np.c_[group*0, group*0+1], y)
    _, report = calibrate(v, f, rgb, groups=group, observations=observations)
    checks = report["crossView"]
    assert checks["groupWeight"] == 1.
    assert checks["corrected"] < .005*checks["original"]
    invalid = CapturePairs(ids, np.c_[cam, cam], observations.groups, y)
    with pytest.raises(ValueError, match="paired camera"):
        calibrate(v, f, rgb, groups=group, observations=invalid)


def test_visibility_layout_is_little_endian_and_exact_rays_win():
    theta = np.arange(10)*.3
    dirs = np.stack((np.cos(theta), np.sin(theta), theta*0), axis=1)
    obs = _Visibility(dirs, np.array([[0x80, 0x01], [0x01, 0x02]], dtype=np.uint8))
    for i in (0, 7, 8, 9):
        row = obs.sample(np.array([0, 1]), dirs[i])
        np.testing.assert_array_equal(row, [i in (7, 8), i in (0, 9)])


def test_solar_frame_time_offsets_and_below_horizon():
    when = datetime(2024, 3, 20, 12, tzinfo=timezone.utc)
    overhead = sun_direction(0., 0., when)
    assert overhead[1] > .999
    morning = sun_direction(0., 0., when-timedelta(hours=6))
    assert morning[0] > .999
    assert sun_direction(0., 0., when+timedelta(hours=12))[1] < -.999
    south = sun_direction(50., 0., when)
    assert south[2] > .75 and south[1] > .6
    other_zone = when.astimezone(timezone(timedelta(hours=-3, minutes=-30)))
    np.testing.assert_allclose(sun_direction(50., 0., other_zone), south)
    with pytest.raises(ValueError, match="timezone"):
        sun_direction(0., 0., when.replace(tzinfo=None))
    with pytest.raises(ValueError, match="latitude"):
        sun_direction(91., 0., when)


def test_known_cast_direction_can_differ_from_broad_illumination():
    v, f, n, source = _panels()
    rng = np.random.default_rng(93)
    vis = rng.integers(0, 2, len(f), dtype=np.uint8)
    direction = _unit(np.array([-.57, .82, .05]))
    light = Lighting(.39, .11, .50, tuple(source), .81, tuple(direction))
    sky = .5*(1+n[:, 1])
    colors = light.irradiance(n, sky, vis)[:, None]*np.array([.4, .2, .16])
    rays = np.stack((source, direction))
    packed = np.repeat(1+2*vis, 3)[:, None]
    kwargs = dict(normals=np.repeat(n, 3, axis=0), directions=rays, visibility=packed)
    _, free = calibrate(v, f, colors, **kwargs)
    _, controlled = calibrate(v, f, colors, shadow_directions={0: direction}, **kwargs)
    field = controlled["groups"]["pooled"]["light"]
    np.testing.assert_allclose(field["shadow_direction"], direction)
    assert np.dot(field["direction"], source) > .95
    assert controlled["validation"]["corrected"] < free["validation"]["corrected"]*.15
    with pytest.raises(ValueError, match="horizon"):
        calibrate(v, f, colors, shadow_directions={0: -direction}, **kwargs)
    with pytest.raises(ValueError, match="visibility"):
        calibrate(v, f, colors, shadow_directions={0: direction})


def test_blending_is_local_and_preserves_opposing_surface():
    f = np.array([[0, 1, 2], [2, 1, 3], [4, 5, 6]])
    n = np.tile([0., 1., 0.], (7, 1))
    n[3] *= -1.
    extra = np.array([.5, 0., 0., -1., .5, 0., 0.])
    value = _blend_boundaries(f, n, np.ones(7), np.arange(7) == 0, extra)
    assert 0. < value[1] < value[0] < extra[0]
    np.testing.assert_array_equal(value[3:], extra[3:])


def test_cluster_uncertainty_is_invariant_to_copying_same_observations():
    rng = np.random.default_rng(31)
    keys = np.repeat(np.arange(16), 12)
    e = rng.standard_normal(len(keys))
    estimates = e[:, None] + np.linspace(0., 1., 5)*rng.normal(size=(len(keys), 1))
    a = _conservative_weight(estimates, keys)
    b = _conservative_weight(np.repeat(estimates, 10, axis=0), np.repeat(keys, 10))
    assert a == b == 0


def test_cross_camera_weight_is_stable_under_small_measurement_changes():
    rng = np.random.default_rng(17)
    keys = np.repeat(np.arange(60), 18)
    slopes = rng.normal(size=len(keys))
    noise = rng.normal(0., .06, len(keys))
    def choose(amount):
        trials = (np.linspace(0., 1., 9)-amount)*slopes[:, None]+noise[:, None]
        return _conservative_weight(trials, keys)
    a, b = choose(.622), choose(.628)
    assert .5 < a < b < .7 and b-a < .02


def test_color_estimate_requires_cast_support_and_preserves_luminance():
    v, f, n, source = _panels(128)
    rng = np.random.default_rng(220)
    visible = (rng.random(len(f)) > .33).astype(np.uint8)
    sky = rng.uniform(.12, 1., len(f))
    source_model = Lighting(.36, .19, .45, tuple(source), .87)
    light = source_model.irradiance(n, sky, visible)
    stops = np.log2(np.median(light)/light)
    a, b = np.array([.13, -.14]), np.array([-.03, .06])
    shift = stops[:, None]*a+(sky[:, None]-.7)*b
    rgb = np.tile([.14, .20, .19], (len(f), 1))
    rgb[:, (0, 2)] *= np.exp2(-shift)
    luma = np.array([.2126, .7152, .0722])
    rgb *= (.2*light/(rgb@luma))[:, None]
    options = dict(normals=np.repeat(n, 3, axis=0), sky=np.repeat(sky, 3),
                   directions=source[None], visibility=np.repeat(visible, 3)[:, None])
    scalar, basic = calibrate(v, f, rgb, **options)
    code, report = calibrate(v, f, rgb, **options, chroma=True)
    np.testing.assert_array_equal(code, scalar)
    assert "chroma" not in basic
    chroma = report["chroma"]
    assert chroma["enabled"] and chroma["validation"]["cast"]["supported"]
    np.testing.assert_allclose(chroma["gainChroma"], a, atol=.005)
    np.testing.assert_allclose(chroma["skyChroma"], b, atol=.005)
    g = np.log2(decode_gain(code)[f].mean(1))
    out = compensate_chroma(rgb, g, sky, chroma["gainChroma"], chroma["skyChroma"])
    np.testing.assert_allclose(out@luma, rgb@luma, atol=1.e-12)
    assert np.std(np.log2(out[:, 2]/out[:, 0])) < .04*np.std(np.log2(rgb[:, 2]/rgb[:, 0]))
    # Variation in broad light alone cannot justify a shadow-specific hue.
    options["visibility"] = np.ones_like(options["visibility"])
    _, unsupported = calibrate(v, f, rgb, **options, chroma=True)
    assert not unsupported["chroma"]["enabled"]


def test_chroma_highlights_low_signal_and_original_are_unchanged():
    colors = np.array([[.91, .97, 1.], [.0005, .0001, .0008], [.1, .17, .2]])
    opts = (np.full(3, .55), np.zeros(3), [.2, -.18], [.07, -.02])
    np.testing.assert_array_equal(compensate_chroma(colors, *opts, strength=0.), colors)
    changed = compensate_chroma(colors, *opts)
    np.testing.assert_array_equal(changed[:2], colors[:2])
    assert changed[2, 0] > colors[2, 0] and changed[2, 2] < colors[2, 2]
    with pytest.raises(ValueError, match="chroma"):
        compensate_chroma(colors, *opts[:2], [.26, -.18], opts[-1])


def test_gain_bounds_and_projection_avoid_opposite_or_distant_surfaces():
    codes = encode_gain(np.array([-20., -.5, 0., .5, 20.]))
    assert codes.tolist() == [16, 56, 96, 136, 216]
    np.testing.assert_allclose(decode_gain(codes), np.exp2([-1., -.5, 0., .5, 1.5]), rtol=1.e-6)
    n = np.array([[0., 1., 0.], [0., -1., 0.]])
    x = np.zeros((2, 3))
    data = transfer_gain(x, n, codes[[1, 3]], np.vstack((x, [1., 2., 3.])),
                         np.vstack((n, n[0])), np.full(3, .1))
    np.testing.assert_array_equal(data, [56, 136, 96])
    with pytest.raises(ValueError, match="finite"):
        encode_gain([np.nan])
    with pytest.raises(ValueError, match="encoded"):
        decode_gain(np.array([0], np.uint8))


def test_chart_mean_and_command_bind_output_to_base(tmp_path):
    path = tmp_path/"test.mvm"
    base = _triangle_surface(path)
    colors = chart_colors(path)
    np.testing.assert_allclose(colors, ((100/255+.055)/1.055)**2.4, atol=.008)
    out = tmp_path/"lighting.bin"
    main([str(path), "--out", str(out)])
    report = json.loads(out.with_suffix(".json").read_bytes())
    assert report["baseSha256"] == base.sha256
    assert report["sha256"] == hashlib.sha256(out.read_bytes()).hexdigest()
    assert report["vertices"] == len(base.vertices)
    assert out.read_bytes() == bytes([96])*len(base.vertices)
    np.savez(tmp_path/"wrong.npz", source="0"*64)
    with pytest.raises(SystemExit):
        main([str(path), "--out", str(out), "--sky", str(tmp_path/"wrong.npz")])
    with pytest.raises(ValueError, match="vertex"):
        write_gain(out, base, np.array([96], np.uint8), {})


@pytest.mark.parametrize("kwargs", [
    dict(normals=np.zeros((3, 3))),
    dict(sky=np.array([-1., 0., 0.])),
    dict(groups=np.array([-2])),
    dict(directions=np.array([[0., 1., 0.]])),
    dict(visibility=np.zeros((3, 1), np.uint8)),
    dict(max_samples=0),
    dict(sky=np.array(["0", "1", "1"])),
    dict(observations=[]),
])
def test_invalid_measurements(kwargs):
    with pytest.raises(ValueError):
        calibrate(np.eye(3), [[0, 1, 2]], [[.5, .5, .5]], **kwargs)
