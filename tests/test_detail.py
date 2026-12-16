import json

import numpy as np
import pytest
from PIL import Image
from scipy.ndimage import gaussian_filter

from meshsplat import cuda
from meshsplat.detail import PhotoDetail, _combine, _resolve


def _scene(root, relief=.06, masked=False, blank=False, occluded=False, eyes=(-.72, 0., .68)):
    """Ray trace a textured sinusoidal surface with known midpoint curvature."""
    model, photos, masks, depths = [root / k for k in ["sparse/0", "images", "masks", "depths"]]
    for path in (model, photos, masks, depths):
        path.mkdir(parents=True)
    w, h, focal = 288, 154, 225
    (model / "cameras.txt").write_text(f"1 PINHOLE {w} {h} {focal} {focal} {w/2} {h/2}\n")
    pose = []
    y, x = np.mgrid[:h, :w]
    dx, dy = (x+.5-w/2)/focal, (y+.5-h/2)/focal
    for i, eye in enumerate(eyes):
        name = f"{i}.png"
        pose.append(f"{i+1} 1 0 0 0 {-eye} 0 0 1 {name}\n\n")
        z = np.full((h, w), 3.)
        for _ in range(20):
            x0 = eye+dx*z
            z = 3.-relief*np.cos(np.pi*x0/.50)**2
        u, v = eye+dx*z, dy*z
        texture = (115 + 32*np.sin(55*u+11*v) + 21*np.sin(22*u-70*v)
                   + 25*np.cos(31*u+27*v) + 26*np.sin(13*u*v+51*u-42*v))
        if blank:
            texture[:] = 153
        Image.fromarray(np.rint(texture).astype("u1")).save(photos / name)
        mask = np.full((h, w), 255, dtype="u1")
        if masked and i == 2:
            mask[:] = 0
        Image.fromarray(mask).save(masks / name)
        if occluded and i == 0:
            z[:] = 1.
        np.savez(depths / f"{i:06d}.npz", name=name, depth=z[::2, ::2], confidence=np.ones_like(z[::2, ::2]))
    (model / "images.txt").write_text("".join(pose))
    return depths


def _edges(n=24):
    edges = np.zeros((n, 2, 3))
    edges[:, :, 0] = [-.25, .25]
    edges[:, :, 1] = np.linspace(-.4, .4, n)[:, None]
    edges[:, :, 2] = 3.
    return edges, np.tile([0., 0., -1.], (n, 1))


@pytest.fixture(params=["cpu", "cuda"])
def backend(request):
    if request.param == "cuda" and not cuda.available():
        pytest.skip("CUDA unavailable")
    return request.param


@pytest.mark.parametrize("relief", [.06, -.06])
def test_curvature_recovers_both_signs_and_is_independent_of_edge_order(tmp_path, backend, relief):
    depths = _scene(tmp_path, relief)
    e, n = _edges()
    scale, shift = 300., np.array([40., -125., 63.])
    with PhotoDetail.from_scene(tmp_path, depths, backend=backend, scale=scale, offset=shift) as field:
        a, observed = field(1, e*scale+shift, n)
        b, again = field(1, e[::-1, ::-1]*scale+shift, n[::-1])
        np.testing.assert_array_equal(a, b[::-1])
        np.testing.assert_array_equal(observed, again[::-1])
        assert observed.mean() > .65
        assert np.median(np.abs(a[observed]/scale-relief)) < .013
        assert np.max(np.abs(a)) <= scale*.25*.5
        stats = field.stats()["1"]
        assert stats["edges"] == 2*len(e)
        assert stats["supported"] == 2*observed.sum()
        assert stats["moved"] == 2*np.count_nonzero(a)
        assert stats["inferred"] + stats["supported"] == stats["edges"]
    with pytest.raises(RuntimeError, match="closed"):
        field(1, e, n)


@pytest.mark.parametrize("case", ["masked", "blank", "occluded", "rotation"])
def test_unsupported_edges_are_exact_midpoints(tmp_path, backend, case):
    opts = dict(eyes=(0., 0., .7)) if case == "rotation" else {case: True}
    depths = _scene(tmp_path, **opts)
    e, n = _edges()
    with PhotoDetail.from_scene(tmp_path, depths, backend=backend) as field:
        d, good = field(2, e, n)
        assert not good.any()
        assert not d.any()
        assert field.stats()["2"]["inferred"] == len(e)


def test_planar_registration_bias_does_not_create_relief(tmp_path, backend):
    depths = _scene(tmp_path, relief=0.)
    e, n = _edges()
    e[:, :, 2] += .045
    cache = tmp_path / "cache"
    with PhotoDetail.from_scene(tmp_path, depths, cache=cache, backend=backend) as field:
        d, good = field(1, e, n)
        assert good.mean() > .6
        assert np.quantile(np.abs(d), .9) < .008
        # Subpixel-length, degenerate and back-facing edges have no reliable evidence.
        e[:, :, 0] *= .01
        e[0, 1] = e[0, 0]
        assert not field(2, e, n)[1].any()
        assert not field(1, e, -n)[1].any()
        assert field(1, e[:0], n[:0])[0].shape == (0,)
    assert backend == "cuda" or not list(cache.iterdir())


def test_scene_validation_and_error_paths(tmp_path):
    depths = _scene(tmp_path)
    for invalid in (3, 7, 8.5, True):
        with pytest.raises(ValueError, match="fallback_views"):
            PhotoDetail.from_scene(tmp_path, depths, fallback_views=invalid)
    for weight in (0, -1, 1.01, np.nan, np.inf, True, None):
        with pytest.raises(ValueError, match="fallback_weight"):
            PhotoDetail.from_scene(tmp_path, depths, fallback_views=9, fallback_weight=weight)
    with pytest.raises(ValueError, match="requires fallback_views"):
        PhotoDetail.from_scene(tmp_path, depths, fallback_weight=.5)
    with pytest.raises(ValueError, match="scale"):
        PhotoDetail.from_scene(tmp_path, depths, scale=-1)
    with pytest.raises(ValueError, match="backend"):
        PhotoDetail.from_scene(tmp_path, depths, backend="other")
    (depths / "depths.json").write_text(json.dumps(dict(frames=[dict(name="missing")])))
    with pytest.raises(ValueError, match="Incomplete"):
        PhotoDetail.from_scene(tmp_path, depths)
    (depths / "depths.json").unlink()
    with PhotoDetail.from_scene(tmp_path, depths) as field:
        e, n = _edges()
        with pytest.raises(ValueError, match="level"):
            field(0, e, n)
        with pytest.raises(ValueError, match="finite"):
            field(1, e+np.nan, n)
        with pytest.raises(ValueError, match="indices"):
            field(1, e, n, ids=np.arange(len(e)))


def test_ranked_photo_ids_and_visibility(tmp_path, backend):
    depths = _scene(tmp_path, occluded=True)
    e, n = _edges()
    with PhotoDetail.from_scene(tmp_path, depths, backend=backend) as field:
        assert field.names == ("0.png", "1.png", "2.png")
        ranked = field.cameras(e.mean(1), n)
        assert ranked.shape == (len(e), 3)
        assert np.all(ranked == [1, 2, -1])
        assert np.all(field.cameras(e.mean(1), -n) == -1)
        assert field.cameras(e[:0, 0], n[:0]).shape == (0, 3)
        with pytest.raises(ValueError, match="finite"):
            field.cameras(e, n)


def test_paged_cuda_is_independent_of_the_number_of_resident_views(tmp_path):
    if not cuda.available():
        pytest.skip("CUDA unavailable")
    depths = _scene(tmp_path, eyes=(-.61, .18, .72, .0, .81, -.83, .45))
    e, n = _edges()
    expect = []
    for slots in (7, 3):
        with PhotoDetail.from_scene(tmp_path, depths, backend="cuda", cache=tmp_path / "scratch",
                                    camera_budget=slots*288*154*2) as field:
            ranked = field.cameras(e.mean(1), n)
            # Shortlisting three cameras must not page every candidate in
            # once per rank when only three full images fit.
            assert field._device.loads == 7
            expect.append((ranked, *field(1, e, n)))
    assert not list((tmp_path / "scratch").iterdir())
    for actual, expected in zip(*expect):
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("relief,noise_only", [(.06, False), (-.06, False), (0., False), (0., True)])
def test_correlated_sensor_noise_does_not_determine_relief(tmp_path, backend, relief, noise_only):
    eyes = (-.84, -.66, -.38, 0., .31, .53, .76)
    depths = _scene(tmp_path, relief=relief, eyes=eyes)
    rng = np.random.default_rng(453)
    fixed = gaussian_filter(rng.normal(size=(154, 288)), 1.1)
    fixed /= fixed.std()
    for i in range(len(eyes)):
        path = tmp_path / "images" / f"{i}.png"
        with Image.open(path) as image:
            pixels = np.asarray(image, float)
        noise = gaussian_filter(rng.normal(size=fixed.shape), .9)
        noise = .8*noise/noise.std() + .6*fixed
        value = 128 + 30*noise if noise_only else 128+(pixels-128)*(.8+.05*i)+5*noise
        Image.fromarray(np.rint(value.clip(0, 255)).astype("u1")).save(path)
    e, n = _edges(91)
    with PhotoDetail.from_scene(tmp_path, depths, backend=backend) as field:
        off, support = field(1, e, n)
    if noise_only:
        assert not support.any()
        assert not off.any()
    elif relief == 0.:
        assert support.mean() > .8
        assert np.count_nonzero(off) <= 4
        assert np.mean(np.abs(off)) < .002
    else:
        assert support.mean() > .85
        assert np.mean(np.abs(off[support]-relief)) < .009
        assert (off*relief >= 0).all()


def test_additional_baselines_reject_two_corrupt_photos(tmp_path, backend):
    eyes = (-.84, -.66, -.38, 0., .31, .53, .76)
    depths = _scene(tmp_path, eyes=eyes)
    rng = np.random.default_rng(4)
    for i in range(2):
        pixels = rng.integers(0, 255, size=(154, 288), dtype="u1")
        Image.fromarray(pixels).save(tmp_path / "images" / f"{i}.png")
    e, n = _edges(50)
    with PhotoDetail.from_scene(tmp_path, depths, backend=backend, max_views=7) as field:
        off, support = field(1, e, n)
    assert support.mean() > .8
    assert np.median(np.abs(off[support]-.06)) < .01
    assert (off >= 0).all()


def test_synthetic_cuda_reference_agreement(tmp_path):
    if not cuda.available():
        pytest.skip("CUDA unavailable")
    depths = _scene(tmp_path, eyes=(-.84, -.66, -.38, 0., .31, .53, .76))
    e, n = _edges(44)
    with PhotoDetail.from_scene(tmp_path, depths) as ref:
        expected, seen = ref(2, e, n)
    with PhotoDetail.from_scene(tmp_path, depths, backend="cuda") as device:
        actual, observed = device(2, e, n)
    np.testing.assert_array_equal(observed, seen)
    np.testing.assert_allclose(actual, expected, atol=.0002)


def test_named_sweep_manifest_and_confidence_threshold(tmp_path, backend):
    depths = _scene(tmp_path)
    rows = [dict(file=f"{i:06d}.npz", name=f"{i}.png", pixels=144*77) for i in range(3)]
    (depths / "depths.json").write_text(json.dumps(dict(max_side=144, frames=rows)))
    e, n = _edges()
    z = np.full((77, 144), 3., np.float32)
    np.savez(depths / rows[2]["file"], name="2.png", depth=z, confidence=z*.01)
    with PhotoDetail.from_scene(tmp_path, depths, backend=backend) as field:
        assert not field(1, e, n)[1].any()
        assert not field(2, e, n)[1].any()
        ranked = field.cameras(e.mean(1), n)
        assert np.all(ranked[:, 2] == -1)
        assert not (ranked == 2).any()
    # A depth manifest and actual archive must identify the same camera.
    np.savez(depths / rows[2]["file"], name="1.png", depth=z, confidence=z*.3)
    with pytest.raises(ValueError, match="Incorrect depth camera"):
        with PhotoDetail.from_scene(tmp_path, depths, backend=backend) as field:
            field(1, e, n)


def test_estimates_with_greater_scatter_receive_less_weight():
    observations = np.zeros((3, 2, 3), np.float32)
    observations[:, :, 1] = [[.10, .10], [.065, .135], [-.10, .30]]
    disp, reasons = _combine(observations, np.ones(3))
    assert reasons.tolist() == [4, 4, 3]
    assert 0 < disp[1] < disp[0] <= .10
    assert disp[2] == 0


@pytest.mark.parametrize("relief", [.06, -.06, 0.])
def test_curvature_profiles_recover_opposing_registration_bias(tmp_path, backend, relief):
    depths = _scene(tmp_path, relief=relief)
    # Shifting the left and right photos in the same image direction biases
    # the two stereo depth estimates in opposite directions. The offset
    # cancels within each complete profile.
    for i in (0, 2):
        path = tmp_path / "images" / f"{i}.png"
        with Image.open(path) as image:
            shifted = np.roll(np.asarray(image), 2, axis=1)
        Image.fromarray(shifted).save(path)
    edges, normals = _edges(50)
    with PhotoDetail.from_scene(tmp_path, depths, backend=backend) as field:
        old, before = field(1, edges, normals)
    with PhotoDetail.from_scene(tmp_path, depths, backend=backend, paired_curvature=True) as field:
        delta, supported = field(1, edges, normals)
        stats = field.stats()["1"]["paired_curvature"]
    np.testing.assert_array_equal(old[before], delta[before])
    added = supported & ~before
    assert stats["supported"] == added.sum() > 40
    assert stats["moved"] == np.count_nonzero(delta[added])
    if relief:
        assert np.mean(np.abs(delta[added]-relief)) < .65*abs(relief)
        assert np.all(delta[added]*relief > 0)
    else:
        assert not delta.any()


def test_pairs_require_complete_profiles_reject_outliers_and_preserve_existing_zeros():
    # Both camera triples are needed. No endpoint borrowing or duplication.
    profiles = np.array([
        [[.2, .3, .2], [-.2, -.1, -.2], [.5, .1, .5]],
        [[.2, .3, .2], [-.2, -.1, np.nan], [np.nan, .3, .2]],
        [[.2, .3, .2], [-.2, -.3, -.2], [np.nan]*3],
        [[.2, .52, .2], [-.2, .12, -.2], [np.nan]*3],
        [[0., 0., 0.], [0., 0., 0.], [.4, .5, .4]],
    ], dtype=np.float32)
    stats = np.zeros(4, int)
    choice = np.broadcast_to(np.arange(4), (len(profiles), 4))
    delta, reason = _resolve(profiles, np.ones(len(profiles)), choice,
                             None, np.zeros(4, int), paired=stats)
    np.testing.assert_allclose(delta, [.05, 0., 0., 0., 0.], atol=1.e-6)
    np.testing.assert_array_equal(reason == 4, [True, False, False, False, True])
    assert stats.tolist() == [4, 3, 1, 1]


def test_expansion_never_recounts_a_match_or_changes_a_measured_zero():
    matches = np.zeros((5, 2, 3), np.float32)
    matches[1, :, 1] = .12
    matches[2:, 0, 1] = .10
    matches[2:, 1] = np.nan
    choice = np.tile(np.arange(5), (5, 1))
    choice[3, 4] = -1
    choice[4, 3:] = -1
    attempts = []

    def extend(rows):
        attempts.append(rows.tolist())
        # Only edge two gets a second vote. Edge three still has just one
        # good baseline, even though it occurred in the first pass.
        tail = np.full((len(rows), 2, 3), np.nan, np.float32)
        tail[0, 0] = [0., .10, 0.]
        return tail

    count = np.zeros(4, int)
    original, _ = _combine(matches, np.ones(5))
    offsets, reason = _resolve(matches, np.ones(5), choice, extend, count)
    assert attempts == [[2, 3]]
    assert count.tolist() == [2, 3, 1, 1]
    assert reason.tolist() == [4, 4, 4, 2, 2]
    np.testing.assert_array_equal(offsets[:2], original[:2])
    assert offsets[0] == 0 and offsets[1] > 0 and offsets[2] > 0
    assert not offsets[3:].any()
    reduced, again = _resolve(matches, np.ones(5), choice, extend, np.zeros(4, int), .5)
    np.testing.assert_array_equal(again, reason)
    np.testing.assert_array_equal(reduced[:2], original[:2])
    assert reduced[2] == offsets[2] * .5
    assert not reduced[3:].any()


def test_extra_baselines_recover_curvature_only_where_initial_fit_failed(tmp_path, backend):
    eyes = (-.84, -.66, -.38, 0., .31, .53, .76)
    depths = _scene(tmp_path, eyes=eyes)
    # A low-contrast image passes the mask and depth gates but its patches
    # cannot constrain the fit. More distant ranks remain well exposed.
    Image.new("L", (288, 154), 125).save(tmp_path / "images" / "0.png")
    e, n = _edges(57)
    runs = []
    for width, fallback in ((3, None), (7, None), (3, 7)):
        with PhotoDetail.from_scene(tmp_path, depths, backend=backend,
                                    camera_budget=3*288*154*2, max_views=width,
                                    fallback_views=fallback) as detail:
            runs.append(detail(1, e, n))
            report = detail.stats()["1"]
            if fallback is None:
                assert "fallback" not in report
    (base, known), (wide, supported), (recovered, final) = runs
    np.testing.assert_array_equal(final, known | supported)
    np.testing.assert_array_equal(recovered, np.where(known, base, wide))
    added = final & ~known
    assert added.mean() > .6
    assert np.median(np.abs(recovered[added]-.06)) < .01
    stats = report["fallback"]
    assert stats["supported"] == added.sum()
    assert stats["moved"] == np.count_nonzero(recovered[added])
    assert stats["supported"] <= stats["edges"] <= (~known).sum()
    assert stats["edges"] <= stats["additional_baselines"] <= stats["edges"] * 4
    with PhotoDetail.from_scene(tmp_path, depths, backend=backend,
                                max_views=3, fallback_views=7, fallback_weight=.5) as detail:
        shrunk, seen = detail(1, e, n)
        np.testing.assert_array_equal(seen, final)
        np.testing.assert_array_equal(shrunk, np.where(added, .5*recovered, recovered))
        assert detail.stats()["1"]["fallback"] == stats


def test_repeated_pose_cannot_supply_additional_support(tmp_path, backend):
    depths = _scene(tmp_path, eyes=(0., .72, -.72, -.72, .72, 0.))
    Image.new("L", (288, 154), 120).save(tmp_path / "images" / "1.png")
    with PhotoDetail.from_scene(tmp_path, depths, backend=backend,
                                max_views=3, fallback_views=13) as detail:
        values, support = detail(2, *_edges())
        assert not support.any()
        assert not values.any()
        assert not any(detail.stats()["2"]["fallback"].values())


def test_fallback_cannot_turn_flat_or_textureless_views_into_relief(tmp_path, backend):
    eyes = (-.84, -.66, -.38, 0., .31, .53, .76)
    depths = _scene(tmp_path, relief=0., eyes=eyes)
    Image.new("L", (288, 154), 125).save(tmp_path / "images" / "0.png")
    with PhotoDetail.from_scene(tmp_path, depths, backend=backend, max_views=3,
                                fallback_views=13, fallback_weight=.5) as detail:
        offset, support = detail(1, *_edges(60))
        stats = detail.stats()["1"]["fallback"]
        assert stats["supported"] > 30
        assert support.sum() >= stats["supported"]
        assert np.mean(np.abs(offset)) < .001
    for path in (tmp_path / "images").glob("*.png"):
        Image.new("L", (288, 154), 125).save(path)
    with PhotoDetail.from_scene(tmp_path, depths, backend=backend, max_views=3,
                                fallback_views=13, fallback_weight=.5) as detail:
        offset, support = detail(1, *_edges(60))
        assert detail.stats()["1"]["fallback"]["additional_baselines"] > 0
        assert not support.any() and not offset.any()


def test_alternate_resolution_preserves_framing_and_requires_masks(tmp_path):
    depths = _scene(tmp_path)
    alternate = tmp_path / "alternate"
    (alternate / "images").mkdir(parents=True)
    for path in (tmp_path / "images").glob("*.png"):
        with Image.open(path) as im:
            im.resize((360, 193)).save(alternate / "images" / path.name)
    with pytest.raises(ValueError, match="corresponding masks"):
        PhotoDetail.from_scene(tmp_path, depths, photo_root=alternate)
    (alternate / "masks").mkdir()
    for path in (tmp_path / "masks").glob("*.png"):
        with Image.open(path) as im:
            im.resize((360, 193)).save(alternate / "masks" / path.name)
    e, n = _edges(24)
    with PhotoDetail.from_scene(tmp_path, depths, photo_root=alternate) as field:
        assert np.all(field.cameras(e.mean(1), n) >= 0)
        values, support = field(1, e, n)
        assert support.mean() > .5
        assert np.median(np.abs(values[support]-.06)) < .015
    Image.new("L", (360, 120)).save(alternate / "images" / "0.png")
    with pytest.raises(ValueError, match="aspect ratio"):
        PhotoDetail.from_scene(tmp_path, depths, photo_root=alternate)


@pytest.mark.parametrize("relief", [0., .06, -.06])
def test_second_scale_only_moves_previously_unresolved_edges(tmp_path, backend, relief):
    depths = _scene(tmp_path, relief=relief)
    # The smaller version of the same image lacks detail in part of the scene.
    low = tmp_path / "small"
    for folder in ("images", "masks"):
        (low / folder).mkdir(parents=True)
        for name in (tmp_path / folder).glob("*.png"):
            with Image.open(name) as im:
                data = np.asarray(im.resize((144, 77))).copy()
            if folder == "images":
                data[:35] = 127
            Image.fromarray(data).save(low / folder / name.name)
    e, n = _edges(60)
    cache = tmp_path / "cache"
    options = dict(backend=backend, cache=cache, paired_curvature=True)
    with PhotoDetail.from_scene(tmp_path, depths, photo_root=low, **options) as a:
        primary, seen = a(2, e, n)
    with PhotoDetail.from_scene(tmp_path, depths, **options) as b:
        high, known = b(2, e, n)
    with PhotoDetail.from_scene(tmp_path, depths, photo_root=low, fallback_photo_root=tmp_path,
                                fallback_image_size=288, **options) as combined:
        offsets, supported = combined(2, e, n)
        stats = combined.stats()["2"]
        extra = stats["higher_resolution"]
        assert extra["edges"] == (~seen).sum()
        assert extra["supported"] == (known & ~seen).sum() > 10
        assert seen.sum() > 5
        assert stats["supported"] == supported.sum()
        assert extra["moved"] == np.count_nonzero(high[~seen])
        np.testing.assert_array_equal(seen | known, supported)
        np.testing.assert_array_equal(offsets, np.where(seen, primary, .5*high))
        if not relief:
            assert not offsets.any()
        if backend == "cuda":
            banks = (combined._device, combined._higher._device)
            assert sum(b.luma.nbytes+b.depth.nbytes for b in banks) <= 320 << 20
    assert not list(cache.iterdir())


def test_invalid_secondary_image_settings_do_not_leak_scratch(tmp_path):
    depths = _scene(tmp_path)
    cache = tmp_path / "scratch"
    with pytest.raises(ValueError, match="fallback photo root"):
        PhotoDetail.from_scene(tmp_path, depths, fallback_image_size=288)
    with pytest.raises(ValueError, match="higher resolution"):
        PhotoDetail.from_scene(tmp_path, depths, fallback_photo_root=tmp_path, cache=cache)
    assert not list(cache.iterdir())
    with pytest.raises(ValueError, match="paired_curvature"):
        PhotoDetail.from_scene(tmp_path, depths, paired_curvature="yes")
    with pytest.raises(ValueError, match="alternate_primary"):
        PhotoDetail.from_scene(tmp_path, depths, alternate_primary="yes")
    with pytest.raises(ValueError, match="midpoint_consensus"):
        PhotoDetail.from_scene(tmp_path, depths, midpoint_consensus="yes")


@pytest.mark.parametrize("relief", [.06, -.06, 0.])
def test_alternate_primary_recovers_occluded_reference_only_where_needed(tmp_path, backend, relief):
    # The central view has the best incidence but loses all texture in a
    # band. A nearby repeated view must not act as the alternate primary.
    eyes = (-.84, -.66, -.38, 0., .01, .31, .53, .76)
    depths = _scene(tmp_path, relief=relief, eyes=eyes)
    for i in (3, 4):
        path = tmp_path / "images" / f"{i}.png"
        with Image.open(path) as image:
            pixels = np.array(image)
        pixels[:77] = 125
        Image.fromarray(pixels).save(path)
    edges, normals = _edges(71)
    options = dict(backend=backend, max_views=4, fallback_views=7,
                   paired_curvature=True, camera_budget=3*288*154*2)
    with PhotoDetail.from_scene(tmp_path, depths, **options) as provider:
        old, known = provider(1, edges, normals)
        assert "alternate_primary" not in provider.stats()["1"]
    with PhotoDetail.from_scene(tmp_path, depths, **options, alternate_primary=True) as provider:
        offset, observed = provider(1, edges, normals)
        repeat, seen = provider(2, edges[::-1, ::-1], normals[::-1])
        report = provider.stats()["1"]
    np.testing.assert_array_equal(repeat[::-1], offset)
    np.testing.assert_array_equal(seen[::-1], observed)
    np.testing.assert_array_equal(offset[known], old[known])
    assert known.sum() > 15 and observed[known].all()
    rescued = observed & ~known
    assert rescued.sum() > 15
    stats = report["alternate_primary"]
    assert stats["edges"] == (~known).sum()
    assert stats["eligible"] >= stats["supported"] == rescued.sum()
    assert stats["moved"] == np.count_nonzero(offset[rescued])
    assert report["supported"] == observed.sum()
    assert report["moved"] == np.count_nonzero(offset)
    if relief:
        assert np.all(offset[rescued]*relief >= 0)
        assert np.median(np.abs(offset[rescued]-.5*relief)) < .01
    else:
        assert not offset[rescued].any()


def test_alternate_primary_rejects_aliases_and_insufficient_independent_views(tmp_path, backend):
    # Excluding the failed center and its neighbors leaves only two
    # directions. Neither the old reference nor its aliases can vote.
    depths = _scene(tmp_path, eyes=(0., 0., .04, -.8, .68))
    Image.new("L", (288, 154), 125).save(tmp_path / "images" / "0.png")
    edges, normals = _edges()
    with PhotoDetail.from_scene(tmp_path, depths, backend=backend, alternate_primary=True) as field:
        offset, observed = field(1, edges, normals)
        assert not observed.any() and not offset.any()
        assert field.stats()["1"]["alternate_primary"] == {
            "edges": len(edges), "eligible": 0, "supported": 0, "moved": 0}


@pytest.mark.parametrize("relief", [.06, -.06, 0.])
def test_midpoints_use_extra_baselines_when_endpoint_masks_fail(tmp_path, backend, relief):
    eyes = (-.84, -.66, -.38, 0., .31, .53, .76)
    depths = _scene(tmp_path, relief=relief, eyes=eyes)
    # Each camera sees the center of the curve but not either endpoint.
    for i, eye in enumerate(eyes):
        x = 144 - 225*eye/3
        mask = np.abs(np.arange(288)+.5-x) < 11
        Image.fromarray(np.broadcast_to(mask.astype("u1")*255, (154, 288))).save(
            tmp_path / "masks" / f"{i}.png")
    edges, normals = _edges(64)
    options = dict(backend=backend, max_views=3, fallback_views=7,
                   paired_curvature=True, alternate_primary=True, camera_budget=3*288*154*2)
    with PhotoDetail.from_scene(tmp_path, depths, **options) as provider:
        assert not provider(1, edges, normals)[1].any()
        assert "midpoint_consensus" not in provider.stats()["1"]
    with PhotoDetail.from_scene(tmp_path, depths, **options, midpoint_consensus=True) as provider:
        delta, seen = provider(1, edges, normals)
        report = provider.stats()["1"]
    assert report["midpoint_consensus"] == {
        "pending": len(edges), "selected": int(seen.sum()), "moved": int(np.count_nonzero(delta))}
    assert report["supported"] == seen.sum()
    assert report["alternate_primary"]["supported"] == 0
    if relief:
        assert seen.mean() > .65
        assert np.all(delta[seen]*relief > 0)
        assert np.median(np.abs(delta[seen]-.7*relief)) < .009
    else:
        assert not seen.any() and not delta.any()


def test_midpoint_precedence_and_units_with_all_retries(tmp_path, monkeypatch):
    # Give each of the six edges a different winning evidence source. A
    # deferred candidate must not change which edges reach the later passes.
    depths = _scene(tmp_path, eyes=(-.84, -.66, -.38, 0., .31, .53, .76))
    edges, normals = _edges(6)
    calls = []

    def match(bank, segment, norm, lengths, views, width, primary, extra, weight, paired,
              *, anchors=None, exclude=None, candidates=None):
        n = len(segment)
        calls.append(n)
        code = np.full(n, 2, np.uint8)
        result = np.zeros(n)
        code[0] = 4
        if bank.layout[0, 1] == 144:
            # First measurement is a supported zero, with low-resolution
            # midpoint proposals for all remaining rows.
            candidates[1:] = .011
        elif exclude is None:
            anchors[:] = 3
            result[0] = .08
            candidates[1:3] = .022
        else:
            assert (exclude == 3).all()
            result[0] = .08
            candidates[1:3] = .033
        return result, code

    monkeypatch.setattr("meshsplat.detail._cpu", match)
    with PhotoDetail.from_scene(tmp_path, depths, scale=10., max_image_size=144,
                                fallback_photo_root=tmp_path, fallback_image_size=288,
                                alternate_primary=True, midpoint_consensus=True) as provider:
        delta, seen = provider(1, 10*edges, normals)
        stats = provider.stats()["1"]
    assert calls == [6, 5, 4]
    assert seen.all()
    np.testing.assert_allclose(delta, 10*np.array([0., .04, .02, .022, .033, .011]))
    assert stats["midpoint_consensus"] == {"pending": 3, "selected": 3, "moved": 3}
    assert stats["alternate_primary"] == {"edges": 4, "eligible": 4, "supported": 1, "moved": 1}
    assert stats["higher_resolution"]["supported"] == 2


def test_midpoint_votes_are_never_pooled_across_scales(tmp_path, backend):
    # Even two successful matches at both image sizes are only two physical
    # baselines. A missing endpoint prevents ordinary curvature recovery.
    eyes = (-.72, 0., .68)
    depths = _scene(tmp_path, eyes=eyes)
    for i, eye in enumerate(eyes):
        x = 144 - 225*eye/3
        mask = np.abs(np.arange(288)+.5-x) < 11
        Image.fromarray(np.broadcast_to(mask.astype("u1")*255, (154, 288))).save(
            tmp_path / "masks" / f"{i}.png")
    edges, normals = _edges()
    with PhotoDetail.from_scene(tmp_path, depths, backend=backend, max_image_size=144,
                                fallback_photo_root=tmp_path, midpoint_consensus=True,
                                alternate_primary=True) as provider:
        delta, seen = provider(2, edges, normals)
        stats = provider.stats()["2"]
    assert not seen.any() and not delta.any()
    assert stats["higher_resolution"]["edges"] == len(edges)
    assert stats["alternate_primary"]["edges"] == 0
    assert stats["midpoint_consensus"] == {"pending": len(edges), "selected": 0, "moved": 0}
