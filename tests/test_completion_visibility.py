"""Small controls for visibility, depth evidence and rim continuity."""
import numpy as np

from meshsplat.completion import Search, _sampler, find_gaps, measure, solve, triangulate
from meshsplat.core import Camera, View


def _camera(dx=0., n=64):
    # At Z=2 the chosen translation induces dx pixels of horizontal disparity.
    return Camera(n, n, n, n, n/2, n/2, np.eye(3), [-dx*2/n, 0., 0.])


def _search(gap, unit=2/64):
    prior = np.full(gap.shape, 2.)
    roi = tuple(slice(0, n) for n in gap.shape)
    return Search(np.where(gap, 0., prior), gap, prior, roi, unit)


def _hole():
    mask = np.zeros((64, 64), bool)
    mask[26:38, 26:38] = True
    return _search(mask)


def _supports(image, shifts):
    return [View(f"view-{i}", _camera(dx), np.roll(image, -dx, axis=1))
            for i, dx in enumerate(shifts)]


def test_masked_rim_cannot_supply_depth_or_anchor_colors():
    gap = _hole().mask
    image = np.random.default_rng(3).uniform(.1, .8, (64, 64, 3)).astype("f")
    image[~gap] = [1., 0., 1.]
    view = View("ref", _camera(), image, gap.copy())
    depth = np.where(gap, 0., 2.)
    assert find_gaps(view, depth) is None
    z = np.full_like(depth, 2.)
    assert triangulate(view, z, gap, gap) is None
    assert triangulate(view, z, ~gap, ~gap) is None
    # Expose one real side of the rim. The other three, even if nearer
    # to a ray or at a different depth, cannot contribute.
    view.mask[26:38, 25] = True
    image[26:38, 25] = [.2, .5, .2]
    depth[~view.mask] = 5.
    search = find_gaps(view, depth)
    assert search is not None
    assert (search.prior[search.mask] == 2.).all()
    assert not search.depth[~view.mask].any()
    assert (depth[~view.mask] == 5.).all()
    patch = triangulate(view, z, gap, gap)
    assert patch is not None
    x, y = patch["pixels"].T
    assert view.mask[y, x].all()
    assert (x[patch["anchors"]] == 25).all()
    assert not (patch["colors"] == [1., 0., 1.]).all(axis=1).any()


def test_masked_rgb_cannot_manufacture_texture_in_a_flat_gap():
    valid = np.zeros((64, 64), bool)
    valid[22:42, 22:42] = True
    image = np.zeros((64, 64, 3), np.float32)
    image[valid] = .6
    depth = np.zeros((64, 64))
    depth[22:42, 22:24] = 2.
    assert find_gaps(View("ref", _camera(), image, valid), depth) is None


def test_reduced_occlusion_buffer_covers_the_outer_half_pixel():
    ref = _camera()
    view = View("reference", ref, np.full((64, 64, 3), .5, np.float32))
    zbuffer = np.ones((16, 16), np.float32)
    warp = _sampler(ref, view, _hole().region, occlusion=zbuffer)
    # The low-resolution buffer contains an occluder at every pixel. The
    # four outer strips still fall within it even though their center-based
    # coordinates fall outside the range [0,15].
    _, inside, valid, seen = warp(np.float32(2))
    assert inside.all() and valid.all()
    assert not seen.any()
    assert warp(np.float32(.5))[3].all()


def test_changing_visibility_alone_cannot_create_depth_evidence():
    # The image varies only vertically. Translating these cameras along X
    # gives precisely the same image at every unoccluded depth.
    image = np.empty((64, 64, 3), np.float32)
    image[:] = np.linspace(.1, .9, 64)[:, None, None]
    views = _supports(image, (-8, 6, 12))
    search = _hole()
    # Only the nearest portion of the search interval stays visible. A sum
    # of correlations drops sharply at that boundary without a depth peak.
    volume = measure(_camera(), search, views, [(0, 1), (0, 2), (1, 2)],
                     visibility=lambda _: np.full((64, 64), 1.82))
    _, recovered, measured = solve(search, volume)
    assert not measured.any()
    assert not recovered.any()


def test_consistent_stereo_subset_cannot_override_background_consensus():
    rng = np.random.default_rng(9)
    image = rng.uniform(.12, .9, (64, 64, 3)).astype(np.float32)
    views = _supports(image, (-8, 6, 12, -14, -11, -5, -2, 2, 9))
    search = _hole()
    pairs = [(0, 1), (0, 2), (1, 2)] + [(0, k) for k in range(3, len(views))]
    # Establish a real stereo peak before introducing contradictory masks.
    positive = measure(_camera(), search, views, pairs, planes=48)
    assert solve(search, positive)[2].sum() > 100
    for view in views[3:]:
        view.mask = np.ones((64, 64), bool)
        view.mask[16:48, 5:59] = False
    volume = measure(_camera(), search, views, pairs, planes=48)
    _, recovered, measured = solve(search, volume)
    assert not measured.any()
    assert not recovered.any()


def test_three_silhouette_crossings_must_agree_on_the_same_depth_band():
    def camera(dx=0):
        return Camera(64, 64, 256, 256, 32, 32, np.eye(3), [-dx*2/256, 0., 0.])

    image = np.full((64, 64, 3), .5, np.float32)
    search = _hole()
    search.unit = 2/256
    views = [View(str(dx), camera(dx), image) for dx in (17, 20, 26)]

    def bound(left):
        for view, first in zip(views, (14, 11, left)):
            view.mask = np.zeros((64, 64), bool)
            view.mask[:, first:] = True
        volume = measure(camera(), search, views, [(0, 1), (0, 2)], planes=48)
        return volume["hull"][32, 32]

    # At x=32 each silhouette starts at z = 2*dx/(32-first).
    # The first two cross at 1.889 and 1.905. The last must be close, too.
    assert 1.88 < bound(5) < 1.94  # 1.926
    assert bound(7) == 0  # 2.080


def _volume(search):
    planes = np.linspace(1.70, 2.30, 61)
    shape = (len(planes), *search.mask.shape)
    return dict(planes=planes, score=np.zeros(shape, np.float32),
                support=np.zeros(shape, np.uint8), floor=np.zeros(shape[1:]),
                peaks=np.zeros(shape, np.uint8), hull=np.zeros(shape[1:]))


def _add_stereo_peak(volume, region):
    profile = .52 + .45*np.exp(-.5*((volume["planes"]-2)/.02)**2)
    volume["score"][:, region] = profile[:, None]
    volume["support"][:, region] = 2
    volume["peaks"][30, region] = 2


def test_silhouettes_only_extend_an_existing_stereo_patch_as_inference():
    gap = np.zeros((16, 30), bool)
    gap[3:13, 4:26] = True
    search = _search(gap)
    volume = _volume(search)
    volume["hull"][gap] = 2.
    # A silhouette without any nearby stereo matches cannot start a patch.
    _, only_hull, _ = solve(search, volume, max_span=3, silhouettes=True)
    assert not only_hull.any()
    observed = gap.copy()
    observed[:, 10:] = False
    _add_stereo_peak(volume, observed)
    _, conservative, measured = solve(search, volume, max_span=3)
    assert measured.any() and not conservative[:, 14:].any()
    _, extended, confirmed = solve(search, volume, max_span=3, silhouettes=True)
    assert extended[:, 18:].any()
    assert not confirmed[~observed].any()
    np.testing.assert_array_equal(confirmed, measured)


def test_rim_prior_cannot_transfer_a_distant_peak_to_a_flat_plateau():
    search = _hole()
    search.unit = .005
    volume = _volume(search)
    # Two pair scores remain above the support threshold everywhere. The
    # only localized photometric maximum is at Z=2.22, far from the rim.
    volume["score"][:, search.mask] = .56
    volume["support"][:, search.mask] = 2
    volume["score"][52, search.mask] = .90
    volume["peaks"][52, search.mask] = 2
    z, recovered, measured = solve(search, volume, max_span=0)
    assert np.array_equal(measured, recovered)
    assert np.all(np.abs(z[measured]-2.22) <= 4*search.unit)


def test_interpolation_cannot_cross_a_measured_rim_to_an_unobserved_gap():
    gap = np.zeros((16, 22), bool)
    gap[4:12, 4:10] = True
    gap[4:12, 11:16] = True
    search = _search(gap)
    volume = _volume(search)
    observed = gap.copy()
    observed[:, 11:] = False
    _add_stereo_peak(volume, observed)
    z, recovered, measured = solve(search, volume, max_span=8)
    assert measured[:, 4:10].any()
    # A single existing column separates the regions. Nearby observations
    # on the opposite side of this barrier do not constrain the right hole.
    assert not recovered[:, 11:].any()
    assert (z[gap & ~recovered] == 0).all()
    np.testing.assert_array_equal(z[~gap], search.depth[~gap])


def test_disconnected_patch_cannot_borrow_measurements_via_shared_anchors():
    image = np.full((64, 64, 3), .5, np.float32)
    z = np.full((64, 64), 2.)
    measured = np.zeros_like(z, bool)
    measured[26:38, 26:32] = True
    recovered = measured.copy()
    recovered[26:38, 33:38] = True
    patch = triangulate(View("ref", _camera(), image), z, recovered, measured)
    assert patch is not None and patch["measured"].any()
    assert (patch["pixels"][~patch["anchors"], 0] < 32).all()


def test_anchors_reproject_exactly_without_bridging_a_depth_discontinuity():
    camera = _camera()
    image = np.full((64, 64, 3), .5, np.float32)
    recovered = np.zeros((64, 64), bool)
    recovered[26:38, 26:38] = True
    z = np.full((64, 64), 2.)
    z[:, 32:] = 4.
    patch = triangulate(View("ref", camera, image), z, recovered, recovered)
    assert patch is not None
    x, y = patch["pixels"].T
    anchor = patch["anchors"]
    assert anchor.any() and not recovered[y[anchor], x[anchor]].any()
    a, b, depth = camera.project(patch["vertices"]).T
    np.testing.assert_allclose(a/depth, x+.5, atol=1e-9)
    np.testing.assert_allclose(b/depth, y+.5, atol=1e-9)
    np.testing.assert_allclose(depth[anchor], z[y[anchor], x[anchor]], atol=1e-10)
    assert np.unique(depth).size == 2
    assert (np.ptp(depth[patch["faces"]], axis=1) == 0).all()
