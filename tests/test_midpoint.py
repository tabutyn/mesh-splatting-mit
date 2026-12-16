import numpy as np
import pytest

from meshsplat.midpoint import recover_midpoints


def recover(middle, lengths=None):
    values = np.asarray(middle, dtype=np.float32)
    matches = np.full(values.shape + (3,), np.nan, np.float32)
    matches[:, :, 1] = values
    lengths = np.ones(len(values)) if lengths is None else np.asarray(lengths)
    stats = np.zeros(3, np.int64)
    before = matches.copy()
    ids, offsets = recover_midpoints(matches, lengths, stats)
    np.testing.assert_array_equal(matches, before)
    np.testing.assert_array_equal(stats, [len(values), len(ids), np.count_nonzero(offsets)])
    return ids, offsets


@pytest.mark.parametrize("sign", [-1, 1])
def test_midpoint_occluded_endpoints_and_scale(sign):
    rows = sign * np.array([[.13, .15, .17, np.inf, -.3, np.nan],
                            [.11, .1, .12, .09, np.nan, -.25]])
    ids, offsets = recover(rows, [2., .25])
    np.testing.assert_array_equal(ids, [0, 1])
    np.testing.assert_allclose(offsets, sign * .70 * np.array([.30, .105 * .25]), rtol=1e-6)
    permuted = recover(rows[:, ::-1], [2., .25])
    np.testing.assert_array_equal(permuted[0], ids)
    np.testing.assert_allclose(permuted[1], offsets, rtol=1e-6)


@pytest.mark.parametrize("middle", [
    [], [np.nan, np.inf, -np.inf], [.17, .17], [.15, .15, np.nan, -.23],
    [.16, .17, .18, -.17, -.18, -.19], [.13, .14, .16, -.25, -.26, .35],
    [.37, .38, .37], [.025, .02, .02], [0., 0., 0.], [.01, .09, .17],
    [.005, .06, .115],
])
def test_midpoint_abstains(middle):
    ids, offsets = recover([middle])
    assert ids.size == offsets.size == 0


def test_midpoint_row_mapping_and_degenerate_edges():
    rows = np.full((7, 4), -.14)
    rows[3] = np.nan
    ids, offsets = recover(rows, [0., .1, -1, 1., 10., np.nan, np.inf])
    np.testing.assert_array_equal(ids, [1, 4])
    np.testing.assert_allclose(offsets, [-.0098, -.98])


def test_midpoint_empty_batch():
    ids, offsets = recover(np.empty((0, 12)))
    assert ids.size == offsets.size == 0
