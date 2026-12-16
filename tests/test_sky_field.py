import gzip
import hashlib
import zlib

import numpy as np
import pytest

from meshsplat import cuda, lightfield, sky


def meadow():
    return (np.array([[-1., 0., -1.], [-1., 0., 1.], [1., 0., 1.], [1., 0., -1.]]),
            np.array([[0, 1, 2], [0, 2, 3]]))


def canopy():
    v, f = meadow()
    return np.vstack((v, v*2+[.07, .8, .04])), np.vstack((f, f[:, ::-1]+4))


def test_clear_and_covered_sky():
    v, f = meadow()
    field = sky.sky_field(v, f, samples=21)
    np.testing.assert_allclose(field.normals, np.tile([0, 1, 0], (4, 1)))
    np.testing.assert_allclose(field.sky, 1, atol=1e-6)
    assert np.all(field.visibility[:, 2] == 31)  # no padding bits set
    assert not sky.sky_field(v, f, flip=True).sky.any()
    v, f = canopy()
    field = sky.sky_field(v, f, samples=128)
    assert np.all(field.sky[:4] < .25)
    assert np.all(field.sky[:4] > 0)
    assert not field.sky[4:].any()
    moved = sky.sky_field(v*1e-2+[1.e6, 33, -1.e6], f, samples=128)
    np.testing.assert_array_equal(field.visibility, moved.visibility)


@pytest.mark.parametrize("backend", ["cpu", "cuda"])
def test_two_sided_blocker_parallel_rays_and_no_self_hit(backend):
    if backend == "cuda" and not cuda.available():
        pytest.skip("CUDA unavailable")
    v, f = canopy()
    dirs = np.array([[0., 1., 0.], [0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
    n, lengths = sky.vertex_frames(v, f)
    mask = sky.trace_visibility(v, f, n, lengths, dirs, backend=backend)
    assert np.all(mask[:4] == 14)
    assert np.all(mask[4:] == 15)
    np.testing.assert_array_equal(mask, sky.trace_visibility(
        v, f[:, ::-1], n, lengths, dirs, backend=backend))


def test_bvh_partial_leaves_and_gaps():
    if not cuda.available():
        pytest.skip("CUDA unavailable")
    rng = np.random.default_rng(145)
    for count in [1, 4, 5, 7, 22, 65, 274]:
        v = rng.uniform(-1, 1, size=(count*3, 3))
        f = np.arange(count*3).reshape(-1, 3)
        ref = sky.sky_field(v, f, samples=19)
        gpu = sky.sky_field(v, f, samples=19, backend="cuda")
        np.testing.assert_array_equal(ref.visibility, gpu.visibility)
        np.testing.assert_allclose(ref.sky, gpu.sky, atol=1.e-6)


@pytest.mark.parametrize("backend", ["cpu", "cuda", "jit"])
def test_duplicate_chart_vertices_share_self_intersection_exclusion(backend):
    if backend == "cuda" and not cuda.available():
        pytest.skip("CUDA unavailable")
    # Vertex 0 is stored twice and the incident triangle is seen edge-on
    # from the upper copy. A true blocker a little farther away still counts.
    v = np.array([[0., 0., 0.], [0., 0., 0.], [-1., 1., -1.], [1., 1., -1.],
                  [0., 2., -1.], [-1., 2., 1.], [1., 2., 1.]])
    dirs = np.array([[0., 0., -1.], [0., 1., 0.], [0., 0., 1.]])
    n = np.tile([0., 1., 0.], (len(v), 1))
    lengths = np.ones(len(v))
    for fan, expected in [([[1, 2, 3]], 7), ([[1, 2, 3], [4, 5, 6]], 5)]:
        f = np.asarray(fan, dtype=np.int32)
        if backend == "jit":
            pytest.importorskip("numba")
            from meshsplat._sky_cpu import visibility
            mask = visibility(v, *sky._bvh(v, f), v+n*.1, dirs)
        else:
            mask = sky.trace_visibility(v, f, n, lengths, dirs, backend=backend, offset=.1)
        assert mask[0, 0] == mask[1, 0] == expected


def test_accelerated_cpu_matches_reference_for_mixed_directions():
    pytest.importorskip("numba")
    from meshsplat._sky_cpu import visibility
    rng = np.random.default_rng(8801)
    dirs = np.vstack((sky.hemisphere(9), np.eye(3), -np.eye(3))).astype("f")
    for count in [1, 3, 7, 193]:
        v = rng.uniform(-1, 1, (count*3, 3)).astype("f")
        f = np.arange(len(v), dtype=np.int32).reshape(-1, 3)
        origin = (v + rng.normal(0, .002, v.shape)).astype("f")
        actual = visibility(v, *sky._bvh(v, f), origin, dirs)
        np.testing.assert_array_equal(actual, sky._host_rays(v, f, origin, dirs))
        assert not (actual[:, -1] & 128).any()


def test_invalid_and_degenerate_mesh_inputs():
    v, f = meadow()
    dup = np.vstack((v, v[:1], [[50, 70, 80]]))
    field = sky.sky_field(dup, np.vstack((f, [[0, 4, 2]])))
    assert np.isfinite(field.normals).all()
    for bad in (f.astype(float), f-1, f+2, [], f[:, :2]):
        with pytest.raises(ValueError):
            sky.vertex_frames(v, bad)
    for kw in (dict(backend="other"), dict(smoothing=-1), dict(samples=0),
               dict(samples=5000), dict(offset=-.01), dict(offset=np.nan)):
        with pytest.raises(ValueError):
            sky.sky_field(v, f, **kw)


def test_quantized_normals_include_negative_poles_and_seams():
    n = np.random.default_rng(20).normal(size=(100000, 3))
    n = np.vstack((n / np.linalg.norm(n, axis=1, keepdims=True), np.eye(3), -np.eye(3)))
    q = lightfield.oct_encode(n)
    restored = lightfield.oct_decode(q)
    cosine = (n*restored).sum(axis=1)
    assert cosine.min() > np.cos(np.deg2rad(1))
    assert np.mean(cosine) > .9999
    with pytest.raises(ValueError):
        lightfield.oct_encode(n*2)


@pytest.mark.parametrize("count", [1, 109, 275000])
def test_lightfield_round_trip_and_integrity(count):
    digest = hashlib.sha256(b"independent base file").hexdigest()
    byte = np.arange(count, dtype=np.uint32)
    codes = np.stack((byte % 256, 128-byte % 120, 16+byte % 201, byte//7), axis=1).astype("u1")
    data = lightfield.encode(digest, codes)
    np.testing.assert_array_equal(lightfield.decode(data, digest, count), codes)
    for bad in [data[:43], b"MVL2"+data[4:], data[:8]+b"\xf0"+data[9:],
                data[:10]+b"\x01"+data[11:], data[:-1], data+b"\0",
                data+gzip.compress(b""), data[:44]+zlib.compress(codes.tobytes()),
                data[:44]+gzip.compress(bytes(4*count+1))]:
        with pytest.raises(ValueError):
            lightfield.decode(bad, digest, count)
    with pytest.raises(ValueError):
        lightfield.decode(data, digest, count+1)
    with pytest.raises(ValueError):
        lightfield.decode(data, "1"*64, count)
    codes[-1, 2] = 255
    with pytest.raises(ValueError):
        lightfield.encode(digest, codes)


def test_sky_codes_are_bounded_and_ordered():
    v, f = meadow()
    normals, _ = sky.vertex_frames(v, f)
    gains = np.array([16, 96, 130, 216], dtype="u1")
    codes = lightfield.quantize(normals, gains, [0, .5, .75, 1])
    np.testing.assert_array_equal(codes[:, 2], gains)
    np.testing.assert_array_equal(codes[:, 3], [0, 128, 191, 255])
    with pytest.raises(ValueError):
        lightfield.quantize(normals, gains, [0, .5, .75, 1.1])
