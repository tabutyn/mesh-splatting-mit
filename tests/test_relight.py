import hashlib
import json

import numpy as np
from PIL import Image
import pytest

from meshsplat import lightfield, relight, sky
from meshsplat.bake_export import Surface
from meshsplat.core import Mesh
from meshsplat.lod import read_base
from meshsplat.webmesh import pack


def _ground(path, *, hills=False, side=None):
    """Shared-index grid with known albedo and a controllable light."""
    if side is None:
        side = 49 if hills else 2
    x, z = np.indices((side, side))
    y = 2.4*np.sin(.6*x)*np.cos(.5*z) if hills else np.zeros_like(x)
    v = np.column_stack((x.ravel(), y.ravel(), z.ravel()))
    anchor = np.arange(len(v)).reshape(x.shape)[:-1, :-1].ravel()
    f = np.vstack((np.c_[anchor, anchor+1, anchor+side+1],
                   np.c_[anchor, anchor+side+1, anchor+side]))
    normals, _ = sky.vertex_frames(v, f)
    average = normals[f].sum(1)
    light = np.array([.43, .65, .63])
    light /= np.linalg.norm(light)
    energy = .42 + .58*np.maximum(0., (average@light)/np.linalg.norm(average, axis=1))
    rgb = energy[:, None]*np.array([.36, .29, .22])
    colors = np.rint(255*(1.055*rgb**(1/2.4)-.055)).astype(np.uint8)
    surface = Surface(Mesh(v, f), 4, [])
    for start, count, width, height in surface.charts():
        tiles = np.zeros((width*height//36, 3), np.uint8)
        tiles[:count] = colors[start:start+count]
        image = tiles.reshape(height//6, width//6, 3).repeat(6, 0).repeat(6, 1)
        surface.textures.append(Image.fromarray(image))
    pack(surface, path, quality=100, predict=hills)
    return read_base(path), normals, light


def _read(path, base):
    descriptor = json.loads(path.with_name(path.name+".json").read_bytes())
    raw = path.read_bytes()
    assert descriptor["format"] == "MVL1"
    assert descriptor["baseSha256"] == base.sha256
    assert descriptor["vertices"] == len(base.vertices)
    assert descriptor["bytes"] == len(raw)
    assert descriptor["sha256"] == hashlib.sha256(raw).hexdigest()
    assert "groups" not in descriptor and "validation" not in descriptor
    return descriptor, lightfield.decode(raw, base.sha256, len(base.vertices))


def test_mvm_only_cli_and_precomputed_sky_roundtrip(tmp_path, capsys, monkeypatch):
    mesh, out = tmp_path/"scene.mvm", tmp_path/"my field.mvl"
    cache, report = tmp_path/"sky.npz", tmp_path/"report.json"
    base, _, _ = _ground(mesh)
    relight.main([str(mesh), "--out", str(out), "--samples", "5", "--save-sky", str(cache),
                  "--report", str(report)])
    result, codes = _read(out, base)
    assert json.loads(capsys.readouterr().out) == result
    assert result["url"] == "my%20field.mvl"
    assert result["profileSource"] == "fallback"
    assert result["profile"] == dict(ambient=.42, sky=.21, direct=.37, reference=.74,
                                     azimuth=195., elevation=38., cast=.6)
    assert json.loads(report.read_bytes())["profileSource"] == "fallback"
    np.testing.assert_array_equal(codes[:, 2], 96)
    np.testing.assert_array_equal(codes[:, 3], 255)
    with np.load(cache, allow_pickle=False) as data:
        assert data["source"].item() == base.sha256
        np.testing.assert_array_equal(data["visibility"], 31)
    monkeypatch.setattr(sky, "sky_field", lambda *a, **k: pytest.fail("recomputed sky"))
    copy = tmp_path/"copy.mvl"
    result2 = relight.build(mesh, copy, sky_path=cache, url="../files/f.mvl")
    assert result2["url"] == "../files/f.mvl"
    assert copy.read_bytes() == out.read_bytes()
    np.savez(cache, source="b"*64)
    with pytest.raises(ValueError, match="different mesh"):
        relight.build(mesh, copy, sky_path=cache)


def test_optional_cpu_acceleration_and_scalar_only_cli(tmp_path, monkeypatch):
    pytest.importorskip("numba")
    mesh = tmp_path/"grid.mvm"
    out, report = tmp_path/"cpu.mvl", tmp_path/"measurements.json"
    base, _, _ = _ground(mesh, side=16)
    # 256 vertices × 450 triangles × 24 samples selects parallel CPU tracing.
    monkeypatch.setattr(sky, "_host_rays", lambda *a: pytest.fail("used brute force"))
    relight.main([str(mesh), "--out", str(out), "--backend", "cpu", "--samples", "24",
                  "--report", str(report), "--no-chroma"])
    result, data = _read(out, base)
    assert "chroma" not in json.loads(report.read_bytes())
    assert "gainChroma" not in result["profile"] and "skyChroma" not in result["profile"]
    np.testing.assert_array_equal(data[:, 2], 96)
    np.testing.assert_array_equal(data[:, 3], 255)


def test_mvm2_relight_produces_measured_profile_and_preview(tmp_path):
    mesh, out = tmp_path/"hills.mvm", tmp_path/"full.mvl"
    preview, cache = tmp_path/"quick.mvm", tmp_path/"sky.npz"
    report = tmp_path/"report.json"
    base, normals, light = _ground(mesh, hills=True)
    low, _, _ = _ground(preview)
    np.savez(cache, source=base.sha256, normals=normals, sky=.5+.5*normals[:, 1],
             dirs=light[None], visibility=np.ones((len(normals), 1), np.uint8))
    relight.build(mesh, out, sky_path=cache, report=report, preview=preview, samples=7,
                  preview_url="low.mvl")
    descriptor, codes = _read(out, base)
    summary, _ = _read(tmp_path/"full-preview.mvl", low)
    profile = descriptor["profile"]
    assert summary["profile"] == profile and summary["url"] == "low.mvl"
    assert "profileSource" not in descriptor
    assert json.loads(report.read_bytes())["profileSource"] == "fit"
    assert profile["ambient"]+profile["sky"]+profile["direct"] == pytest.approx(1.)
    assert profile["azimuth"] == pytest.approx(np.degrees(np.arctan2(light[0], -light[2])), abs=3.)
    assert profile["elevation"] == pytest.approx(np.degrees(np.arcsin(light[1])), abs=3.)
    assert .2 <= profile["reference"] <= 1.
    assert np.ptp(codes[:, 2]) > 50


def test_traces_new_known_sun_rays_without_reintegrating_sky(tmp_path):
    mesh = tmp_path/"scene.mvm"
    base, _, _ = _ground(mesh)
    fields = relight._lighting(base, None, "cpu", 7)
    fields["shadow_directions"] = {0: (0., 1., 0.), 1: (.6, .8, 0.), 2: (.6, .8, 0.)}
    previous_sky = fields["sky"].copy()
    fields["visibility"][:, 0] |= 128  # Ignore padding from precomputed fields.
    relight._add_sun_rays(base, fields, "cpu")
    np.testing.assert_array_equal(fields["visibility"], [[255, 1]]*len(base.vertices))
    np.testing.assert_array_equal(fields["sky"], previous_sky)
    relight._add_sun_rays(base, fields, "cpu")
    assert fields["directions"].shape == (9, 3)
    fields["shadow_directions"][0] = (0., -1., 0.)
    with pytest.raises(ValueError, match="horizon"):
        relight._add_sun_rays(base, fields, "cpu")


def test_photo_groups_and_matched_linear_luminance(tmp_path):
    mesh, out = tmp_path/"scene.mvm", tmp_path/"field.mvl"
    base, _, _ = _ground(mesh)
    params = dict(baseSha256=base.sha256, cameras=2, triangles=2, resolution=4, crossCheck=True)
    (tmp_path/"photos.json").write_text(json.dumps(params), encoding="utf-8")
    np.savez(tmp_path/"sources.npz", selected=[0, 1], peers=[1, 0])
    groups = np.array([7, 11])
    primary = np.full((2, 10, 4), 96, np.uint8)
    primary[:, :, 3] = 1
    secondary = np.full((2, 21, 4), 161, np.uint8)
    secondary[0, :, 3] = 1
    secondary[1, :, 3] = 0
    np.save(tmp_path/"charts.npy", primary)
    np.save(tmp_path/"checks.npy", secondary)
    labels, evidence = relight.photo_evidence(base, tmp_path, groups)
    np.testing.assert_array_equal(labels, groups)
    np.testing.assert_array_equal(evidence.faces, [0])
    np.testing.assert_array_equal(evidence.cameras, [[0, 1]])
    np.testing.assert_array_equal(evidence.groups, [[7, 11]])
    expected = ((np.array([[96, 161]])/255+.055)/1.055)**2.4
    np.testing.assert_allclose(evidence.luminance, expected, rtol=1.e-5)
    np.save(tmp_path/"labels.npy", groups)
    relight.build(mesh, out, photos=tmp_path, camera_groups=tmp_path/"labels.npy")
    assert _read(out, base)[0]["profileSource"] == "fallback"
    for invalid in (groups[:1], np.array([1, -1]), groups.astype(float)):
        with pytest.raises(ValueError, match="group ID"):
            relight.photo_evidence(base, tmp_path, invalid)
    np.savez(tmp_path/"sources.npz", selected=[0, 1], peers=[1, 1])
    with pytest.raises(ValueError, match="pairing"):
        relight.photo_evidence(base, tmp_path, groups)
    np.savez(tmp_path/"sources.npz", selected=[0, -1])
    with pytest.raises(ValueError, match="Missing check"):
        relight.photo_evidence(base, tmp_path, groups)
    params.update(crossCheck=False)
    (tmp_path/"photos.json").write_text(json.dumps(params), encoding="utf-8")
    selected, checks = relight.photo_evidence(base, tmp_path, groups)
    np.testing.assert_array_equal(selected, [7, -1])
    assert checks is None


def test_rejects_ambiguous_inputs_and_output_aliases(tmp_path):
    mesh = tmp_path/"scene.mvm"
    out = tmp_path/"field.mvl"
    base, _, _ = _ground(mesh)
    for options in (dict(photos=tmp_path), dict(camera_groups=mesh), dict(pairs=mesh),
                    dict(photos=tmp_path, camera_groups=mesh, groups=mesh),
                    dict(preview_url="quick.mvl"), dict(samples=0), dict(report=mesh),
                    dict(preview=mesh, preview_output=out), dict(save_sky=out)):
        with pytest.raises(ValueError):
            relight.build(mesh, out, **options)
    assert not out.exists() and read_base(mesh).sha256 == base.sha256
    with pytest.raises(SystemExit):
        relight.main([str(mesh), "--out", str(mesh)])


def test_invalid_preview_or_sun_inputs_do_not_replace_previous_field(tmp_path):
    mesh = tmp_path/"scene.mvm"
    out, cache = tmp_path/"light.mvl", tmp_path/"wrong.npz"
    _ground(mesh)
    out.write_bytes(b"previous")
    np.savez(cache, source="0"*64)
    with pytest.raises(ValueError, match="different mesh"):
        relight.build(mesh, out, preview=mesh, preview_sky=cache)
    assert out.read_bytes() == b"previous" and not (tmp_path/"light.mvl.json").exists()
    for data in ([], {"7": [0, 1, 0]}, {"0": [0, 1, 1]}, {"00": [0, 1, 0]}):
        sun = tmp_path/"sun.json"
        sun.write_text(json.dumps(data), encoding="utf-8")
        with pytest.raises(ValueError):
            relight.build(mesh, out, sun=sun)
    assert out.read_bytes() == b"previous"
