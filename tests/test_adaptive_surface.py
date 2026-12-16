import json

import numpy as np
import pytest
from PIL import Image

from meshsplat.adaptive_surface import AdaptiveSurface, _Photo, _regularize, _triangulate
from meshsplat.core import Camera


def _grid(n=20):
    x, y = np.meshgrid(np.linspace(-1.35, 1.35, n+1), np.linspace(-.9, .9, n+1))
    v = np.column_stack((x.ravel(), y.ravel(), np.full(x.size, 4.)))
    i = np.arange(x.size).reshape(x.shape)[:-1, :-1].ravel()
    f = np.concatenate((np.column_stack((i, i+n+1, i+1)),
                        np.column_stack((i+1, i+n+1, i+n+2))))
    return v, f


def _scene(root, *, eyes=(-.65, -.26, .15, .53), plane=None, bias=.025,
           blank=False, masked=(), veto=(), invalid=(), neighbors=None):
    """Trace two disjoint foreground strips in front of a textured background."""
    model, photos, masks, depths = [root / k for k in ("sparse/0", "images", "masks", "depths")]
    for path in (model, photos, masks, depths):
        path.mkdir(parents=True, exist_ok=True)
    w, h, focal = 224, 144, 185.
    (model/"cameras.txt").write_text(f"1 PINHOLE {w} {h} {focal} {focal} {w/2} {h/2}\n")
    y, x = np.mgrid[:h, :w]
    dx, dy = (x+.5-w/2)/focal, (y+.5-h/2)/focal
    poses = []
    for i, eye in enumerate(eyes):
        name = f"view-{i}.png"
        poses.append(f"{i+1} 1 0 0 0 {-eye} 0 0 1 {name}\n\n")
        front = np.abs(eye+3.76*dx) > .48
        z = np.where(front, 3.76, 4.30) if plane is None else np.full_like(dx, plane)
        u, v = eye+dx*z, dy*z
        value = (123 + 37*np.sin(43*u+18*v) + 30*np.cos(23*v-37*u)
                 + 23*np.sin(24*u*v+51*v+5*u) + 13*np.cos(48*u+22*v))
        if blank:
            value[:] = 130
        rgb = np.stack((value+12, value, value-12), axis=-1).astype("u1")
        Image.fromarray(rgb).save(photos / name)
        Image.fromarray(np.full((h, w), 0 if i in masked else 255, "u1")).save(masks / name)
        prior = z[1::2, 1::2] + bias
        if i in veto:
            prior[:] = 4
        if i in invalid:
            prior[:] = 0
        others = [f"view-{k}.png" for k in range(len(eyes)) if k != i]
        if neighbors is not None:
            others = neighbors[i]
        # Deliberately reverse depth order relative to the COLMAP camera list.
        np.savez(depths / f"{len(eyes)-i:02d}.npz", name=name, depth=prior,
                 confidence=np.ones_like(prior), neighbors=others)
    (model/"images.txt").write_text("".join(poses))
    return depths


def test_canopy_cli_round_trip_on_calibrated_planar_relief(tmp_path, capsys):
    from meshsplat.bake_export import Surface
    from meshsplat.canopy import main
    from meshsplat.core import Mesh
    from meshsplat.edit_stream import EditReader
    from meshsplat.lod import Reader, encode
    from meshsplat.webmesh import pack

    depths = _scene(tmp_path, plane=4.06, bias=0.)
    points, faces = _grid(8)
    points[:, 2] += .001*points[:, 0]
    surface = Surface(Mesh(points, faces), 4, [])
    surface.textures = [Image.new("RGB", (w, h), "green") for _, _, w, h in surface.charts()]
    base = tmp_path/"mesh.mvm"
    pack(surface, base, predict=True)

    def observe(level, endpoints, normals, *, ids):
        return np.full(len(ids), .002/level), np.ones(len(ids), bool)

    encode(base, tmp_path/"parent", observe, target=128)
    manifest = tmp_path/"parent"/"manifest.json"
    out = tmp_path/"edits"
    capsys.readouterr()
    main([str(p) for p in (base, manifest, tmp_path, depths)] +
         ["--out", str(out), "--minimum-green", "0"])
    result = json.loads(capsys.readouterr().out)
    parent = Reader(base, manifest)
    ed = EditReader(parent, out/"manifest.json")
    assert ed.verify() == result["verification"] and len(ed.tiles) == 1
    assert result["descriptor"]["bytes"] == (out/"index.json").stat().st_size
    assert (out/"edit-pages.bin").stat().st_size
    assert np.max(ed.decode(0).vertices[:, 2]) > 4.035


def test_geometric_fit_reads_masked_depth_without_opening_rgb(tmp_path, monkeypatch):
    depths = _scene(tmp_path, invalid=(2,))
    monkeypatch.setattr(Image, "open", lambda *args: pytest.fail("unexpected photo decode"))
    field = AdaptiveSurface.from_scene(tmp_path, depths, depth_only=True)
    view = field._load("view-2.png")
    assert view.gray.shape == view.depth.shape and not view.gray.any()
    assert view.image is None and view.minimum is None
    assert field._load("view-1.png").gray.all()
    with pytest.raises(ValueError, match="Photometric"):
        field.propose(*_grid())
    excluded = AdaptiveSurface.from_scene(tmp_path, depths, depth_only=True, exclude=["view-0.png"])
    assert "view-0.png" not in excluded.cameras and excluded._load("view-1.png") is None


def test_crop_stereo_refines_depth_and_preserves_two_disconnected_surfaces(tmp_path):
    depths = _scene(tmp_path)
    scale, shift = 13., np.array([2., -8., 14.])
    field = AdaptiveSurface.from_scene(tmp_path, depths, scale=scale, offset=shift)
    v, f = _grid()
    result = field.propose(v*scale+shift, f, pitch=.058*scale, max_samples=1800)
    xyz = (result.vertices-shift)/scale
    assert result.foreground.sum() >= 100
    assert result.gaps.any()
    assert (result.gap_support[result.gaps] >= 3).all()
    assert not result.gap_veto[result.gaps].any()
    assert np.all(result.gaps[result.vertex_parents[~result.foreground]])
    assert (result.support >= 3).all() and result.colors.dtype == np.uint8
    assert result.primary_consistent.mean() > .95
    assert np.median(result.photo_gain) > .04
    assert np.all(np.isfinite(result.photo_gain))
    assert np.all(np.diff(result.colors.astype(float), axis=1) < 0)
    assert np.allclose((result.anchors-shift)[:, 2]/scale, 4.)
    assert np.allclose(result.displacement, np.linalg.norm(result.vertices-result.anchors, axis=1))
    assert np.median(np.abs(xyz[result.foreground, 2]-3.76)) < .012
    assert np.any(xyz[:, 0] < -.55) and np.any(xyz[:, 0] > .55)
    assert np.ptp(xyz[result.faces, 0], axis=1).max() < .40
    assert np.all(np.ptp(result.foreground[result.faces].astype(int), axis=1) == 0)
    assert np.unique(result.faces).size == len(xyz)
    assert (result.parents >= 0).all() and (result.parents < len(f)).all()
    assert np.all(np.diff(result.parents) >= 0)
    assert len(result.reference) == len(result.vertices)
    assert result.stats["samples"] <= 1800
    assert result.stats["vertices"] == len(xyz)
    assert result.stats["samples"] == sum(result.stats[k] for k in (
        "missing_depth", "stereo_rejected", "displacement_rejected",
        "disconnected_rejected", "vertices"))
    json.dumps(result.stats)


@pytest.mark.parametrize("params", [
    dict(eyes=(0., 0., .5, .5)), dict(masked=(1, 2)), dict(invalid=(1, 2)),
    dict(plane=4., bias=0.), dict(plane=3.76, blank=True),
])
def test_insufficient_evidence_neither_invents_faces_nor_opens_gaps(tmp_path, params):
    field = AdaptiveSurface.from_scene(tmp_path, _scene(tmp_path, **params))
    out = field.propose(*_grid(), pitch=.065, max_samples=600)
    assert out.vertices.shape == out.faces.shape == (0, 3)
    assert not out.gaps.any()


def test_camera_veto_prevents_holes_and_unknown_depth_cannot_vote(tmp_path):
    depths = _scene(tmp_path, plane=4.3, veto=(1,))
    out = AdaptiveSurface.from_scene(tmp_path, depths).propose(*_grid(), pitch=.06)
    assert (out.gap_support >= 3).any()
    assert out.gap_veto.all()
    assert not out.gaps.any()
    assert not len(out.faces)


def test_excluded_photos_are_not_reused_via_neighbor_priors(tmp_path):
    depths = _scene(tmp_path, plane=3.76)
    field = AdaptiveSurface.from_scene(tmp_path, depths, exclude=["view-1.png"])
    out = field.propose(*_grid(), pitch=.065, max_samples=200)
    assert not out.stats["cameras"] and not len(out.vertices)


def test_photo_only_support_never_reads_contaminated_depth_or_votes_for_gaps(tmp_path):
    depths = _scene(tmp_path, plane=3.76, neighbors=[
        ["view-1.png", "view-2.png"], ["view-3.png"], ["view-3.png"], ["view-2.png"]])
    for i in (1, 2):
        # Deliberately omit depth/confidence. Any read of these fields is a bug.
        np.savez(depths / f"{4-i:02d}.npz", name=f"view-{i}.png", neighbors=["view-3.png"])
    field = AdaptiveSurface.from_scene(tmp_path, depths, exclude=["view-3.png"])
    out = field.propose(*_grid(), pitch=.065, max_samples=1000)
    assert len(out.vertices) > 50
    assert set(out.stats["photo_only"]) == {"view-1.png", "view-2.png"}
    assert "view-3.png" not in out.stats["cameras"]
    assert set(out.reference) == {"view-0.png"}
    assert not out.gaps.any() and not out.gap_support.any()


def test_distant_background_requires_an_explicit_budget_and_verified_opening(tmp_path):
    field = AdaptiveSurface.from_scene(tmp_path, _scene(tmp_path, plane=4.3))
    controls = dict(pitch=.023, max_samples=1500)
    near = field.propose(*_grid(), **controls)
    far = field.propose(*_grid(), **controls, max_background=.45)
    assert near.gaps.any() and not len(near.faces)
    assert len(far.faces) > 100 and not far.foreground.any()
    assert (far.displacement < .45).all() and far.gaps[far.vertex_parents].all()
    assert np.median(np.abs(far.vertices[:, 2]-4.3)) < .012
    np.testing.assert_array_equal(near.gaps, far.gaps)


def test_explicit_range_reaches_background_beyond_normal_camera_culling(tmp_path):
    field = AdaptiveSurface.from_scene(tmp_path, _scene(tmp_path, plane=4.5))
    result = field.propose(*_grid(), pitch=.04, max_background=.65, max_samples=1200)
    assert result.gaps.any() and len(result.faces) > 100
    assert not result.foreground.any()
    assert np.median(np.abs(result.vertices[:, 2]-4.5)) < .015


def test_short_delaunay_edges_do_not_bridge_a_masked_slit(tmp_path):
    c = Camera(32, 32, 50., 50., 16., 16., np.eye(3), np.zeros(3))
    mask = np.full((32, 32), 200, np.uint8)
    mask[:, 14] = 0
    depth = np.full((32, 32), 5.)
    photo = _Photo("slit", c, tmp_path, mask, depth, depth)
    y, x = np.meshgrid([10., 12., 14., 16.], [10., 12., 16., 18.])
    points = np.column_stack(((x.ravel()-16.)/10, (y.ravel()-16.)/10, np.full(x.size, 5.)))
    votes = np.ones((3, len(points)), bool)
    faces = _triangulate(photo, points, 1.1*points, votes, .35, .35, 3)
    assert len(faces) >= 8
    assert np.ptp(x.ravel()[faces], axis=1).max() <= 2


def test_unrelated_depth_outliers_behind_parent_do_not_create_openings(tmp_path):
    depths = _scene(tmp_path, plane=4.25)
    for i, z in enumerate((4.16, 4.17, 4.34, 4.36)):
        depth = np.full((72, 112), z)
        np.savez(depths / f"{4-i:02d}.npz", name=f"view-{i}.png", depth=depth,
                 confidence=np.ones_like(depth))
    field = AdaptiveSurface.from_scene(tmp_path, depths)
    out = field.propose(*_grid(), pitch=.05, max_samples=500)
    assert not out.gaps.any() and not out.gap_veto.any()


def test_graph_cut_regularizes_only_eligible_faces():
    v, f = _grid(16)
    xy = v[f].mean(axis=1)[:, :2]
    eligible = np.abs(xy).max(axis=1) < .55
    eligible[0] = True
    eligible[np.argmin(np.linalg.norm(xy, axis=1))] = False
    votes = np.full(len(f), 5)
    opened = _regularize(f, v[f], votes, eligible, 3)
    assert opened.any() and not opened[0]
    assert not (opened & ~eligible).any()


def test_validates_transform_and_budgets(tmp_path):
    depths = _scene(tmp_path)
    with pytest.raises(ValueError, match="transform"):
        AdaptiveSurface.from_scene(tmp_path, depths, offset=(np.nan, 0, 0))
    field = AdaptiveSurface.from_scene(tmp_path, depths)
    for opts in [dict(pitch=0.), dict(max_views=2), dict(min_views=2), dict(max_samples=-1),
                 dict(max_background=np.inf)]:
        with pytest.raises(ValueError):
            field.propose(*_grid(), **opts)


def test_cli_end_to_end_known_depth_layers(tmp_path, capsys):
    """The calibrated stereo output must survive real packaging and reprojection."""
    from meshsplat.bake_export import Surface
    from meshsplat.core import Mesh
    from meshsplat.edit_stream import EditReader
    from meshsplat.lod import Reader, encode, main
    from meshsplat.raster import rasterize
    from meshsplat.webmesh import pack

    depths = _scene(tmp_path)
    surface = Surface(Mesh(*_grid(12)), 4, [])
    surface.textures = [Image.new("RGB", (w, h), "olive") for _, _, w, h in surface.charts()]
    base = tmp_path/"base.mvm"
    pack(surface, base)

    def observe(level, endpoints, normals, *, ids):
        return np.full(len(ids), .003/level), np.ones(len(ids), bool)

    encode(base, tmp_path/"levels", observe, precision=.0001)
    parent = tmp_path/"levels"/"manifest.json"
    output = tmp_path/"topology"
    main(["enhance", str(base), str(parent), str(tmp_path), str(depths), "--out", str(output),
          "--pitch", ".058", "--max-samples", "2200", "--fit-surface", "--precision", ".0005"])
    info = json.loads(capsys.readouterr().out)
    assert info["verified"]["added"] and info["verified"]["removed"]
    edits = EditReader(Reader(base, parent), output/"manifest.json", info["topology"])
    camera = Camera(224, 144, 185., 185., 112., 72., np.eye(3), np.zeros(3))

    def depth(patch):
        pixels, faces, weights = rasterize(Mesh(patch.vertices, patch.faces), camera)
        z = np.zeros((144, 224))
        z.flat[pixels] = (patch.vertices[patch.faces[faces], 2]*weights).sum(axis=1)
        return z

    before = depth(edits.reader.decode(0))
    after = depth(edits.decode(0))
    # A new camera at x=0 was absent from all four source views.
    x = (np.arange(224)+.5-112)/185.
    inside = (before > 0) & (np.abs(x)*3.76 < .32)
    assert (after[inside] > 4.15).sum() > 10
    assert np.median(np.abs(after[inside & (after > 4.15)]-4.30)) < .025
    assert (after[before > 0] < 3.99).sum() > 50
