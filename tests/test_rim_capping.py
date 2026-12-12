from pathlib import Path

import numpy as np
import pytest
from meshlib import mrmeshpy as mm, mrmeshnumpy as mn

from mesh_repair_blender.core import capping, engine
from mesh_repair_blender.core.engine import Settings, run
from rim_fixture import folded_relief_arrays


def _open_back_body_with_own_intersections():
    """Relief-like body: closed walls and top, NO back (open rim at z=0) and a few self-intersecting faces in a side wall."""
    box = mm.makeCube(mm.Vector3f(10, 10, 2), mm.Vector3f(-5, -5, 0))
    params = mm.SubdivideSettings()
    params.maxEdgeLen = .8
    mm.subdivideMesh(box, params)
    box.pack()
    verts = mn.getNumpyVerts(box).copy()
    faces = mn.getNumpyFaces(box.topology)
    faces = faces[~np.all(verts[faces][:, :, 2] < 1e-6, axis=1)]
    wall = np.flatnonzero((np.abs(verts[:, 0] - 5) < 1e-6) & (np.abs(verts[:, 2] - 1) < .3))
    v = wall[len(wall) // 2]
    verts[v] = (-6.0, verts[v, 1]+.127, .913)  # pierces the opposite wall
    return mn.meshFromFacesVerts(faces, verts)


def test_cap_is_judged_by_its_own_faces_not_by_the_whole_body():
    body = _open_back_body_with_own_intersections()
    before = mm.findSelfCollidingTrianglesBS(mm.MeshPart(body)).count()
    assert before > 0 and not body.topology.isClosed()
    capped, report = capping.cap_remaining_rims(body, mm, Settings(0.004), engine.Progress(lambda _: None), lambda _: None)
    assert capped is not None and report['accepted'], report
    assert capped.topology.isClosed() and capped.topology.checkValidity() and capped.volume() > 0
    assert mm.findSelfCollidingTrianglesBS(mm.MeshPart(capped)).count() == before      # the cap added no intersections


FIXTURE = Path(__file__).parent / 'data' / 'maria2.stl'


@pytest.mark.skipif(not FIXTURE.exists(), reason='tests/data/maria2.stl is not in the repository')
@pytest.mark.parametrize('quality', [0.004, 0.03])
def test_maria2_back_is_closed_without_voxelization(tmp_path, quality):
    report = run(FIXTURE, settings=Settings(quality, simplify_curved=True, collapse_coplanar=True, disable_cuda=True),
                 work_dir=tmp_path / 'job', array_output=(tmp_path / 'v.npy', tmp_path / 'f.npy'))
    assert report['algorithm'] == 'surface_solid_union', report['algorithm']
    assert report['after']['closed'] and report['after']['self_intersecting_faces'] == 0
    assert not report.get('voxel_passes') and report['source_deviation']['vertices_over_quality'] == 0
    vertices = np.load(tmp_path/'v.npy').astype(float)
    tri = vertices[np.load(tmp_path/'f.npy')]
    normals = np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0])
    lid = report['relief_backing']['details'][0]
    axis = np.array(lid['normal'])
    height = (tri - lid['point_mm']) @ axis + lid['back_offset_mm']
    back = (abs(height).max(axis=1) <= .25*quality) & (normals @ axis < 0)
    assert back.any()
    tilt = np.rad2deg(np.arctan2(np.linalg.norm(np.cross(normals[back], axis), axis=1), -normals[back] @ axis))
    assert tilt.max() <= .5 and np.ptp(height[back]) <= .25*quality
    assert report['elapsed_seconds'] < 60


@pytest.mark.parametrize('quality', [.004, .03])
def test_closed_cap_is_passed_directly_to_solid_repair(tmp_path, monkeypatch, quality):
    from mesh_repair_blender.core import holes
    vertices, faces = folded_relief_arrays(bore=False)
    mesh = mn.meshFromFacesVerts(faces, vertices)
    path = tmp_path/'folded-wall.stl'
    mm.saveMesh(mesh, path)
    monkeypatch.setattr(holes, 'fill_simple_holes', lambda *args, **kw: pytest.fail('accepted lid was discarded'))
    report = run(path, settings=Settings(quality, disable_cuda=True, restore_sharp_edges=False),
                 work_dir=tmp_path/'job', array_output=(tmp_path/'v.npy', tmp_path/'f.npy'))
    assert report['rim_capping']['loops'] == 1 and report['rim_capping']['inherited_intersecting_faces'] > 0
    assert report['algorithm'] == 'surface_solid_union' and not report.get('voxel_passes')
    assert engine.valid(report['after'])


def test_coplanar_rims_with_a_bore_and_inherited_crossings(tmp_path):
    from mesh_repair_blender.core import relief
    vertices, faces = folded_relief_arrays(bore=True)
    part = mn.meshFromFacesVerts(faces, vertices)
    xf = mm.AffineXf3f.linear(mm.Matrix3f.rotation(mm.Vector3f(0,1,1).normalized(),.53))
    part.transform(xf)
    rings = relief._rims(part, mm, 65536)
    assert len(rings) == 2 and mm.findSelfCollidingTrianglesBS(mm.MeshPart(part)).any()
    capped, stats = capping.cap_remaining_rims(part, mm, Settings(.005), engine.Progress(lambda _: None), lambda _: None)
    assert stats['accepted'] and stats['loops'] == 2 and 'joint_planar_contours' in stats['methods'], stats
    assert capped.topology.isClosed() and 2*capped.topology.numValidVerts() == capped.topology.numValidFaces()
    path = tmp_path/'perforated-relief.stl'
    mm.saveMesh(part, path)
    report = run(path, settings=Settings(.005, disable_cuda=True, restore_sharp_edges=False),
                 work_dir=tmp_path/'job', array_output=(tmp_path/'v.npy',tmp_path/'f.npy'))
    assert not report.get('voxel_passes') and engine.valid(report['after'])
    repaired = mn.meshFromFacesVerts(np.load(tmp_path/'f.npy'), np.load(tmp_path/'v.npy'))
    opts = mm.SignedDistanceToMeshOptions()
    opts.signMode = mm.SignDetectionMode.WindingRule
    assert mm.signedDistanceToMesh(mm.MeshPart(repaired), xf(mm.Vector3f(0,0,.4)), opts) > .5
    assert mm.signedDistanceToMesh(mm.MeshPart(repaired), xf(mm.Vector3f(-1.5,0,.4)), opts) < 0


def test_exact_local_boolean_stitches_the_original_boundary_and_discards_the_lid(tmp_path):
    import time
    from mesh_repair_blender.core.boolean_seams import exact_patch
    mesh = mm.makeCube(mm.Vector3f.diagonal(2))
    f = mn.getNumpyFaces(mesh.topology)
    vertices = mn.getNumpyVerts(mesh)
    region = mn.faceBitSetFromBools(np.all(vertices[f][:,:,2] == vertices[:,2].max(), axis=1))
    result = exact_patch(mesh, region, mm, tmp_path, time.monotonic()+8.)
    assert engine.valid(engine.diagnostics(result, mm)) and result.volume() == mesh.volume()
    assert sorted(map(tuple, mn.getNumpyVerts(result))) == sorted(map(tuple, vertices))


def test_large_unclosed_rim_offers_duration_before_any_full_pass():
    from mesh_repair_blender.core.voxel_estimate import duration_text
    mesh = mm.makeCube(mm.Vector3f(1,1,.2))
    faces = mn.getNumpyFaces(mesh.topology)
    z = mn.getNumpyVerts(mesh)[:,2]
    mesh.topology.deleteFaces(mn.faceBitSetFromBools(np.all(z[faces] == z.min(),axis=1)))
    report = {'warnings': [], 'hole_filling': {'holes_after': 1}}
    with pytest.raises(engine.VoxelFallbackRequired) as paused:
        engine.sparse_repair(mesh, mm, Settings(.009, disable_cuda=True), engine.Progress(lambda _: None), report, lambda _: None)
    assert not report['voxel_passes'] and report['voxel_preflight']['wide_open_rim']
    seconds = report['voxel_estimate']['estimated_seconds']
    assert seconds > 0 and str(paused.value) == duration_text(seconds) and 'ячеек' not in str(paused.value)


def test_reduction_keeps_a_verified_lid_flat():
    from mesh_repair_blender.core.relief import reduced_back_violation
    base = mm.makeCube(mm.Vector3f(1,1,1), mm.Vector3f(0,0,0))
    bottom = next(f for f in base.topology.getValidFaces() if base.normal(f).z < -.99)
    vertex = base.splitFace(bottom)
    detail = [{'body': 1, 'normal': [0,0,1], 'point_mm': [0,0,0], 'cap_max_tilt_deg': 0.,
               'back_offset_mm': 0., 'rim_bounds_mm': [[0,0,0], [1,1,0]]}]
    assert reduced_back_violation(base, base, detail, .03, mm, None) is None
    trial = mm.Mesh(base)
    trial.points[vertex] += mm.Vector3f(0,0,.015)
    trial.invalidateCaches()
    result = reduced_back_violation(base, trial, detail, .03, mm, None)
    assert result['body'] == 1 and result['tilt_deg'] > .5


def test_failed_surface_repair_preflights_a_large_capped_back_and_rebuilds_it_on_retry(tmp_path, monkeypatch):
    from dataclasses import replace
    from mesh_repair_blender.core import surface_union
    verts, faces = folded_relief_arrays(bore=True)
    model = tmp_path/'creased-relief.stl'
    mm.saveMesh(mn.meshFromFacesVerts(faces, verts), model)
    settings = Settings(.025, disable_cuda=True, restore_sharp_edges=False)
    monkeypatch.setattr(surface_union, 'repair_assembly', lambda *args: (None, None))
    monkeypatch.setattr(engine, 'local_repair', lambda *args, **kw: (None, None))
    with pytest.raises(engine.VoxelFallbackRequired) as paused:
        run(model, settings=settings, work_dir=tmp_path/'first')
    report = paused.value.report
    assert report['voxel_preflight']['capped_relief'] and not report['voxel_passes']
    assert report['voxel_estimate']['estimated_seconds'] > 0
    hint = report['tolerance_advice']
    assert hint['origin'] == 'voxel_preflight' and hint['status'] == 'estimate_only'
    assert hint['curve']['source_faces'] == report['before']['triangles']
    assert hint['current']['estimated_voxel_faces'] == report['voxel_preflight']['estimated_surface_faces']
    assert hint['current']['voxel_ratio'] > 0 and hint['voxel_mm'] is None

    from mesh_repair_blender.core import advice
    from mesh_repair_blender.core.inspection import inspect_mesh
    checked = inspect_mesh(model, settings=replace(settings, quality_mm=.01))['tolerance_advice']
    monkeypatch.setattr(advice, 'preflight_advice', lambda *args: pytest.fail('unnecessary second QEM measurement'))
    with pytest.raises(engine.VoxelFallbackRequired) as measured:
        run(model, settings=settings, work_dir=tmp_path/'checked', checked_advice=checked)
    reused = measured.value.report['tolerance_advice']
    assert reused['origin'] == 'check' and reused['curve'] == checked['curve']
    assert reused['current']['quality_mm'] == .025 and checked['current']['quality_mm'] == .01
    assert reused['current']['grid'] == report['voxel_estimate']['grid']

    class ReachedVolume(Exception):
        pass

    def check_volume_input(mesh, *args, **kw):
        assert mesh.topology.isClosed() and 2*mesh.topology.numValidVerts() == mesh.topology.numValidFaces()
        raise ReachedVolume
    monkeypatch.setattr(engine, 'sparse_repair', check_volume_input)
    with pytest.raises(ReachedVolume):
        run(model, settings=replace(settings, request_voxel_fallback=True, voxelize_capped_relief=True),
            work_dir=tmp_path/'retry')


def test_rejected_local_openvdb_probe_skips_full_grid(monkeypatch):
    from mesh_repair_blender.core import voxel_estimate
    monkeypatch.setattr(voxel_estimate, 'closed_level_set_probe', lambda *a: {'accepted': False})
    monkeypatch.setattr(mm, 'doubleOffsetMesh', lambda *a: pytest.fail('unverified full-resolution grid'))
    report = {'voxel_estimate': {'cells': 1_000_000_000}, 'voxel_passes': []}
    assert engine.try_closed_level_set(mm.makeCube(), mm, Settings(.01), engine.Progress(lambda _: None),
                                       report, lambda _: None, None) is None
    assert report['voxel_passes'][0]['reason'] == 'local_level_set_probe_rejected'
