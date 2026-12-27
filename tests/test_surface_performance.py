"""Geometry invariants for acceleration paths. No private mesh fixtures."""
import time
from types import SimpleNamespace

import numpy as np
import pytest
from meshlib import mrmeshpy as mm, mrmeshnumpy as mn

from mesh_repair_blender.core import (
    collisions, compute, deviation, engine, orientation, reduction, surface_recovery, surface_union, voxel_estimate,
)


def cube(x):
    return mm.makeCube(mm.Vector3f.diagonal(1.), mm.Vector3f(x, 0., 0.))


def test_fast_groups_match_numpy_including_order_and_signed_zero():
    xyz = np.random.default_rng(52).integers(-4, 5, size=(5000, 3)).astype(float)
    xyz[:2] = [[0., -0., 1.], [-0., 0., 1.]]
    expected = np.unique(xyz, axis=0, return_index=True, return_inverse=True, return_counts=True)
    for result, want in zip(orientation.unique_rows(xyz), expected):
        np.testing.assert_array_equal(result, want)


def test_overlap_evidence_requires_verified_unmodified_operand():
    overlap = {'overlap_samples': 100, 'overlap_mm3': .49, 'overlap_std_error_mm3': .02}
    attempt = dict(operation='union', accepted=True,
                   seams={'accepted': True, 'surface': {'accepted': True}, 'occupancy': overlap})
    operand = dict(verified_seams=True, attempts=[attempt])
    def accepted(volume):
        after = {'components': 1, 'signed_volume_mm3': volume}
        return surface_union._verified_overlap_volume(operand, after, 2., .1, {})
    assert accepted(1.5) and not accepted(1.2)
    operand['conditioning_distance_mm'] = .0001
    assert not accepted(1.5)
    operand.pop('conditioning_distance_mm')
    overlap['overlap_samples'] = 2
    assert not accepted(1.5)


def test_exact_matches_preserve_full_distance_and_nearest_face(tmp_path):
    mesh = mm.makeUVSphere(1., 120, 120)
    mesh.pack()
    target = mm.Mesh(mesh)
    verts = mn.getNumpyVerts(mesh)
    tip = np.argmax(verts[:, 2])
    target.points[mm.VertId(int(tip))] = mm.Vector3f(0, 0, 1.01)
    target.invalidateCaches()
    changed, new = surface_recovery.changed_faces(mesh, target)
    expected = np.any(mn.getNumpyFaces(mesh.topology) == tip, axis=1)
    assert changed is not None and changed[expected].all() and new[expected].all()
    assert np.mean(changed) < .1
    nearest = np.full(len(verts), -1, np.int32)
    report = deviation.source_deviation(mesh, target, mm, .001, tmp_path/'map.npz',
                                        {'cuda_disabled': True}, nearest=nearest)
    assert report['exact_vertex_matches'] >= .95*len(verts)
    assert (nearest >= 0).all() and nearest.max() < len(changed)
    native = mm.findMaxDistanceSqOneWay(mm.MeshPart(target), mm.MeshPart(mesh))
    assert report['max_deviation_all_mm'] == pytest.approx(np.sqrt(native), abs=1e-7)
    assert report['max_deviation_all_mm'] > 0.
    cache = dict(quality=.01, endpoint_pass=True, acceleration={'cuda_disabled': True})
    assert reduction.measured_distance(mesh, target, mm, cache=cache) == pytest.approx(
        reduction.measured_distance(mesh, target, mm), abs=1e-7)


def test_qem_projector_reuse_and_driver_failure(monkeypatch):
    # Exercise both projector implementations through the SDK's public interface.
    cuda = SimpleNamespace(PointsToMeshProjector=mm.PointsToMeshProjector)
    monkeypatch.setattr(compute, 'cuda_module', lambda: cuda)
    mesh = mm.makeUVSphere(2., 110, 110)
    mesh.pack()
    other = mm.Mesh(mesh)
    other.transform(mm.AffineXf3f.translation(mm.Vector3f(.03, 0, 0)))
    cache = {'acceleration': {'cuda_available': True}, 'quality': .05}
    expected = reduction.measured_distance(mesh, other, mm)
    measured = reduction.measured_distance(mesh, other, mm, cache=cache)
    assert measured == pytest.approx(expected) and cache['reference'].gpu
    original = cache['reference']
    def fail(*args):
        raise RuntimeError('device lost')
    original.native = SimpleNamespace(findProjections=fail)
    assert reduction.measured_distance(mesh, other, mm, cache=cache) == pytest.approx(expected)
    assert cache['reference'] is original and not original.gpu
    assert cache['acceleration']['projection_fallback'] == 'device lost'


def test_screen_uses_new_bounds_and_original_tree():
    before = mm.makeUVSphere(1., 100, 100)
    before.addMesh(cube(5.))
    before.addMesh(cube(20.))
    before.pack()
    trial = mm.Mesh(before)
    moved = mn.vertBitSetFromBools(mn.getNumpyVerts(before)[:, 0] > 10.)
    trial.transform(mm.AffineXf3f.translation(mm.Vector3f(-14.5, .1, .2)), moved)
    affected = mm.getIncidentFaces(trial.topology, moved)
    hits = collisions.moved_face_conflicts(before, trial, affected, mm)
    assert hits is not None and hits.any()
    assert {int(i) for i in hits} == {int(i) for i in mm.findSelfCollidingTrianglesBS(mm.MeshPart(trial))}
    assert collisions.moved_face_conflicts(before, before, affected, mm) is None


def test_manifold_helper_requires_separate_closed_valid_bodies(tmp_path):
    mesh = cube(0)
    with pytest.raises(ValueError, match='invalid_solid_groups'):
        surface_union._exact(mesh, 'manifold', mm, tmp_path, time.monotonic()+10)
    mesh.addMesh(cube(.5))
    combined = surface_union._exact(mesh, 'manifold', mm, tmp_path, time.monotonic()+20)
    assert engine.valid(engine.diagnostics(combined, mm))
    assert combined.volume() == pytest.approx(1.5)


@pytest.mark.parametrize('scale', [.1, 1., 7.])
def test_multiple_independent_contacts_stay_separate_in_stl(tmp_path, scale):
    model = mm.makeUVSphere(scale, 100, 100)
    for offset in [(4., 1., 1.), (5., 2., 2.), (-3., 1., 1.), (-4., 2., 2.)]:
        model.addMesh(mm.makeCube(mm.Vector3f.diagonal(scale), mm.Vector3f(*offset)*scale))
    model.pack()
    before = engine.diagnostics(model, mm)
    assert engine.valid(before) and before['components'] == 5
    report = {'surface_union': {}, 'acceleration': {'cuda_disabled': True}, 'warnings': []}
    result, checked = surface_union.stabilize_stl_contacts(
        model, model, before, mm, engine.Settings(.01*scale), engine.Progress(lambda _: None), report, tmp_path)
    audit = report['surface_union']['stl_contacts']
    assert audit.get('accepted') and audit.get('local_fans'), audit
    assert engine.valid(checked) and checked['components'] == 5
    assert not mm.findCloseVertices(result, 0.).any()
    assert audit['after_stl']['triangles'] == before['triangles']


@pytest.mark.parametrize('policy', ['off', 'manual'])
def test_no_silent_voxel_pass_even_on_small_inputs(tmp_path, monkeypatch, policy):
    body = cube(0.)
    body.points[mm.VertId(7)] = mm.Vector3f(.55, .2, -.5)
    body.invalidateCaches()
    path = tmp_path/'fold.stl'
    mm.saveMesh(body, path)
    settings = engine.Settings(.05, union_max_seconds=0, local_fix_max_faces=0, local_fix_fraction=0,
                               disable_cuda=True, voxel_policy=policy)
    if policy == 'off':
        monkeypatch.setattr(engine, 'sparse_repair', lambda *a, **kw: pytest.fail('grid was started'))
    expected = engine.SurfaceUnavailable if policy == 'off' else engine.VoxelFallbackRequired
    with pytest.raises(expected) as exc:
        engine.run(path, settings=settings, work_dir=tmp_path/'job')
    report = exc.value.report
    assert not report['voxel_passes']
    if policy == 'manual':
        assert report['voxel_estimate']['estimated_seconds'] is None
        assert str(exc.value) == voxel_estimate.duration_text(None)
    else:
        assert 'voxel_preflight' not in report


def test_huge_volume_has_no_forecast_from_tiny_probe():
    timing = voxel_estimate.preflight_duration(None, mm, .002, 22_000_000_000, 60_000_000,
                                               False, None, measured_only=True)
    assert timing['estimated_seconds'] is None


def test_direct_boolean_separates_contact_before_indexed_delivery(tmp_path, monkeypatch):
    """Even when the fast union succeeds, the STL importer will weld identical positions."""
    def pair(offset):
        body = cube(0)
        other = cube(1 + offset)
        other.transform(mm.AffineXf3f.translation(mm.Vector3f(0, 1, 0)))
        body.addMesh(other)
        return body

    path = tmp_path/'separate.stl'
    mm.saveMesh(pair(.00001), path)
    # Simulate two disjoint indexed fans rounded onto a common edge.
    monkeypatch.setattr(engine, 'union_small', lambda *a, **kw: pair(0.))
    output = tmp_path/'vertices.npy', tmp_path/'faces.npy'
    result = engine.run(path, settings=engine.Settings(.005, disable_cuda=True, voxel_policy='off'),
                        array_output=output, work_dir=tmp_path/'job')
    assert result['algorithm'] == 'solid_union'
    assert result['stl_contacts']['accepted'] and result['stl_contacts']['coincident_vertices'] == 4
    vertices = np.load(output[0])
    assert len(np.unique(vertices, axis=0)) == len(vertices) == 16
    assert result['after']['components'] == 2 and result['source_deviation']['vertices_over_quality'] == 0


def test_shorter_contact_move_restarts_from_original(tmp_path, monkeypatch):
    left = cube(0.)
    right = cube(1.)
    right.transform(mm.AffineXf3f.translation(mm.Vector3f(0, 1, 0)))
    left.addMesh(right)
    info = engine.diagnostics(left, mm)
    native = mm.relax
    trials = []

    def small_only(mesh, params):
        trials.append(params.maxInitialDist)
        if len(trials) > 1:
            assert mm.findCloseVertices(mesh, 0.).count() == 4
            native(mesh, params)

    monkeypatch.setattr(mm, 'relax', small_only)
    report = {'acceleration': {'cuda_disabled': True}, 'warnings': []}
    result, _ = surface_union.stabilize_stl_contacts(
        left, left, info, mm, engine.Settings(.005), engine.Progress(lambda _: None), report, tmp_path)
    assert len(trials) == 2 and trials[1] < trials[0]
    assert report['stl_contacts']['accepted'] and report['stl_contacts']['reduced_relaxation']
    assert not mm.findCloseVertices(result, 0.).any() and mm.findCloseVertices(left, 0.).count() == 4


def test_union_checks_the_changed_tip_even_with_many_exact_matches(monkeypatch):
    mesh = mm.makeUVSphere(1., 120, 120)
    mesh.pack()
    trial = mm.Mesh(mesh)
    tip = int(np.argmax(mn.getNumpyVerts(mesh)[:, 2]))
    trial.points[mm.VertId(tip)] = mm.Vector3f(0., 0., 1.01)
    trial.invalidateCaches()
    expected = np.sqrt(mm.findMaxDistanceSqOneWay(mm.MeshPart(mesh), mm.MeshPart(trial)))
    monkeypatch.setattr(mm, 'findMaxDistanceSqOneWay', lambda *a: pytest.fail('repeated full projection'))
    measured = surface_union.surface_fidelity(mesh, trial, mm, .002, {'cuda_disabled': True})
    assert not measured['accepted']
    assert measured['result_to_operands_mm'] == pytest.approx(expected, abs=1e-7)
