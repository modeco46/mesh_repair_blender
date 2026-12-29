"""Public reproducible geometry, no customer models or machine-specific IDs."""
import math
import time
from types import SimpleNamespace

import numpy as np
import pytest
from meshlib import mrmeshpy as mm, mrmeshnumpy as mn

from mesh_repair_blender.core import (
    assembly, canonical, compute, contact_hull, engine, measure, policy, probe, regions,
    surface_recovery, surface_union, transfer,
)


def warped(d=.0052):
    cube = mm.makeCube(mm.Vector3f.diagonal(1.), mm.Vector3f())
    v = mn.getNumpyVerts(cube)
    f = mn.getNumpyFaces(cube.topology)
    v[6, 2] += d
    source = mn.meshFromFacesVerts(f, v)
    f[6:8] = [[7, 6, 5], [5, 4, 7]]
    return source, mn.meshFromFacesVerts(f, v)


def test_repeatable_signature_and_dirty_faces_with_duplicate_fans_and_offset():
    mesh = mm.makeCube()
    mesh.transform(mm.AffineXf3f.translation(mm.Vector3f.diagonal(10000.)))
    duplicate = mm.Mesh(mesh)
    duplicate.addMesh(mesh)
    a, b = canonical.changed(duplicate, mesh)
    assert a.sum() == 12 and not b.any()
    v, f = mn.getNumpyVerts(duplicate), mn.getNumpyFaces(duplicate.topology)
    key = canonical.signature(duplicate)[0]
    rng = np.random.default_rng(210)
    for i in range(10):
        order = rng.permutation(len(v))
        remapped = np.argsort(order)[rng.permutation(np.roll(f, i, axis=1))]
        other = mn.meshFromFacesVerts(remapped, v[order])
        assert canonical.signature(other)[0] == key
        assert not any(mask.any() for mask in canonical.changed(other, duplicate))
    opposite = mm.Mesh(duplicate)
    opposite.topology.flipOrientation()
    assert canonical.signature(opposite)[0] != key


def test_subcell_coordinates_are_never_welded_by_grid():
    cube = mm.makeCube(mm.Vector3f.diagonal(1.), mm.Vector3f())
    other = mm.Mesh(cube)
    other.points[mm.VertId(0)] += mm.Vector3f(1e-14, 0., 0.)
    other.invalidateCaches()
    assert canonical.signature(other)[0] != canonical.signature(cube)[0]
    assert all(mask.any() for mask in canonical.changed(cube, other))


def test_split_and_project_bridge_with_rollback_and_topology():
    source, target = warped()
    before = engine.diagnostics(target, mm)
    old_key = canonical.signature(target)[0]
    audit = {'surface': {}}
    verdict = measure.measure(source, target, mm, .002, {}, audit['surface'])
    assert not verdict and verdict.level == 'OVER' and not verdict.bound_valid
    hit = verdict.regions[0]
    assert hit['type'] == 'edge' and hit['distance_mm'] > .002
    assert np.isclose(sum(hit['barycentric']), 1)
    result, info = regions.improve(source, target, before, mm, .002, {}, math.inf, audit)
    assert audit['rounds'][0]['op'] == 'OP-6' and audit['rounds'][0]['accepted']
    assert audit['surface']['max_mm'] < 1e-6
    assert engine.valid(info) and engine.same_closed_surface_topology(before, info)
    assert info['vertices'] == before['vertices']+1 and transfer.indexable(result, mm)
    assert canonical.signature(target)[0] == old_key
    assert measure.measure(source, target, mm, .002, {}, {}).max_mm == verdict.max_mm


def test_bad_edit_cannot_destroy_a_valid_solid(monkeypatch):
    source, candidate = warped()
    audit = {'surface': {}}
    measure.measure(source, candidate, mm, .002, {}, audit['surface'])
    monkeypatch.setattr(regions, '_split', lambda *args: mm.Mesh())
    monkeypatch.setattr(regions, '_remesh', lambda *args: mm.makeCube())
    result, _ = regions.improve(source, candidate, engine.diagnostics(candidate, mm),
                                mm, .002, {}, math.inf, audit)
    assert result is candidate and not audit['surface']['accepted']
    assert all(not r['accepted'] for r in audit['rounds'])


@pytest.mark.parametrize('fake_distance', [0., .003445])
def test_double_precision_rejects_false_cuda_excess_and_confirms_real_one(monkeypatch, fake_distance):
    # Same public interface as the CUDA projector. Inject finite, plausible but
    # wrong distances without changing the triangle IDs or the original surface.
    monkeypatch.setattr(compute, 'cuda_module', lambda: SimpleNamespace(PointsToMeshProjector=mm.PointsToMeshProjector))
    original = measure.projection_arrays

    def exaggerated(out, sdk):
        ids, sq = original(out, sdk)
        return ids, np.full_like(sq, fake_distance**2)

    monkeypatch.setattr(measure, 'projection_arrays', exaggerated)
    for d, expected in ((.001, 'STRICT'), (.0052, 'OVER')):
        source, target = warped(d)
        audit, devices = {}, {}
        result = measure.measure(source, target, mm, .002, devices, audit, refine=False, both_sides=True)
        assert result.level == expected
        assert 'cuda' in devices['projection_backends']
        assert audit['cpu_double_samples']
        assert result.max_mm == pytest.approx(d/2, abs=1e-6)
        assert not result.bound_valid


def test_no_local_exception_without_independent_small_area_evidence():
    data = dict(accepted=True, centers_mm=[[0, 0, 0]], directions={'x': {'affected_area_fraction': .001}},
                radius_mm=.008, cpu_confirmed=True)
    q = .002
    assert policy.Policy(q).judge(.0021, allowance=data).level == 'LOCAL'
    assert not policy.Policy(q, protected=True).judge(.0021, allowance=data)
    for change in (dict(cpu_confirmed=False), dict(radius_mm=.009), dict(centers_mm=[[0]*3]*9)):
        assert not policy.Policy(q).judge(.0021, allowance=dict(data, **change))
    assert not policy.Policy(q).judge(.00225, allowance=data)
    assert policy.Policy(q).judge(math.nan).level == 'UNKNOWN'


@pytest.mark.parametrize('bodies', [2, 3, 5])
def test_balanced_multiway_junctions_split_into_manifold_fans(bodies):
    coords = [[0, 0, -1], [0, 0, 1]]
    faces = []
    for i in range(bodies):
        for phi in (2*math.pi*i/bodies, 2*math.pi*(i+.25)/bodies):
            coords.append([math.cos(phi), math.sin(phi), 0])
        a, b = len(coords)-2, len(coords)-1
        faces.extend([[0, b, a], [1, a, b], [0, 1, b], [0, a, 1]])
    audit = {}
    v, f = contact_hull._split(np.asarray(coords), np.array(faces), audit)
    solid = mn.meshFromFacesVerts(f, v)
    assert audit['junctions'][str(2*bodies)] == 1
    assert solid.topology.isClosed() and transfer.indexable(solid, mm)
    assert mm.MeshComponents.getNumComponents(mm.MeshPart(solid)) == bodies


def test_sweep_joins_only_nearby_transitive_boxes():
    lo = np.array([[1, 0, 0], [2.003, 0, 0], [3.006, 0, 0], [4.1, 0, 0]])
    assert assembly.groups(lo, lo+1, .001) == [[0, 1, 2], [3]]
    assert assembly.groups(lo, lo+1, .001, max_tests=0) == [[0, 1, 2, 3]]


def test_review_requires_stl_occupancy_and_does_not_claim_success(tmp_path, monkeypatch):
    source, candidate = warped()
    info = engine.diagnostics(candidate, mm)
    check = surface_union.surface_fidelity(source, candidate, mm, .002, {})
    assert check['accepted']
    refs, attempt = {}, {'method': 'synthetic'}
    surface_union._review_candidate(refs, source, candidate, info, attempt, check, mm, .002,
                                    tmp_path, math.inf, {})
    assert engine.valid(attempt['stl'])
    assert refs['review'][2]['level'] == 'OVER' and not refs['review'][2]['accepted']
    monkeypatch.setattr(surface_recovery, 'check_occupancy', lambda *args: False)
    refs.clear()
    surface_union._review_candidate(refs, source, candidate, info, attempt, check, mm, .002,
                                    tmp_path, math.inf, {})
    assert not refs


def test_repair_probe_is_bounded_and_never_edits_source():
    from test_operand_seams import folded_edges
    mesh = folded_edges(1., 2)
    key = canonical.signature(mesh)[0]
    result = probe.survey(mesh, mm, mm.findSelfCollidingTrianglesBS(mm.MeshPart(mesh)), time.monotonic()+20)
    assert 0 < result['faces'] <= 4000 and 0 < len(result['samples']) <= 32
    assert len(result['trials']) == 16
    assert canonical.signature(mesh)[0] == key
    assert all(0 <= t['success_rate'] <= 1 for t in result['trials'])


@pytest.mark.parametrize('q', [.0002, .002, .02, .2])
def test_report_is_measured_or_certified_only_for_unchanged_geometry(tmp_path, q):
    mesh = mm.makeCube()
    mm.saveMesh(mesh, tmp_path/'solid.stl')
    data = engine.run(tmp_path/'solid.stl', settings=engine.Settings(q, voxel_policy='off'),
                      work_dir=tmp_path/'job', array_output=(tmp_path/'v.npy', tmp_path/'f.npy'))
    assert data['schema'] == 2 and data['canonical']['sha256_in'] == data['canonical']['sha256_out']
    assert data['verdict']['level'] == 'STRICT' and data['verdict']['bound_valid']
    assert data['tolerance']['q'] == q and not data.get('voxel_passes')


def test_grid_patch_is_optional_bounded_and_preserves_the_rest():
    from mesh_repair_blender.core import patch_grid
    source, trial = warped()
    v = measure.measure(source, trial, mm, .002, {}, {})
    log = {}
    proposal = patch_grid.proposal(trial, source, v.regions, mm, .002, log, math.inf)
    assert log['cells'] == 12**3 and log['step_mm'] == .001
    assert engine.valid(engine.diagnostics(proposal, mm))
    assert measure.measure(source, proposal, mm, .002, {}, {})
    assert not engine.Settings().local_voxel_patch
    with pytest.raises(TimeoutError):
        patch_grid.proposal(trial, source, v.regions, mm, .002, {}, 0.)


def test_long_open_wall_uses_projected_lid():
    from mesh_repair_blender.core.holes import fill_simple_holes
    n = 2100
    angle = np.arange(n)*2*math.pi/n
    ring = np.column_stack((np.cos(angle), np.sin(angle), np.zeros(n)))
    vertices = np.vstack((ring, ring+[0., 0., 1.], [0., 0., 1.]))
    i = np.arange(n)
    j = (i+1) % n
    faces = np.vstack((np.column_stack((i, j, j+n)), np.column_stack((i, j+n, i+n)),
                       np.column_stack((i+n, j+n, np.full(n, 2*n)))))
    mesh = mn.meshFromFacesVerts(faces, vertices)
    result, report = fill_simple_holes(mesh, mm, .002)
    assert report['details'][0]['method'] == 'long_planar_rim' and report['filled'] == 1
    assert engine.valid(engine.diagnostics(result, mm)) and not mesh.topology.isClosed()


def test_surface_excess_does_not_go_to_voxels_or_an_unverified_trial(tmp_path, monkeypatch):
    source, candidate = warped()
    # The engine receives a real self-crossing solid to exercise the routing
    # decision. Substitute only the last closed proposal and its audit.
    from crossing_fixture import crossed_tube
    points, faces = crossed_tube()
    path = tmp_path/'folded.stl'
    mm.saveMesh(mn.meshFromFacesVerts(faces, points), path)
    audit = {}
    measure.measure(source, candidate, mm, .002, {}, audit)
    def proposal(mesh, info, sdk, settings, tracker, report, emit, folder, reference, refs):
        report['surface_union'] = dict(accepted=False, attempts=[])
        refs['review'] = candidate, engine.diagnostics(candidate, sdk), audit
        return None, None
    monkeypatch.setattr(surface_union, 'repair_assembly', proposal)
    monkeypatch.setattr(engine, 'local_repair', lambda *a, **k: (None, None))
    monkeypatch.setattr(engine, 'sparse_repair', lambda *a, **kw: pytest.fail('unrequested voxels'))
    settings = engine.Settings(.002, voxel_policy='off')
    report = engine.run(path, settings=settings, work_dir=tmp_path/'job',
                        array_output=(tmp_path/'v.npy', tmp_path/'f.npy'))
    assert report['requires_confirmation'] and report['verdict']['class'] == 'C'
    assert not report['verdict']['accepted'] and not report['voxel_passes']
    assert report['serialization']['exact_roundtrip'] and report['regions']
    with pytest.raises(engine.SurfaceUnavailable):
        engine.run(path, settings=settings, work_dir=tmp_path/'trial', surface_only=True,
                   array_output=(tmp_path/'v2.npy', tmp_path/'f2.npy'))


@pytest.mark.parametrize('edge', [False, True])
@pytest.mark.parametrize('reverse', [False, True])
def test_projection_past_rim_backtracks_without_flipping_children(edge, reverse):
    mesh = mm.makeCube()
    vertices = mn.getNumpyVerts(mesh).copy()
    face = mn.getNumpyFaces(mesh.topology)[0]
    triangle = vertices[face]
    bary = np.array([0., .5, .5] if edge else [1./3]*3)
    outside = np.array([0., -.16, 1.16] if edge else [-.15, .575, .575])
    start, target = bary @ triangle, outside @ triangle
    hit = dict(face=0, target_face=0, barycentric=bary, distance_mm=float(np.linalg.norm(target-start)),
               direction='exterior_to_result' if reverse else 'result_to_input',
               point_mm=target if reverse else start, projection_mm=start if reverse else target)
    log = {}
    trial = regions._split(mesh, [hit], mm, .5, log)
    fraction = log['insertions'][0]['fraction']
    assert 0 < fraction < 1
    assert np.allclose(log['insertions'][0]['position_mm'], start+fraction*(target-start))
    assert np.array_equal(mn.getNumpyVerts(trial)[:len(vertices)], vertices)
    assert np.array_equal(mn.getNumpyVerts(mesh), vertices)
    assert engine.valid(engine.diagnostics(trial, mm))
    assert trial.volume() == pytest.approx(mesh.volume(), abs=1e-6)


def test_review_audit_keeps_rounds_when_later_operand_attempt_fails():
    from mesh_repair_blender.core import audit
    report = dict(schema=2, surface_union=dict(attempts=[
        dict(method='exterior_arrangement', contact_hull=dict(
            rounds=[dict(op='OP-6', accepted=True), dict(op='OP-7', accepted=False)],
            occupancy=dict(disagreements=0))),
        dict(method='repair_operands', accepted=False)]),
        review=dict(attempt_index=0, max_mm=.0021, regions=[]), requires_confirmation=True)
    audit.finish(report, engine.Settings(.002))
    assert [r['op'] for r in report['rounds']] == ['OP-6', 'OP-7']
    assert report['occupancy']['disagreements'] == 0
