import json
import time

import numpy as np
import pytest
from meshlib import mrmeshpy as mm, mrmeshnumpy as mn

from mesh_repair_blender.core import engine, surface_union as su


def cube(x, width):
    return mm.makeCube(mm.Vector3f.diagonal(width), mm.Vector3f(x, 0, 0))


def test_single_folded_shell_uses_surface_solver_before_cut_and_fill_or_voxels(tmp_path, monkeypatch):
    sphere = mm.makeUVSphere(5., 48, 48)
    points = mn.getNumpyVerts(sphere).copy()
    points[np.argmax(points[:, 2])] = (0, 0, -6.5)
    damaged = mn.meshFromFacesVerts(mn.getNumpyFaces(sphere.topology), points)
    assert damaged.topology.isClosed() and mm.findSelfCollidingTrianglesBS(mm.MeshPart(damaged)).count()
    source = tmp_path/'fold.stl'
    mm.saveMesh(damaged, source)
    monkeypatch.setattr(engine, 'local_repair', lambda *a, **kw: pytest.fail('premature CutAndFill'))
    monkeypatch.setattr(engine, 'sparse_repair', lambda *a, **kw: pytest.fail('premature voxel fallback'))
    report = engine.run(source, settings=engine.Settings(.05, disable_cuda=True, simplify_curved=True),
                        work_dir=tmp_path/'job', array_output=(tmp_path/'v.npy', tmp_path/'f.npy'))
    assert report['algorithm'] == 'surface_solid_union' and engine.valid(report['after'])
    assert report['after']['components'] == 1 and report['source_deviation']['vertices_over_quality'] == 0


def test_exterior_retry_repairs_only_the_failed_operand(tmp_path, monkeypatch):
    mesh = cube(0, 2)
    folded = cube(-.25, 1)
    folded.points[mm.VertId(7)] = mm.Vector3f(.55, .2, -.5)
    folded.invalidateCaches()
    mesh.addMesh(folded)
    original = su._exact
    calls = []

    def fail_first(part, operation, *args):
        calls.append((operation, part.topology.numValidFaces()))
        if operation == 'union':
            raise ValueError('residual float32 intersections')
        return original(part, operation, *args)

    monkeypatch.setattr(su, '_exact', fail_first)
    report = {'acceleration': {'cuda_disabled': True}}
    result, info = su.repair_assembly(mesh, engine.diagnostics(mesh, mm), mm, engine.Settings(.02),
        engine.Progress(lambda _: None), report, lambda _: None, tmp_path)
    assert calls == [('union', 12), ('exterior', 12)]
    assert result is not None and engine.valid(info) and report['surface_union']['method'] == 'repair_operands'


def test_dense_single_shell_reuses_the_existing_first_collision(tmp_path, monkeypatch):
    mesh = cube(0, 1)
    info = dict(engine.topology_info(mesh, mm), self_intersecting_faces=None, has_self_intersection=True)
    def unexpected(*args, **kwargs):
        pytest.fail('enumerated all collisions or split a known single component again')
    def reject(*args, **kwargs):
        raise ValueError('synthetic solver refusal')
    monkeypatch.setattr(mm, 'findSelfCollidingTrianglesBS', unexpected)
    monkeypatch.setattr(mm.MeshComponents, 'getAllComponents', unexpected)
    monkeypatch.setattr(su, '_exact', reject)
    report = {'acceleration': {}}
    su.repair_assembly(mesh, info, mm, engine.Settings(.01, strict_tolerance=True),
                       engine.Progress(lambda _: None), report, lambda _: None, tmp_path)
    operand, = report['surface_union']['operands']
    assert operand['has_self_intersection'] and operand['self_intersecting_faces'] is None
    assert operand['collision_check'] == 'first_hit' and operand['attempts'][0]['reason'] == 'synthetic solver refusal'


def test_closed_cut_and_fill_cannot_accept_a_valid_but_displaced_mesh(monkeypatch):
    mesh = cube(0, 1)
    before = dict(engine.diagnostics(mesh, mm), self_intersecting_faces=3)
    monkeypatch.setattr(mm.SelfIntersections, 'fix', lambda candidate, settings:
        candidate.transform(mm.AffineXf3f.translation(mm.Vector3f(.1, 0, 0))))
    report = {'steps': [], 'warnings': [], 'acceleration': {'cuda_disabled': True}}
    result, _ = engine.local_repair(mesh, before, mm, engine.Settings(.002), engine.Progress(lambda _: None),
                                    report, lambda _: None, finish_residual=True)
    assert result is None and report['local_repair']['reason'] == 'local_fix_exceeds_tolerance'
    assert not report['local_repair']['fidelity']['accepted']


def test_standalone_exact_solver_and_timeout(tmp_path):
    mesh = cube(0, 1)
    mesh.addMesh(cube(.5, 1))
    for operation in ('union', 'exterior'):
        result = su._exact(mesh, operation, mm, tmp_path, time.monotonic()+40)
        check = engine.diagnostics(result, mm)
        assert engine.valid(check) and check['components'] == 1
        assert check['signed_volume_mm3'] == pytest.approx(1.5)
    with pytest.raises(TimeoutError):
        su._exact(mesh, 'union', mm, tmp_path, time.monotonic()-1)
    assert not list(tmp_path.iterdir())


def test_dense_closed_assembly_unites_overlaps_and_preserves_a_separate_solid(tmp_path, monkeypatch):
    mesh = cube(0, 1)
    fitting = cube(.5, 1)
    fitting.transform(mm.AffineXf3f.translation(mm.Vector3f(0, .1, .2)))
    mesh.addMesh(fitting)
    mesh.addMesh(cube(3, .25))
    source = tmp_path/'bodies.stl'
    mm.saveMesh(mesh, source)
    monkeypatch.setattr(engine, 'DENSE_MESH_FACES', 10)
    settings = engine.Settings(.005, disable_cuda=True, remove_small_shells=False)
    data = engine.run(source, settings=settings, work_dir=tmp_path/'job',
                      array_output=(tmp_path/'v.npy', tmp_path/'f.npy'))
    assert data['algorithm'] == 'surface_solid_union' and 'voxel_passes' not in data
    assert data['after']['components'] == 2 and engine.valid(data['after'])
    assert data['after']['signed_volume_mm3'] == pytest.approx(2-.5*.9*.8+.25**3)
    assert [p['self_intersecting_faces'] for p in data['surface_union']['operands']] == [0, 0, 0]
    assert data['source_deviation']['vertices_over_quality'] == 0


def test_loss_of_visible_geometry_rejects_both_assembly_proposals(tmp_path, monkeypatch):
    main = cube(0, 1)
    mesh = mm.Mesh(main)
    mesh.addMesh(cube(.98, .2))
    monkeypatch.setattr(mm, 'uniteManyMeshes', lambda *args: mm.Mesh(main))
    monkeypatch.setattr(su, '_exact', lambda *args: mm.Mesh(main))
    info = engine.diagnostics(mesh, mm)
    report = {'acceleration': {'cuda_disabled': True}}
    result, _ = su.repair_assembly(mesh, info, mm, engine.Settings(.005), engine.Progress(lambda _: None),
                                   report, lambda _: None, tmp_path)
    assert result is None
    assert len(report['surface_union']['attempts']) == 2
    assert all(not a['fidelity']['accepted'] for a in report['surface_union']['attempts'])
    assert engine.diagnostics(mesh, mm) == info


def test_source_and_binary_stl_agree_after_boolean(tmp_path):
    # Deliberately fold a corner through the opposite face inside a crossing body.
    outer = cube(0, 2)
    folded = cube(-.25, 1)
    folded.points[mm.VertId(7)] = mm.Vector3f(.55, .2, -.5)
    folded.invalidateCaches()
    outer.addMesh(folded)
    source = tmp_path/'folded.stl'
    mm.saveMesh(outer, source)
    assert mm.findSelfCollidingTrianglesBS(mm.MeshPart(folded)).count()
    filename = tmp_path/'result.stl'
    data = engine.run(source, destination=filename,
                      settings=engine.Settings(.02, disable_cuda=True, remove_small_shells=False),
                      work_dir=tmp_path/'job')
    assert data['algorithm'] == 'surface_solid_union'
    assert engine.valid(engine.diagnostics(mm.loadMesh(filename), mm))
    assert data['source_deviation']['vertices_over_quality'] == 0
    assert len(data['surface_union']['attempts']) >= 1
    assert json.dumps(engine.clean_json(data), allow_nan=False)


@pytest.mark.parametrize('corner_only', [False, True])
def test_stl_preserves_two_touching_bodies(tmp_path, monkeypatch, corner_only):
    left = cube(0, 1)
    right = cube(1, 1)
    right.transform(mm.AffineXf3f.translation(mm.Vector3f(0, 1, int(corner_only))))
    left.addMesh(right)
    # Interleave the triangles, as in an arrangement. Welding one four-face
    # edge during STL import joins the two distinct solids.
    faces = mn.getNumpyFaces(left.topology)
    mesh = mn.meshFromFacesVerts(np.random.default_rng(0).permutation(faces), mn.getNumpyVerts(left))
    before = engine.diagnostics(mesh, mm)
    report = {'surface_union': {}, 'acceleration': {'cuda_disabled': True}, 'warnings': []}
    if corner_only:
        # Reproduce a contact that survives the initial move. MeshLib can
        # split its fans again on import, while Blender welds the position.
        monkeypatch.setattr(mm, 'relax', lambda *_: None)
    repaired, checked = su.stabilize_stl_contacts(mesh, mesh, before, mm, engine.Settings(.005),
                                                    engine.Progress(lambda _: None), report, tmp_path)
    audit = report['surface_union']['stl_contacts']
    assert audit['accepted'] and audit['before_stl']['components'] == (2 if corner_only else 1)
    assert repaired.topology == mesh.topology and checked['components'] == 2
    assert audit['displacement']['upper_bound_mm'] < .00005
    assert audit['fidelity']['accepted'] and engine.valid(audit['after_stl'])
    assert su._stl_connectivity(repaired, tmp_path/'result.stl', mm, before, [12, 12])[0]
    assert mm.findCloseVertices(mesh, 0.).count() == (2 if corner_only else 4)
    assert mm.findCloseVertices(repaired, 0.).count() == 0
    if corner_only:
        assert audit['float32_adjustments'] == 2


def test_adjacent_floats_separate_coincident_fans_and_preserve_their_edges(tmp_path):
    solids = cube(0, 1)
    solids.addMesh(mm.makeCube(mm.Vector3f.diagonal(1), mm.Vector3f(1, 1, 1)))
    coincident = mm.findCloseVertices(solids, 0.)
    assert coincident.count() == 2
    affected = mm.getIncidentFaces(solids.topology, coincident)
    separate = su._separate_rounded_contacts(solids, solids, coincident, affected, mm)
    assert not mm.findCloseVertices(separate, 0.).count() and separate.topology == solids.topology
    assert mm.findCloseVertices(solids, 0.).count() == 2
    assert su._stl_connectivity(separate, tmp_path/'fans.stl', mm, engine.diagnostics(solids, mm), [12, 12])[0]


def test_zero_area_boolean_triangle_may_open_but_a_real_face_may_not_flip():
    indices = np.array([[0, 1, 2]], dtype=np.int32)
    def triangle(y):
        return mn.meshFromFacesVerts(indices, np.array([[0, 0, 0], [1, 0, 0], [.5, y, 0]], dtype=np.float32))
    flat, opened, reversed_face = triangle(0), triangle(1e-5), triangle(-1e-5)
    faces = flat.topology.getValidFaces()
    assert su._contact_faces_preserved(flat, opened, faces, mm)
    assert not su._contact_faces_preserved(opened, reversed_face, faces, mm)
    assert not su._contact_faces_preserved(flat, flat, faces, mm)


def test_budget_rescue_caps_native_edge_collapses():
    from mesh_repair_blender.core import reduction
    mesh = cube(0, 1)
    options = mm.SubdivideSettings()
    options.maxEdgeLen = .08
    mm.subdivideMesh(mesh, options)
    before = mesh.topology.numValidFaces()
    target = before-100
    result, _ = reduction.propose_reduction(mesh, mm, engine.Settings(.01, simplify_curved=True),
        engine.Progress(lambda _: None), prepared=reduction.prepare_reduction(mesh, mm, components=1),
        single_pass=True, endpoint_only=True, target_faces=target)
    assert target <= result.topology.numValidFaces() < before
    assert mesh.topology.numValidFaces() == before and engine.valid(engine.diagnostics(result, mm))
