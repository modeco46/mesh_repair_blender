import json
import time

import numpy as np
import pytest
from meshlib import mrmeshpy as mm, mrmeshnumpy as mn

from mesh_repair_blender.core import engine, surface_union as su


def cube(x, width):
    return mm.makeCube(mm.Vector3f.diagonal(width), mm.Vector3f(x, 0, 0))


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
