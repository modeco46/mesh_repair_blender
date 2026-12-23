"""Closed surfaces with sparse geometric defects. No input models required."""
import math

import numpy as np
import pytest
from meshlib import mrmeshpy as mm, mrmeshnumpy as mn

from mesh_repair_blender.core import engine, surface_fit as fit, surface_recovery as recovery


def cube(size=1.):
    return mm.makeCube(mm.Vector3f.diagonal(size), mm.Vector3f(0, 0, 0))


def verify(source, trial, audit, q=.002):
    return fit.verify_and_fit(source, trial, engine.diagnostics(trial, mm), mm, q,
                              {'cuda_disabled': True}, engine.Progress(lambda _: None), math.inf, audit)


@pytest.mark.parametrize('scale', [.1, 1., 20.])
def test_midpoint_defect_with_identical_vertices(scale):
    # The two diagonals of a warped quad have different centres.
    original = cube(scale)
    v, f = mn.getNumpyVerts(original), mn.getNumpyFaces(original.topology)
    v[6, 2] += .0052 * scale
    v = v.astype(np.float32)
    source = mn.meshFromFacesVerts(f, v)
    f[6:8] = [[7, 6, 5], [5, 4, 7]]
    trial = mn.meshFromFacesVerts(f, v)
    audit = {}
    q = .002 * scale
    result, after = verify(source, trial, audit, q)
    first = audit['local_fit']['attempts'][0]
    assert first['before']['vertices']['accepted'] and first['before']['result_to_input_mm'] > q
    assert first['samples'] == 1 and first['max_displacement_mm'] < q
    assert engine.valid(after) and audit['local_fit']['accepted']
    assert audit['surface']['accepted'] and audit['surface']['exterior_to_result_mm'] <= q
    assert np.array_equal(mn.getNumpyVerts(source), v)
    assert np.array_equal(mn.getNumpyVerts(trial), v)
    assert np.array_equal(mn.getNumpyFaces(result.topology), mn.getNumpyFaces(trial.topology))


@pytest.mark.parametrize('d', [-.0025, .0025])
def test_vertex_outlier_in_either_direction(d):
    source, trial = cube(), cube()
    trial.points[mm.VertId(6)] += mm.Vector3f(0., 0., d)
    trial.invalidateCaches()
    audit = {}
    _, after = verify(source, trial, audit)
    assert engine.valid(after) and audit['local_fit']['accepted']
    assert not audit['local_fit']['attempts'][0]['before']['vertices']['accepted']
    assert audit['surface']['vertices']['accepted']


def test_large_deformation_not_hidden_by_local_repair():
    trial = cube()
    trial.points[mm.VertId(6)] += mm.Vector3f(0., 0., .005)
    trial.invalidateCaches()
    audit = {}
    with pytest.raises(ValueError, match='допуск'):
        verify(cube(), trial, audit)
    assert 'local_fit' not in audit
    assert not audit['surface']['accepted']


def fin(size=1., distance=.0005):
    mesh = cube(size)
    tip = mesh.splitFace(mm.FaceId(0), mm.Vector3f(-distance, size/2, -distance))
    mesh.topology.flipEdge(mesh.topology.findEdge(mm.VertId(2), tip))
    mesh.invalidateCaches()
    return mesh


def test_opposite_faces_removed_only_within_tolerance():
    source = fin()
    assert mm.hasMultipleEdges(source.topology)
    audit = {}
    trial, after = verify(source, source, audit)
    assert after['triangles'] == 12 and audit['removed_fins']['triangles'] == 2
    assert engine.valid(after) and not mm.hasMultipleEdges(trial.topology)
    assert mm.hasMultipleEdges(source.topology)
    large = fin(distance=.01)
    assert fit.remove_fins(large, engine.diagnostics(large, mm), mm, .002, {})[0] is large


def test_protect_both_sides_of_close_contact_during_decimation():
    from mesh_repair_blender.core.reduction import _protect_contacts
    source = cube()
    source.addMesh(mm.makeCube(mm.Vector3f.diagonal(1.), mm.Vector3f(0., 0., 1.003)))
    frozen = mm.FaceBitSet()
    assert _protect_contacts(mm.MeshPart(source), [(0.4, 0.6, 1.)], frozen, mm, .002)
    groups = mm.MeshComponents.getAllComponents(mm.MeshPart(source))
    assert len(groups) == 2
    assert all(0 < (region & frozen).count() <= 2 for region in groups)


def test_closed_boolean_with_local_excess_reuses_surface(tmp_path, monkeypatch):
    model = cube()
    trial = cube()
    trial.points[mm.VertId(6)] += mm.Vector3f(0., 0., .0025)
    trial.invalidateCaches()
    info = dict(engine.diagnostics(model, mm), self_intersecting_faces=2)
    report = {'acceleration': {'cuda_disabled': True}}
    calls = []

    def solver(part, operation, *args):
        calls.append(operation)
        return mm.Mesh(trial)

    monkeypatch.setattr(recovery.su, '_exact', solver)
    result, after = recovery.su.repair_assembly(
        model, info, mm, engine.Settings(.002), engine.Progress(lambda _: None),
        report, lambda _: None, tmp_path, model)
    assert result is not None and engine.valid(after)
    assert calls == ['union']
    assert report['surface_union']['attempts'][0]['seams']['local_fit']['accepted']


def test_small_import_slit_can_use_component_route(tmp_path, monkeypatch):
    source = fin(.01, .0001)
    missing = mm.FaceBitSet()
    missing.autoResizeSet(mm.FaceId(0))
    source.deleteFaces(missing)
    source.addMesh(mm.makeCube(mm.Vector3f.diagonal(.05), mm.Vector3f(.005, -.01, -.01)))
    source.pack()
    report = {'acceleration': {'cuda_disabled': True}}
    monkeypatch.setattr(recovery.su, '_arrangement', lambda *a, **kw: pytest.fail('whole assembly rebuilt'))
    trial, after = recovery.recover(source, mm, engine.Settings(.011, remove_small_shells=False),
                                    engine.Progress(lambda _: None), report, tmp_path)
    assert report['surface_recovery']['small_rims']
    assert trial is not None and engine.valid(after)
    assert report['surface_union']['method'] == 'verified_seams'
    assert not mm.hasMultipleEdges(trial.topology)


def test_blender_transfer_rejects_a_closed_fin_before_publication(tmp_path):
    from mesh_repair_blender.core.transfer import write_indexed_mesh
    mesh = fin()
    assert engine.valid(engine.diagnostics(mesh, mm))
    outputs = tmp_path/'points.npy', tmp_path/'triangles.npy'
    with pytest.raises(ValueError, match='кратные рёбра'):
        write_indexed_mesh(mesh, outputs)
    assert not any(p.exists() for p in outputs)
