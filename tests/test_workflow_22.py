"""Spatial repair, surface checks and material transfer with public geometry."""
import math

import numpy as np
import pytest
from meshlib import mrmeshpy as mm, mrmeshnumpy as mn

from mesh_repair_blender import attributes
from mesh_repair_blender.core import engine, layers, measure, probe, regions, work
from mesh_repair_blender.core.policy import Policy
from test_regional_repair import warped


def test_unrelated_defects_share_measurement_without_a_global_four_try_limit():
    a, b = mm.Mesh(), mm.Mesh()
    for i in range(30):
        meshes = warped()
        for target, part in zip((a, b), meshes):
            part.transform(mm.AffineXf3f.translation(mm.Vector3f(i*2., 0, 0)))
            target.addMesh(part)
    audit = {'surface': {}}
    measure.measure(a, b, mm, .002, {}, audit['surface'])
    result, info = regions.improve(a, b, engine.diagnostics(b, mm), mm, .002, {}, math.inf, audit)
    assert audit['surface']['accepted'] and engine.valid(info) and len(audit['rounds']) == 1
    assert len(audit['rounds'][0]['insertions']) == len(audit['rounds'][0]['local_verdicts']) == 30
    assert result.topology.numValidVerts() == 30*9


def test_a_far_miss_advances_to_frozen_rim_then_layer_check(monkeypatch):
    a, b = warped(.04)
    audit = {'surface': {}}
    measure.measure(a, b, mm, .002, {}, audit['surface'])
    assert audit['surface']['max_mm'] > .004
    monkeypatch.setattr(regions, '_remesh', lambda *args: (_ for _ in ()).throw(ValueError('unavailable')))
    regions.improve(a, b, engine.diagnostics(b, mm), mm, .002, {}, math.inf, audit)
    assert list(dict.fromkeys(item['op'] for item in audit['rounds'])) == ['OP-7', 'OP-10']


def test_ledger_orders_only_valid_whole_snapshots_and_resets():
    mesh = mm.makeCube()
    info = engine.diagnostics(mesh, mm)
    report = {}
    with work.collecting(report) as ledger:
        ledger.offer(mesh, dict(info, self_intersecting_faces=1), 'invalid', {}, mm)
        for q in [.4, .2, .3]:
            ledger.offer(mesh, info, 'trial', dict(max_mm=q, level='OVER'), mm)
        assert len(ledger.saved) == 2 and len(report['candidates']) == 3
        mesh.deleteFaces(mesh.topology.getValidFaces())
        trial, _, review = ledger.best()
        assert trial.topology.numValidFaces() == 12 and review['max_mm'] == .2
        assert sum(r['selected'] for r in report['candidates']) == 1
    assert work.active() is None


def test_two_sided_layer_classifier_respects_closed_thin_wall_and_reverse():
    a = mm.makeCube(mm.Vector3f(1, 1, .001), mm.Vector3f())
    v, f = mn.getNumpyVerts(a), mn.getNumpyFaces(a.topology)
    assert not any(x.any() for x in layers.sides(a, v[f], mm, .002))
    assert layers.sides(a, v[f[:, ::-1]], mm, .002)[2].all()


@pytest.mark.parametrize('height,removed', [(.9998, True), (1.0002, True), (1.01, False)])
def test_displaced_extra_sheet_requires_surface_support(height, removed):
    a = mm.makeCube(mm.Vector3f.diagonal(1.), mm.Vector3f())
    v = np.array([[.2, .3, height], [.35, .3, height], [.28, .4, height]], np.float32)
    a.addMesh(mn.meshFromFacesVerts(np.array([[0, 1, 2]], np.int32), v))
    audit = {}
    result = layers.supported_skins(a, mm, .002, audit)
    assert (result.topology.numValidFaces() == 12) == removed
    assert bool(audit.get('accepted')) == removed
    assert a.topology.numValidFaces() == 13


def test_check_rim_and_boolean_measurements_are_separate_from_qem():
    a = mm.makeCube()
    a.topology.deleteFace(mm.FaceId(0))
    a.pack()
    sample = probe.survey(a, mm, None, math.inf)
    assert sample['samples'][0]['kind'] == 'rim' and sample['trials'][0]['solved'] == 1
    assert not a.topology.isClosed()
    a = mm.makeCube()
    b = mm.makeCube()
    b.transform(mm.AffineXf3f.translation(mm.Vector3f(.1, .2, .3)))
    a.addMesh(b)
    sample = probe.survey(a, mm, mm.findSelfCollidingTrianglesBS(mm.MeshPart(a)), math.inf)
    assert sample['samples'][0]['kind'] == 'seam' and sample['samples'][0]['op'] == 'OP-8'
    assert sample['trials'][-1]['solved'] >= 1


def test_uv_exact_permutation_and_projected_weights():
    source = np.array([[[0, 0, 0], [1, 0, 0], [0, 1, 0]]], np.float32)
    vertices = np.vstack([source[0], [.25, .35, .01]])
    indices, w, exact = attributes._correspondence(source, vertices, np.array([[1, 0, 2], [0, 1, 3]]))
    assert exact == 1 and np.array_equal(indices, [0, 0])
    assert np.allclose(w[0], np.eye(3)[[1, 0, 2]]) and np.allclose(w[1, 2], [.4, .25, .35])


def test_thin_wall_never_receives_general_local_exception():
    evidence = dict(accepted=True, cpu_confirmed=True, centers_mm=[[0., 0., 0.]], radius_mm=.001,
                    directions={'sample': {'affected_area_fraction': .00001}})
    for kind, allowed in [('plane', False), ('thin_wall', False), ('curve', True)]:
        assert Policy(.01, defect_types=frozenset({kind})).judge(.0108, allowance=evidence).accepted == allowed


def test_boolean_slivers_are_checked_independently_and_detached_detail_survives():
    from mesh_repair_blender.core.surface_recovery import _solid_components
    mesh = mm.makeCube(mm.Vector3f.diagonal(1.), mm.Vector3f())
    for z in (.4, 1.0002, 2.):
        mesh.addMesh(mm.makeCube(mm.Vector3f(.008, .008, .00001), mm.Vector3f(.25, .25, z)))
    report = {}
    with work.collecting(report):
        result = _solid_components(mesh, mm, engine.Settings(.002, remove_small_shells=True))
    layer = report['boolean_layers'][0]
    assert layer['interior_faces'] == 12 and layer['near_faces'] == 12
    assert layer['proof']['verified'] and layer['retained_faces'] == 12
    assert engine.diagnostics(result, mm)['components'] == 2
    assert result.computeBoundingBox().max.z > 2.
