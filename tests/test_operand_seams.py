"""Regression cases for tiny folds in exact Boolean outputs and packed seams."""
import math

import numpy as np
import pytest
from meshlib import mrmeshpy as mm, mrmeshnumpy as mn

from mesh_repair_blender.core import engine, reduction, surface_union as su


def box(size=1., x=0.):
    return mm.makeCube(mm.Vector3f.diagonal(size), mm.Vector3f(x, 0., 0.))


def folded_edges(size, limit=100):
    """Push narrow triangular flaps through the two sides of a subdivided solid."""
    m = box(size)
    params = mm.SubdivideSettings()
    params.maxEdgeLen = .08*size
    params.maxEdgeSplits = 10000
    params.smoothMode = False
    params.maxDeviationAfterFlip = 0
    mm.subdivideMesh(m, params)
    m.pack()
    v, f = mn.getNumpyVerts(m), mn.getNumpyFaces(m.topology)
    for i in np.flatnonzero((v[f, 2] > .99*size).all(axis=1)):
        row = v[f[i]]
        for axis in (0, 1):
            side = row[:, axis] == 0
            if side.sum() != 2:
                continue
            tip = row[side].mean(axis=0)
            tip[[axis, 2]] -= .0001*size
            m.splitFace(mm.FaceId(int(i)), mm.Vector3f(*tip))
            limit -= 1
            break
        if not limit:
            break
    m.invalidateCaches()
    return m


@pytest.mark.parametrize('scale', [.5, 2.])
def test_repair_folded_operand_keeps_other_body_and_verifies_whole(tmp_path, monkeypatch, scale):
    damaged = folded_edges(scale)
    model = mm.Mesh(damaged)
    model.addMesh(box(scale, 2*scale))
    before = engine.diagnostics(model, mm)
    assert before['self_intersecting_faces'] > 64
    calls = []

    def rounded(part, operation, *args):
        # Simulate float conversion in the exact solver. The geometry,
        # recovery, union and independent checks use the actual native SDK.
        calls.append(operation)
        return mm.Mesh(damaged)

    monkeypatch.setattr(su, '_exact', rounded)
    job = {'acceleration': {'cuda_disabled': True}}
    result, after = su.repair_assembly(
        model, before, mm, engine.Settings(.002*scale), engine.Progress(lambda _: None),
        job, lambda _: None, tmp_path, model)
    assert calls == ['union']
    assert engine.valid(after) and after['components'] == 2
    assert result.volume() == pytest.approx(2*scale**3, rel=1e-5)
    assert engine.diagnostics(model, mm) == before
    union = job['surface_union']
    assert union['method'] == 'verified_seams'
    assert union['attempts'][0]['seams']['surface']['accepted']
    op = next(op for op in union['operands'] if op['has_self_intersection'])
    assert op['attempts'][0]['seams']['accepted']


def test_small_contact_falls_back_from_relaxation_on_original_boolean(tmp_path, monkeypatch):
    damaged = folded_edges(1., 2)
    assert 0 < engine.diagnostics(damaged, mm)['self_intersecting_faces'] <= 64
    report = {'acceleration': {'cuda_disabled': True}, 'surface_union': {}}
    report['surface_union']['acceleration'] = report['acceleration']
    step = {}

    def failed(mesh, info, sdk, settings, tracker, audit, *args, **kwargs):
        audit['reconstruction_local_repair'] = {'accepted': False}
        return mesh, info

    from mesh_repair_blender.core import boolean_seams
    monkeypatch.setattr(engine, 'repair_reconstruction_intersections', failed)
    monkeypatch.setattr(boolean_seams, 'repair_boolean_residual',
                        lambda original, mesh, info, *args: (mesh, info, {}))
    _, after = su._clean_boolean(damaged, damaged, damaged, mm, engine.Settings(.002),
                                 engine.Progress(lambda _: None), report, step, tmp_path, math.inf)
    assert engine.valid(after) and step['seams']['accepted']


def test_changed_triangle_proof_is_bidirectional_even_when_ids_change():
    cube = box()
    changed = mm.Mesh(cube)
    changed.splitFace(mm.FaceId(0), mm.Vector3f(.3, .6, -.0001))
    changed.packOptimally(False)
    for left, right in ((cube, changed), (changed, cube)):
        proof = reduction.verify_retriangulation_bound(left, right, .001, mm, {'cuda_disabled': True}, math.inf)
        assert proof['verified'] and proof['upper_bound_mm'] <= .001
    extra = mm.Mesh(cube)
    extra.addMesh(box(.1, 2.))
    for left, right in ((cube, extra), (extra, cube)):
        proof = reduction.verify_retriangulation_bound(left, right, .001, mm, {'cuda_disabled': True}, math.inf)
        assert not proof['verified']


def test_strict_mode_never_accepts_measured_seam_repair(tmp_path, monkeypatch):
    from mesh_repair_blender.core import surface_recovery
    raw = folded_edges(1.)
    report = {'acceleration': {'cuda_disabled': True}}
    report['surface_union'] = dict(report)

    def forbidden(*args, **kwargs):
        pytest.fail('strict mode invoked measured recovery')

    monkeypatch.setattr(surface_recovery, 'recover_union', forbidden)
    try:
        su._clean_boolean(raw, raw, raw, mm, engine.Settings(.002, strict_tolerance=True),
                          engine.Progress(lambda _: None), report, {}, tmp_path, math.inf)
    except ValueError as exc:
        assert 'пересекающихся' in str(exc)


def test_closed_but_displaced_operand_fails_source_check():
    from mesh_repair_blender.core import surface_recovery
    raw = folded_edges(1.)
    source = box(x=.1)
    step = {}
    with pytest.raises(ValueError, match='допуск'):
        surface_recovery.recover_union(
            source, source, raw, mm, engine.Settings(.002), engine.Progress(lambda _: None),
            {'acceleration': {'cuda_disabled': True}}, math.inf, step)
    assert not step['surface']['accepted'] and not step.get('accepted')


def test_hull_retriangulation_requires_independent_verification():
    raw = box()
    hull = mm.Mesh(raw)
    hull.splitFace(mm.FaceId(0), mm.Vector3f(.3, .6, 0.))
    body = raw, engine.diagnostics(raw, mm)
    reference = hull, engine.diagnostics(hull, mm)
    assert not su._verify_overlap(body, reference, raw, mm, 2., .01, .002, {})
    audit = {}
    assert su._verify_overlap(body, reference, raw, mm, 2., .01, .002, audit,
                              repaired_seams=True, acceleration={'cuda_disabled': True})
    assert audit['hull_cleanup']['method'] == 'repacked_patch_bounds'
    assert audit['distance_mm'] + audit['hull_cleanup']['upper_bound_mm'] <= .002
    open_mesh = mm.Mesh(raw)
    open_mesh.deleteFaces(mn.faceBitSetFromBools(np.arange(12) == 0))
    assert not su._verify_overlap(body, reference, open_mesh, mm, 2., .01, .002, {}, repaired_seams=True)


def test_distance_only_miss_protects_both_sides_and_adds_new_contacts(tmp_path, monkeypatch):
    source = box()
    subdivide = mm.SubdivideSettings()
    subdivide.smoothMode = False
    subdivide.maxDeviationAfterFlip = 0
    subdivide.maxEdgeLen = .05
    subdivide.maxEdgeSplits = 10000
    mm.subdivideMesh(source, subdivide)
    source.pack()
    report = {'acceleration': {'cuda_disabled': True}, 'algorithm': 'surface_solid_union',
              'surface_union': {'method': 'verified_seams'}, 'warnings': [], 'steps': [],
              'after': engine.diagnostics(source, mm)}
    attempts = []

    def propose(mesh, sdk, settings, tracker, **options):
        assert mesh is source
        assert 'deferred' not in options
        points = set(map(tuple, options.get('frozen_points', [])))
        attempts.append(points)
        if not points:
            moved = box()
            subdivide.maxEdgeLen = .14
            mm.subdivideMesh(moved, subdivide)
            moved.points[mm.VertId(0)] += mm.Vector3f(-.018, 0., 0.)
            moved.invalidateCaches()
            return moved, [{'kind': 'curved'}]
        assert options['protect_contacts']
        return (folded_edges(1., 2) if len(attempts) == 3 else box()), [{'kind': 'curved'}]

    monkeypatch.setattr(reduction, 'propose_reduction', propose)
    result = engine.simplify_attempts(source, None, mm, engine.Settings(.01, simplify_curved=True),
                                      engine.Progress(lambda _: None), report, lambda _: None, tmp_path)
    assert len(attempts) == 4 and attempts[2] < attempts[3]
    assert report['simplification']['search_stop'] == 'accepted_protected_surface'
    assert engine.valid(engine.diagnostics(result, mm))


@pytest.mark.parametrize('scale', [.25, 1., 3.])
def test_small_fold_classification_tracks_tolerance_and_size(scale):
    from mesh_repair_blender.core import surface_recovery as sr
    body = folded_edges(scale, 7)
    hits = mm.findSelfCollidingTrianglesBS(mm.MeshPart(body))
    count = hits.count()
    tracker = engine.Progress(lambda _: None)
    report = {'acceleration': {'cuda_disabled': True}}
    narrow, broad = {}, {}
    for ratio, audit in ((.004, broad), (.04, narrow)):
        settings = engine.Settings(ratio*scale, remove_small_shells=True, disable_cuda=True)
        result = sr.repair_fine_contacts(body, hits, mm, settings, tracker, report, math.inf, audit)
        if audit is broad:
            assert result is None and audit['reason'] == 'broad_contacts'
        else:
            assert result is not None and engine.valid(result[1])
            assert audit['accepted'] and audit['surface']['accepted']
            assert audit['final_intersecting_faces'] == 0
    assert mm.findSelfCollidingTrianglesBS(mm.MeshPart(body)).count() == count > 0
