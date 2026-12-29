"""Synthetic surfaces only. No private STL or name-based selection."""
import math
from types import SimpleNamespace

import numpy as np
import pytest
from meshlib import mrmeshpy as mm, mrmeshnumpy as mn

from mesh_repair_blender.core import adaptive, engine, holes, reduction, relief, surface_union as union


def cube(x=0):
    return mm.makeCube(mm.Vector3f.diagonal(1), mm.Vector3f(x, 0, 0))


def audit():
    return {'acceleration': {'cuda_disabled': True}}


def test_budget_is_per_job_and_only_charges_optional_work(monkeypatch):
    now = [10.]
    monkeypatch.setattr(adaptive, 'time', SimpleNamespace(monotonic=lambda: now[0]))
    job = {}
    for i in range(3):
        with adaptive.retry(job, 'test', now[0]+5) as (trial, stop):
            assert trial is not None and stop == now[0]+5
            now[0] += 1
        now[0] += 60
    with adaptive.retry(job, 'exhausted') as (trial, _):
        assert trial is None
    assert job['adaptive_repair']['elapsed_seconds'] == 3
    second = {}
    with adaptive.retry(second, 'other') as (trial, stop):
        assert trial is not None and stop == now[0] + 20
        now[0] += 20
        with pytest.raises(TimeoutError):
            adaptive.check_deadline(stop)
    with adaptive.retry(second, 'exhausted') as (trial, _):
        assert trial is None


@pytest.mark.parametrize(('offset', 'strict', 'verified', 'retried'), [
    (.007, False, True, False), (.009, False, True, True),
    (.009, True, False, False), (.011, False, False, False)])
def test_join_reserve_requires_new_whole_triangle_proof(offset, strict, verified, retried):
    patch = np.array([[[.1, .1, 1+offset], [.6, .2, 1+offset], [.6, .4, 1+offset]]], dtype=np.float32)
    job = audit()
    settings = engine.Settings(.01, strict_tolerance=strict)
    result = relief._verify_join(patch, cube(), mm, settings, job, math.inf)
    assert result['verified'] is verified
    assert bool(job.get('adaptive_repair')) == retried
    if retried:
        assert result['upper_bound_mm'] <= .95*settings.quality_mm
        assert job['adaptive_repair']['attempts'][0]['initial']['reason'] == 'sample_exceeds_tolerance'


def test_failed_fixed_rim_curvature_preserves_original_vertices(monkeypatch):
    body = cube()
    points = mn.getNumpyVerts(body).copy()
    faces = mn.getNumpyFaces(body.topology)
    body.deleteFaces(mn.faceBitSetFromBools((points[faces, 2] == 1).all(axis=1)))
    monkeypatch.setattr(holes, 'planar_boundary', lambda *args: False)

    def fail_curvature(*args):
        raise RuntimeError('cannot smooth')

    monkeypatch.setattr(mm, 'fillHoleNicely', fail_curvature)
    job = audit()
    fixed, report = holes.fill_simple_holes(body, mm, .02, job=job)
    assert engine.valid(engine.diagnostics(fixed, mm))
    assert body.topology.findNumHoles() == 1
    np.testing.assert_array_equal(points, mn.getNumpyVerts(fixed))
    assert report['details'][0]['method'] == 'fixed_rim_retry'
    assert job['adaptive_repair']['attempts'][0]['accepted']


@pytest.mark.parametrize('shift', [.002, .0124])
def test_conditioned_boolean_rolls_back_only_if_assembly_fails(tmp_path, monkeypatch, shift):
    model = cube()
    info = dict(engine.diagnostics(model, mm), self_intersecting_faces=4)
    settings = engine.Settings(.01, disable_cuda=True)
    job = audit()
    inputs = []

    def condition(mesh, sdk, q, *, scale=1., audit, **kwargs):
        assert q == settings.quality_mm
        audit.update(triangles=10, topology_preserved=True, distance_mm=q*.6)
        return (mesh, None) if scale == 1. else (cube(shift), .006)

    def exact(part, operation, *args):
        inputs.append(operation)
        return mm.Mesh(part)

    monkeypatch.setattr(union, '_condition_operand', condition)
    monkeypatch.setattr(union, '_exact', exact)
    result, after = union.repair_assembly(model, info, mm, settings, engine.Progress(lambda _: None),
                                         job, lambda _: None, tmp_path, model)
    assert engine.valid(after) and result is not None
    assert inputs == ['union'] * (2 if shift > .01 else 1)
    assert job['surface_union']['method'] == ('restore_operands' if shift > .01 else 'repair_operands')
    assert job['adaptive_repair']['attempts'][0]['accepted']
    assert settings.quality_mm == .01
    if shift > .01:
        assert job['adaptive_repair']['tested_surface_mm'] == .013
        assert job['surface_union']['operands'][0]['restored_original']
        np.testing.assert_array_equal(mn.getNumpyVerts(model), mn.getNumpyVerts(result))


def test_larger_step_is_only_a_verified_suggestion_and_honours_detail_limits():
    job = audit()
    source = cube()
    settings = engine.Settings(.01)
    check = union.surface_fidelity(source, cube(.0124), mm, .01, job['acceleration'])
    assert not check['accepted']
    job['tolerance_advice'] = {'detail_limit_mm': .012}
    union._test_larger_step(source, cube(.0124), check, mm, settings, job, math.inf)
    assert 'adaptive_repair' not in job
    job.pop('tolerance_advice')
    union._test_larger_step(source, cube(.03), check, mm, settings, job, math.inf)
    assert 'tested_surface_mm' not in job['adaptive_repair']
    for offset in (.0162, .0124, .015):
        result = cube(offset)
        measured = union.surface_fidelity(source, result, mm, .01, job['acceleration'])
        union._test_larger_step(source, result, measured, mm, settings, job, math.inf)
    assert job['adaptive_repair']['tested_surface_mm'] == .013
    assert len(job['adaptive_repair']['attempts']) == 3 and settings.quality_mm == .01


@pytest.mark.parametrize('busy_contact', [False, True])
def test_protected_probe_uses_repaired_reference_and_keeps_nominal_limit(tmp_path, monkeypatch, busy_contact):
    mesh = cube()
    params = mm.SubdivideSettings()
    params.maxEdgeLen = .25
    params.maxAngleChangeAfterFlip = 0.
    mm.subdivideMesh(mesh, params)
    original = engine.diagnostics(mesh, mm)
    job = dict(audit(), after=original, warnings=[], steps=[], algorithm='surface_repair')
    seen = []
    now = [10.]
    if busy_contact:
        job['surface_union'] = dict(method='contact_hull')
        clock = SimpleNamespace(monotonic=lambda: now[0])
        monkeypatch.setattr(engine, 'time', clock)
        monkeypatch.setattr(adaptive, 'time', clock)

    def propose(source, sdk, settings, tracker, **options):
        assert source is mesh
        frozen = options.get('frozen_points')
        seen.append(bool(frozen))
        # First pass fits the budget once but not three times. A slowdown
        # after scheduling the verified retry must not erase that result.
        now[0] += 21. if frozen else 8.
        if frozen:
            assert options['single_pass']
        candidate = cube()
        if not frozen:
            candidate.points[mm.VertId(0)] += mm.Vector3f(-.018, 0., 0.)
            candidate.invalidateCaches()
        return candidate, [{'kind': 'curved'}]

    monkeypatch.setattr(reduction, 'propose_reduction', propose)
    result = engine.simplify_attempts(mesh, None, mm, engine.Settings(.01, simplify_curved=True),
                                     engine.Progress(lambda _: None), job, lambda _: None, tmp_path)
    assert seen == ([False, True] if busy_contact else [False, False, True])
    assert job['simplification']['search_stop'] == 'accepted_protected_surface'
    assert job['simplification']['verification']['max_deviation_mm'] <= .01
    assert engine.valid(engine.diagnostics(result, mm))
    assert engine.diagnostics(mesh, mm) == original


def test_final_exterior_check_restores_verified_baseline(tmp_path, monkeypatch):
    source = tmp_path/'source.stl'
    mm.saveMesh(cube(), source)

    def changed(mesh, path, sdk, settings, tracker, report, *args):
        report['adaptive_repair'] = {'attempts': []}
        report['simplification'] = {'accepted': True, 'search_stop': 'accepted_protected_surface'}
        return cube(.011)

    monkeypatch.setattr(engine, 'simplify_attempts', changed)
    outputs = tmp_path/'v.npy', tmp_path/'f.npy'
    report = engine.run(source, settings=engine.Settings(.01, simplify_curved=True, disable_cuda=True),
                        work_dir=tmp_path/'job', array_output=outputs)
    assert report['adaptive_repair']['restored_verified_surface']
    assert not report['adaptive_repair']['after_reduction']['accepted']
    assert not report['simplification']['accepted']
    assert report['source_deviation']['vertices_over_quality'] == 0
    assert np.load(outputs[0])[:, 0].min() == pytest.approx(0)
