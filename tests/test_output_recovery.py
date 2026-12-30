"""Output invariants with synthetic geometry, independent of any customer's STL."""
from dataclasses import replace

import numpy as np
import pytest
from meshlib import mrmeshpy as mm, mrmeshnumpy as mn

from mesh_repair_blender.core import assembly, canonical, deviation, engine, inspection, intersections, transfer


DEFAULT = engine.Settings(.002, disable_cuda=True, voxel_policy='off', restore_sharp_edges=False,
                          remove_small_shells=True, limit_shell_size=True)


def box(side=1., xyz=(0., 0., 0.)):
    return mm.makeCube(mm.Vector3f.diagonal(side), mm.Vector3f(*xyz))


def repair(tmp_path, mesh, **kw):
    src = tmp_path/'in.stl'
    mm.saveMesh(mesh, src)
    return engine.run(src, settings=replace(DEFAULT, **kw), work_dir=tmp_path/'job',
                      array_output=(tmp_path/'v.npy', tmp_path/'f.npy'))


@pytest.mark.parametrize('limit', [False, True])
def test_welded_scrap_does_not_mask_other_loss(tmp_path, limit):
    mesh = mm.makeUVSphere(1., 16, 16)
    mesh.addMesh(box(2., (10., 0., 0.)))
    v = np.array([(5., 0., 0.), (5., .0001, 0.), (5., 0., .2), (5., .0001, .2)], np.float32)
    mesh.addMesh(mn.meshFromFacesVerts(np.array([(0, 1, 2), (1, 3, 2)], np.int32), v))
    r = repair(tmp_path, mesh, quality_mm=.01, weld_close_vertices=True, limit_shell_size=limit)
    fragments = r['source_deviation']['welded_fragments']
    assert r['after']['components'] == (2 if limit else 1)
    assert (fragments['remaining_vertices_over_quality'] == 0) == limit
    assert r['verdict']['accepted'] == limit
    assert bool(r.get('requires_confirmation')) != limit


def test_small_face_count_is_not_a_physical_size():
    mesh = box()
    mesh.addMesh(box(.001, (10., 0., 0.)))
    mesh.addMesh(box(2., (20., 0., 0.)))
    debris = inspection.small_shell_faces(mesh, mm, max_diagonal=.004)
    assert debris.count() == 12
    assert mesh.computeBoundingBox(debris).diagonal() < .004


def test_measurement_failure_requires_review(tmp_path, monkeypatch):
    def fail(*args, **kwargs):
        raise RuntimeError('unavailable')
    monkeypatch.setattr(deviation, 'source_deviation', fail)
    result = repair(tmp_path, box())
    assert result['verdict']['level'] == 'UNKNOWN'
    assert result['requires_confirmation']


@pytest.mark.parametrize('n', [32, 33, 100])
def test_nested_solid_not_counted_twice(tmp_path, n):
    mesh = box(10.)
    mesh.addMesh(box(6., (2., 2., 2.)))
    for i in range(n-2):
        mesh.addMesh(box(1., (20.+i*2, 0., 0.)))
    out = repair(tmp_path, mesh)
    assert out['after']['signed_volume_mm3'] == pytest.approx(1000+n-2)
    assert out['after']['components'] == n-1
    if n > 32:
        assert out['deleted']['nested_solids']['components'] == 1


def test_bbox_containment_does_not_prove_nesting():
    mesh = mm.makeTorus(3, 1, 40, 20)
    mesh.addMesh(box(.4, (-.2, -.2, -.2)))
    out, info = assembly.exterior_components(mesh, engine.diagnostics(mesh, mm), mm, {})
    assert info['components'] == 2 and out is mesh


def test_large_assembly_retains_protected_cavity(tmp_path):
    mesh = box(10.)
    cavity = box(6., (2., 2., 2.))
    cavity.topology.flipOrientation()
    mesh.addMesh(cavity)
    for i in range(32):
        mesh.addMesh(box(1., (20.+i*2, 0., 0.)))
    report = repair(tmp_path, mesh, preserve_cavities=True)
    assert report['after']['signed_volume_mm3'] == pytest.approx(1000-216+32)
    assert report['cavities']['preserved'] == 1


@pytest.mark.parametrize('simplify, planar', [(False, False), (True, False), (False, True), (True, True)])
def test_collinear_seam_on_single_body(tmp_path, simplify, planar):
    mesh = box()
    v, f = mn.getNumpyVerts(mesh), mn.getNumpyFaces(mesh.topology)
    a, b, c = np.roll(f[0], 1)
    mid = len(v)
    v = np.vstack([v, .5*(v[a]+v[b])])
    f = np.vstack([f[1:], [a, mid, c], [mid, b, c], [a, b, mid]])
    result = repair(tmp_path, mn.meshFromFacesVerts(f, v), simplify_curved=simplify, collapse_coplanar=planar)
    a, b, c = np.load(tmp_path/'v.npy')[np.load(tmp_path/'f.npy')].astype(float).transpose(1, 0, 2)
    assert np.all(np.linalg.norm(np.cross(b-a, c-a), axis=1) > 0)
    assert result['after']['signed_volume_mm3'] == pytest.approx(1.)
    assert not result.get('voxel_passes') and result['output_intersections']['pairs'] == 0


@pytest.mark.parametrize('z, protected, accepted', [(1., False, True), (.9, False, False), (1., True, False)])
def test_local_separation_is_verified_and_bounded(z, protected, accepted):
    mesh = box()
    mesh.addMesh(box(1., (.2, .2, z)))
    info = engine.diagnostics(mesh, mm)
    report, capture = {'acceleration': {'cuda_disabled': True}}, {}
    before = canonical.signature(mesh)
    trial, after = intersections.validate(mesh, mesh, info, mm, replace(DEFAULT, strict_tolerance=protected),
                                          report, capture=capture)
    assert canonical.signature(mesh) == before
    audit = report['output_intersections']
    assert audit['initial']['pairs'] > 0 and audit['accepted'] is accepted
    if accepted:
        assert engine.valid(after) and after['components'] == 2
        assert not len(intersections.check(trial, {})) and audit['retry']['pairs'] == 0
        assert audit['local_bound']['verified'] and audit['fidelity']['accepted']
        assert capture['max_deviation_mm'] <= DEFAULT.quality_mm
    else:
        assert trial is None and not capture


def test_export_reuses_single_canonical_order(tmp_path, monkeypatch):
    mesh = mm.makeUVSphere(1., 20, 20)
    digest, spec = canonical.signature(mesh)
    original = canonical.ordered_faces
    calls = []

    def count(*args):
        calls.append(1)
        return original(*args)
    monkeypatch.setattr(canonical, 'ordered_faces', count)
    audit = {}
    transfer.write_indexed_mesh(mesh, (tmp_path/'v.npy', tmp_path/'f.npy'), canonical=audit)
    assert len(calls) == 1
    out = mn.meshFromFacesVerts(np.load(tmp_path/'f.npy'), np.load(tmp_path/'v.npy'))
    assert canonical.signature(out) == (digest, spec) == (audit['sha256_out'], audit['output_grid'])


def test_boolean_cleanup_distinguishes_redundant_sheet_from_detached_part(tmp_path):
    from mesh_repair_blender.core import surface_union
    mesh = box()
    # Split at face centroids without rounding off the corners.
    v, f = mn.getNumpyVerts(mesh), mn.getNumpyFaces(mesh.topology)
    for _ in range(2):
        mids = len(v)+np.arange(len(f))
        v = np.vstack((v, v[f].mean(axis=1)))
        f = np.vstack([np.column_stack((f[:, i], f[:, (i+1)%3], mids)) for i in range(3)])
    mesh = mn.meshFromFacesVerts(f, v)
    # Both plates have twelve faces. Only one is within half q of the body.
    for height in (1.0002, 2.):
        mesh.addMesh(mm.makeCube(mm.Vector3f(.5, .5, .0002), mm.Vector3f(.25, .25, height)))
    audit = {'acceleration': {'cuda_disabled': True}}
    cleaned, after = surface_union._clean(mesh, mm, DEFAULT, None, audit, tmp_path, None)
    assert after['components'] == 2 and cleaned.computeBoundingBox().max.z > 2.
    support, = audit['supported_fragments']
    assert support['redundant_fragments'] == 1 and support['support_error_mm'] < .5*DEFAULT.quality_mm
