"""Synthetic open shells, small components, and deliberately wrong closures."""
from dataclasses import replace

import numpy as np
import pytest
from meshlib import mrmeshpy as mm, mrmeshnumpy as mn

from mesh_repair_blender.core import engine, surface_recovery as sr, surface_union


def box(pos, size):
    return mm.makeCube(mm.Vector3f(*size), mm.Vector3f(*pos))


def open_end():
    m = box((-1, 0, 0), (2, 1, 1))
    v, f = mn.getNumpyVerts(m), mn.getNumpyFaces(m.topology)
    m.deleteFaces(mn.faceBitSetFromBools(np.all(v[f][:, :, 0] == 1, axis=1)))
    return m


def joint(copies=1):
    mesh = open_end()
    mesh.addMesh(box((0, -.5, -.5), (1.5, 2, 2)))
    if copies == 2:
        other = mm.Mesh(mesh)
        other.transform(mm.AffineXf3f.translation(mm.Vector3f(0, 3, 0)))
        mesh.addMesh(other)
    mesh.pack()
    return mesh


def attempt(source, tmp_path, settings):
    before = engine.diagnostics(source, mm)
    report = {'acceleration': {'cuda_disabled': True}}
    mesh, info = sr.recover(source, mm, settings, engine.Progress(lambda _: None), report, tmp_path)
    assert engine.diagnostics(source, mm) == before
    return mesh, info, report['surface_recovery']


@pytest.mark.parametrize('scale,transformed,copies', [(1, False, 1), (.5, True, 1), (10, True, 2)])
def test_only_interior_caps_may_disappear_in_union(tmp_path, scale, transformed, copies):
    mesh = joint(copies)
    vertices, faces = mn.getNumpyVerts(mesh), mn.getNumpyFaces(mesh.topology)
    if transformed:
        vertices = vertices @ np.array([[.6, .8, 0], [-.8, .6, 0], [0, 0, 1]]) + [.3, 4.1, -7.25]
        faces = faces[::-1].copy()
    source = mn.meshFromFacesVerts(faces, (vertices*scale).astype(np.float32))
    repaired, info, audit = attempt(source, tmp_path, engine.Settings(.002*scale, remove_small_shells=True))
    assert audit['accepted'] and audit['temporary_rims'] == copies
    assert engine.valid(info) and info['components'] == copies
    assert repaired.volume() == pytest.approx(copies*7*scale**3, rel=1e-5)
    assert audit['surface']['accepted'] and audit['occupancy']['inside'] > 0


def test_exposed_lid_rejected_even_if_it_only_reuses_input_vertices(tmp_path, monkeypatch):
    def unnecessary(*args, **kwargs):
        pytest.fail('a non-intersecting shell does not need an arrangement')
    monkeypatch.setattr(surface_union, '_arrangement', unnecessary)
    mesh, _, audit = attempt(open_end(), tmp_path, engine.Settings(.01))
    assert mesh is None and not audit['accepted']
    assert audit['surface']['vertices']['accepted']
    assert audit['surface']['result_to_input_mm'] > .1


def test_intersecting_exterior_cap_is_not_a_valid_seam(tmp_path):
    mesh = open_end()
    mesh.addMesh(box((0., -.5, -.5), (1.5, 1., 2.)))
    result, _, audit = attempt(mesh, tmp_path, engine.Settings(.002))
    assert result is None and not audit['accepted']
    assert 'заплатка' in audit['reason']


def test_unmatched_cap_samples_must_be_strictly_inside_the_retained_solid():
    source = open_end()
    retained = box((-1, 0, 0), (2, 1, 1))
    triangle = np.array([[[0, .3, .3], [0, .6, .3], [0, .6, .6]]], dtype=np.float32)
    args = source, retained, mm, .002, {'cuda_disabled': True}, float('inf')
    assert sr._verify_caps(triangle, *args) == 7
    for x in (.999, 1., 1.25):
        triangle[:, :, 0] = x
        with pytest.raises(ValueError, match='заплатка'):
            sr._verify_caps(triangle, *args)


def test_exhausted_budget_leaves_input_and_fallback_intact(tmp_path, monkeypatch):
    def fail(*args, **kwargs):
        raise TimeoutError('solver timeout')
    monkeypatch.setattr(surface_union, '_arrangement', fail)
    result, _, audit = attempt(joint(), tmp_path, engine.Settings(.002))
    assert result is None and not audit['accepted'] and audit['reason'] == 'solver timeout'


def test_only_fragments_supported_by_a_larger_surface_can_be_removed():
    source = mm.makeUVSphere(1., 16, 16)
    vertices = mn.getNumpyVerts(source)
    ids = mn.getNumpyFaces(source.topology)[0]
    fragment = mn.meshFromFacesVerts(np.array([[0, 1, 2]], dtype=np.int32), vertices[ids].copy())
    source.addMesh(fragment)
    source.addMesh(box((2, 0, 0), (.1, .1, .1)))
    settings = engine.Settings(.002, remove_small_shells=True)
    accel, audit = {'cuda_disabled': True}, {}
    result = sr._supported_core(source, mm, settings, audit, accel)
    assert audit['redundant_fragments'] == audit['redundant_faces'] == 1
    assert result.topology.isClosed() and engine.topology_info(result, mm)['components'] == 2
    intact = sr._supported_core(source, mm, replace(settings, remove_small_shells=False), {}, accel)
    assert engine.topology_info(intact, mm)['components'] == 3


def test_winding_detects_a_filled_gap_of_equal_bounding_size():
    left = box((0, 0, 0), (.4, 1, 1))
    left.addMesh(box((.6, 0, 0), (.4, 1, 1)))
    gap_filled = box((0, 0, 0), (1, 1, 1))
    assert not sr.check_occupancy(left, gap_filled, mm, .002, {})


def test_open_sphere_with_buried_intersecting_rim_avoids_voxels(tmp_path, monkeypatch):
    # A sphere enters a block. A second insert crosses its missing end,
    # entirely inside the block, plus a detached triangle near the surface.
    shell = mm.makeUVSphere(1., 16, 16)
    expected = shell.volume()/2 + 1.5*3*3
    vertices, faces = mn.getNumpyVerts(shell), mn.getNumpyFaces(shell.topology)
    shell.deleteFaces(mn.faceBitSetFromBools(vertices[faces].mean(axis=1)[:, 0] > .67))
    shell.pack()
    shell.addMesh(box((0., -1.5, -1.5), (1.5, 3., 3.)))
    shard = mn.getNumpyVerts(shell)[mn.getNumpyFaces(shell.topology)[1]].copy()
    shard[:, 0] += .00012
    shell.addMesh(mn.meshFromFacesVerts(np.array([[0, 1, 2]], dtype=np.int32), shard))
    shell.addMesh(box((.4, -1.1, -.25), (.7, 2.25, .35)))
    path = tmp_path/'assembly.stl'
    mm.saveMesh(shell, path)
    monkeypatch.setattr(engine, 'sparse_repair', lambda *a, **kw: pytest.fail('unnecessary voxels'))
    report = engine.run(path, settings=engine.Settings(.002, disable_cuda=True, remove_small_shells=True),
                        work_dir=tmp_path/'job', array_output=(tmp_path/'v.npy', tmp_path/'f.npy'))
    assert report['algorithm'] == 'surface_solid_union'
    assert engine.valid(report['after']) and report['after']['components'] == 1
    assert report['after']['signed_volume_mm3'] == pytest.approx(expected, rel=1e-5)
    assert report['source_deviation']['vertices_over_quality'] == 0
    if report.get('surface_recovery'):
        assert report['surface_recovery']['accepted']
        assert report['surface_recovery']['redundant_fragments'] == 1
