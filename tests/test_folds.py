"""Crossing and nearly coincident sheets in otherwise closed triangle meshes."""
import numpy as np
import pytest
from meshlib import mrmeshpy as mm, mrmeshnumpy as mn

from mesh_repair_blender.core import engine, folds, intersections
from mesh_repair_blender.core.inspection import inspect_mesh


def folded_prism(axis=2, gap=0., seed=0):
    # A fan from the wrong corner of a concave cap covers the notch
    # twice with opposite winding. Every directed edge still has a mate.
    xy = np.array([[0, 0], [4, 0], [4, 1], [1, 1], [1, 4], [0, 4]], dtype=float)
    points = np.column_stack((np.tile(xy, (2, 1)), np.repeat([0., 1.], 6)))
    points[9, 2] += gap
    triangles = [[0, i+1, i] for i in range(1, 5)]
    triangles += [[7, 6+i, 6+(i+1) % 6] for i in range(2, 6)]
    for i in range(6):
        j = (i+1) % 6
        triangles.extend([[i, j, j+6], [i, j+6, i+6]])
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(points))
    faces = np.argsort(order)[rng.permutation(triangles)]
    return mn.meshFromFacesVerts(faces.astype(np.int32), np.roll(points[order], axis-2, axis=1))


@pytest.mark.parametrize('axis, gap', [(0, 0.), (1, 1.e-6), (2, -2.e-6)])
def test_refold_concave_cap_without_moving_vertices(axis, gap):
    mesh = folded_prism(axis, gap, axis)
    assert mesh.topology.isClosed()
    audit = {}
    trial = folds.unfold(mesh, mm, .002, audit)
    assert audit['patches'] == 1 and audit['faces'] == 4
    assert audit['cancelled_area_mm2'] == pytest.approx(9.)
    assert np.array_equal(mn.getNumpyVerts(trial), mn.getNumpyVerts(mesh))
    assert engine.valid(engine.diagnostics(trial, mm))
    assert not len(intersections.check(trial, {}))
    assert trial.volume() == pytest.approx(7., abs=1.e-5)
    assert trial.area() == pytest.approx(30., abs=1.e-5)
    again = folds.unfold(trial, mm, .002, {})
    assert again is trial


def test_check_and_repair_coplanar_overlap(tmp_path):
    mesh = folded_prism()
    path = tmp_path/'arbitrary.stl'
    mm.saveMesh(mesh, path)
    settings = engine.Settings(.002, disable_cuda=True, voxel_policy='off')
    info = inspect_mesh(path, settings=settings, measure_tolerance=False)['info']
    assert info['folds']['patches'] == 1
    assert info['self_intersecting_faces'] > 0
    output = tmp_path/'out.stl'
    report = engine.run(path, output, settings=settings)
    assert report['output_intersections']['pairs'] == 0
    assert report['export_attempts'][-1]['exact']['pairs'] == 0
    assert not report.get('voxel_passes')
    assert mm.loadMesh(output).area() == pytest.approx(30.)


def test_cgal_checks_both_sides_of_spatial_split(monkeypatch):
    mesh = folded_prism()
    expected = intersections.check(mesh, {})
    assert len(expected) > 0
    monkeypatch.setattr(intersections, 'BLOCK', 14)
    assert np.array_equal(intersections.check(mesh, {}), expected)


def test_no_bridging_of_thin_gaps_or_folded_nonplanar_wall():
    box = mm.makeCube(mm.Vector3f.diagonal(1.), mm.Vector3f(0., 0., 0.))
    box.addMesh(mm.makeCube(mm.Vector3f.diagonal(1.), mm.Vector3f(0., 0., 1.000001)))
    assert folds.unfold(box, mm, .002, {}) is box
    assert folds.join_contacts(box, [], mm, .002, {}) is box
    shaped = folded_prism(gap=.001)
    assert folds.unfold(shaped, mm, .002, {}) is shaped


def test_contact_plane_overlap_is_local_and_bounded():
    a = mm.makeCube(mm.Vector3f.diagonal(1.), mm.Vector3f(0., 0., 0.))
    a.addMesh(mm.makeCube(mm.Vector3f.diagonal(1.), mm.Vector3f(.25, .25, 1.)))
    a.pack()
    v, f = mn.getNumpyVerts(a), mn.getNumpyFaces(a.topology)
    faces = np.flatnonzero(np.all(v[f][:, :, 2] == 1., axis=1))
    pairs = np.array([(i, j) for i in faces[:2] for j in faces[2:]])
    audit = {}
    assert folds.join_contacts(a, pairs[:1], mm, .002, {}) is a
    candidate = folds.join_contacts(a, pairs, mm, .002, audit)
    assert audit['planes'] == 2 and 0 < audit['maximum_shift_mm'] <= .002*.06
    out = mn.getNumpyVerts(candidate)
    assert np.array_equal(mn.getNumpyVerts(a), v)
    assert np.array_equal(v[v[:, 2] != 1.], out[v[:, 2] != 1.])
    assert np.all(out[f[faces[:2]], 2] > 1.)
    assert np.all(out[f[faces[2:]], 2] < 1.)


def test_no_export_on_independent_collision_even_when_native_says_clean(tmp_path, monkeypatch):
    source = tmp_path/'cube.stl'
    box = mm.makeCube(mm.Vector3f.diagonal(1.), mm.Vector3f(0., 0., 0.))
    mm.saveMesh(box, source)
    paths = tmp_path/'v.npy', tmp_path/'f.npy'
    monkeypatch.setattr(intersections, '_pairs', lambda v, f: np.array([[0, 1]]))
    with pytest.raises(RuntimeError, match='Точная проверка') as exc:
        engine.run(source, settings=engine.Settings(.002, disable_cuda=True, strict_tolerance=True),
                   array_output=paths, work_dir=tmp_path)
    assert exc.value.report['output_intersections']['accepted'] is False
    assert not any(path.exists() for path in paths)


def test_fold_exposed_after_boolean_is_checked_against_input():
    mesh = folded_prism(gap=1.e-6)
    source = folds.unfold(mesh, mm, .002, {})
    report = {'acceleration': {'cuda_disabled': True}, 'after': engine.topology_info(mesh, mm)}
    final, info, measured = folds.finish(source, mesh, mm, .002, report)
    assert final.area() == pytest.approx(30., abs=1.e-5) and engine.valid(info)
    assert measured['vertices_over_quality'] == 0
    assert report['final_folds']['accepted'] and report['final_folds']['exact']['pairs'] == 0
    source.transform(mm.AffineXf3f.translation(mm.Vector3f(0., 0., 10.)))
    assert folds.finish(source, mesh, mm, .002, report) is None
    assert not report['final_folds']['accepted']


def test_interior_vertex_survives_disk_retriangulation():
    original = folded_prism()
    v = mn.getNumpyVerts(original)
    faces = mn.getNumpyFaces(original.topology)
    # Split a cap triangle in a part of the polygon with genuine material.
    index = np.flatnonzero((v[faces, 2] == 1).all(axis=1) & ((v[faces, 0] == 4).sum(axis=1) == 2))[0]
    i, j, k = faces[index]
    faces = np.vstack((np.delete(faces, index, axis=0), [[i, j, len(v)], [j, k, len(v)], [k, i, len(v)]]))
    v = np.vstack((v, [.21*v[i]+.37*v[j]+.42*v[k]]))
    mesh = mn.meshFromFacesVerts(faces.astype(np.int32), v)
    final = folds.unfold(mesh, mm, .002, {})
    assert final.area() == pytest.approx(30.) and not len(intersections.check(final, {}))
    assert np.array_equal(mn.getNumpyVerts(final), mn.getNumpyVerts(mesh))
