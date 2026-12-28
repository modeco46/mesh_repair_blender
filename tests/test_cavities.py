"""Opposite winding has meaning only after geometric containment is established."""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from meshlib import mrmeshpy as mm, mrmeshnumpy as mn

from mesh_repair_blender.core import cavities, engine, plane_repair
from mesh_repair_blender.core.inspection import inspect_mesh
from mesh_repair_blender.core.reporting import report_html


DEFAULTS = engine.Settings(.002, simplify_curved=True, collapse_coplanar=True, weld_close_vertices=True,
                           remove_small_shells=True, restore_sharp_edges=False, voxel_policy='off', disable_cuda=True)
ON = replace(DEFAULTS, preserve_cavities=True)


def box(size, origin=(0, 0, 0), invert=False):
    part = mm.makeCube(mm.Vector3f.diagonal(size), mm.Vector3f(*origin))
    if invert:
        part.topology.flipOrientation()
    return part


def hollow():
    part = box(10)
    part.addMesh(box(6, (2, 2, 2), True))
    return part


def export(mesh, folder):
    path = folder/'input.stl'
    mm.saveMesh(mesh, path)
    return path


def volumes(mesh):
    return sorted(round(mesh.volume(region), 4) for region in mm.MeshComponents.getAllComponents(mm.MeshPart(mesh)))


def test_default_never_runs_detector_and_keeps_solid_union(tmp_path, monkeypatch):
    src = export(hollow(), tmp_path)
    monkeypatch.setattr(cavities, 'identify', lambda *a, **kw: pytest.fail('extra cavity scan'))
    assert not DEFAULTS.preserve_cavities
    assert 'cavities' not in inspect_mesh(src, settings=DEFAULTS, measure_tolerance=False)
    result = engine.run(src, settings=DEFAULTS, work_dir=tmp_path/'job')
    assert result['after']['components'] == 1 and result['after']['signed_volume_mm3'] == pytest.approx(1000.)


@pytest.mark.parametrize('reverse', [False, True])
def test_check_and_stl_preserve_small_cavity_without_editing_input(tmp_path, reverse):
    body = hollow()
    if reverse:
        body.topology.flipOrientation()
    src = export(body, tmp_path)
    original = src.read_bytes()
    check = inspect_mesh(src, settings=ON, measure_tolerance=False)
    assert check['cavities']['found'] == 1 and check['info']['components'] == 2
    assert 'В исходной сетке найдено 1.' in report_html(check)
    assert sum(item['kind'] == 'внутренняя полость' for item in check['shells']) == 1
    output = tmp_path/'out.stl'
    r = engine.run(src, output, settings=ON, work_dir=tmp_path/'job')
    assert src.read_bytes() == original
    assert r['status'] == 'repaired' and not r['warnings'] and not r.get('voxel_passes')
    assert r['cavities']['preserved'] == 1 and r['cavities']['protected_triangles'] == 12
    assert 'В исправленной сетке сохранено 1.' in report_html(r)
    assert r['before']['triangles'] == 24 and r['before']['closed_components'] == 2
    assert r['after']['internal_cavities'] == 1 and engine.valid(r['after'])
    assert volumes(mm.loadMesh(output)) == [-216., 1000.]
    assert r['source_deviation']['vertex_count'] == 16
    assert r['after']['signed_volume_mm3'] == pytest.approx(784.)


def test_islands_nested_voids_and_unrelated_small_parts(tmp_path):
    mesh = hollow()
    mesh.addMesh(box(4, (3, 3, 3)))
    mesh.addMesh(box(2, (4, 4, 4), True))
    mesh.addMesh(box(.2, (20, 0, 0)))
    src = export(mesh, tmp_path)
    files = (tmp_path/'v.npy', tmp_path/'f.npy')
    r = engine.run(src, settings=ON, array_output=files, work_dir=tmp_path/'work')
    result = mn.meshFromFacesVerts(np.load(files[1]), np.load(files[0]))
    assert volumes(result) == [-216., -8., 64., 1000.]
    assert r['cavities']['void_volume_mm3'] == pytest.approx(160.)
    assert r['cavities']['preserved'] == 2 and r['cavities']['islands'] == 1
    assert r['after']['signed_volume_mm3'] == pytest.approx(840.)


def test_matching_winding_nested_solid_stays_solid(tmp_path):
    mesh = box(10)
    mesh.addMesh(box(6, (2, 2, 2)))
    r = engine.run(export(mesh, tmp_path), settings=ON, work_dir=tmp_path/'job')
    assert r['cavities']['found'] == 0
    assert r['after']['signed_volume_mm3'] == pytest.approx(1000.)


def test_crossing_bodies_union_while_void_stays_untouched(tmp_path):
    mesh = hollow()
    mesh.addMesh(box(4, (9, 3, 3)))
    out = tmp_path/'res.stl'
    r = engine.run(export(mesh, tmp_path), out, settings=ON, work_dir=tmp_path/'job')
    assert engine.valid(r['after']) and r['cavities']['preserved'] == 1
    assert volumes(mm.loadMesh(out)) == [-216., 1048.]


def test_bounding_box_and_touch_are_not_proof_of_a_void():
    torus = mm.makeTorus(3, 1, 40, 20)
    torus.addMesh(box(.4, (-.2, -.2, -.2), True))
    touch = box(10)
    touch.addMesh(box(3, (0, 3, 3), True))
    crossed = hollow()
    crossed.addMesh(box(2, (7, 5, 5)))
    opened = hollow()
    opened.topology.deleteFace(mm.FaceId(0))
    for mesh in (torus, touch, crossed, opened):
        mesh.pack()
        r = {}
        assert cavities.identify(mesh, mm, r)[1] is None and r['cavities']['found'] == 0


def test_unsafe_reduction_rolls_back_before_reattaching_cavity():
    report = {'before': {}, 'steps': [], 'simplification': {'accepted': True}}
    original, protected = cavities.identify(hollow(), mm, report)
    unsafe = box(5)
    with pytest.raises(ValueError, match='полости'):
        cavities.restore(protected, unsafe, None, mm, report)
    result = cavities.restore(protected, unsafe, original, mm, report)
    assert volumes(result) == [-216., 1000.]
    assert not report['simplification']['accepted'] and report['cavities']['reduction_reverted']


def test_disjoint_voids_and_strict_mode(tmp_path):
    body = box(10)
    for i in (1., 4., 7.):
        body.addMesh(box(1., (i, 3, 3), True))
    result = engine.run(export(body, tmp_path), settings=replace(ON, strict_tolerance=True),
                        work_dir=tmp_path/'job')
    assert result['after']['components'] == 4
    assert result['cavities']['preserved'] == 3 and result['after']['signed_volume_mm3'] == pytest.approx(997.)


def test_independent_bodies_can_have_different_orientation(tmp_path):
    body = hollow()
    body.addMesh(box(10, (20, 0, 0), True))
    body.addMesh(box(4, (22, 2, 2)))
    out = tmp_path/'res.stl'
    result = engine.run(export(body, tmp_path), out, settings=ON, work_dir=tmp_path/'job')
    assert result['cavities']['preserved'] == 2 and result['cavities']['material_components'] == 2
    assert volumes(mm.loadMesh(out)) == [-216., -64., 1000., 1000.]


def test_projected_through_holes_are_not_enclosed_cavities():
    # A single open back without an inner ring should have genus zero.
    shell = box(1)
    shell.topology.deleteFace(mm.FaceId(0))
    shell.pack()
    report = {'acceleration': {'cuda_disabled': True}}
    tracker = SimpleNamespace(update=lambda *args: None, callback=lambda *args: lambda p: True)
    profile = dict(normal=[0., 0., 1.])
    plane_repair.reconstruct(shell, mm, replace(ON, quality_mm=.04), profile, tracker, report)
    assert report['plane_repair']['through_holes'] == 0
