import numpy as np
import pytest
from meshlib import mrmeshpy as mm, mrmeshnumpy as mn

from mesh_repair_blender.core import engine, holes, orientation, sheets, surface_union


def pyramids(duplicate=False, *, rotated=False):
    # Two tetrahedra with distinct apexes on the same side of a common base.
    # A deduplicating STL importer keeps one of the two identical bottom faces.
    v = np.array([[0., 0., 0.], [3., 0., 0.], [0., 3., 0.], [.3, .8, 1.8], [1.6, .3, 1.6]])
    f = [[0, 2, 1]] * (1 + duplicate) + [[a, b, c] for c in (3, 4) for a, b in ((0, 1), (1, 2), (2, 0))]
    if rotated:
        rotation, _ = np.linalg.qr(np.random.default_rng(42).normal(size=(3, 3)))
        v = v @ rotation + [10, 1, -5]
        f = f[::-1]
    return mn.meshFromFacesVerts(np.int32(f), v)


@pytest.mark.parametrize('duplicate', [True, False])
@pytest.mark.parametrize('rotated', [True, False])
def test_shared_base_restores_both_bodies_and_unites_once(tmp_path, monkeypatch, duplicate, rotated):
    model = pyramids(duplicate, rotated=rotated)
    source = tmp_path/'input.stl'
    mm.saveMesh(model, source)
    def unexpected(*args, **kwargs):
        pytest.fail('unexpected global fallback')
    monkeypatch.setattr(engine, 'sparse_repair', unexpected)
    monkeypatch.setattr(surface_union, '_exact', unexpected)
    settings = engine.Settings(.002, simplify_curved=True, disable_cuda=True)
    result = engine.run(source, settings=settings, work_dir=tmp_path/'job',
                        array_output=(tmp_path/'v.npy', tmp_path/'f.npy'))
    assert result['orientation']['method'] == 'shared_sheets'
    assert result['orientation']['shared_sheets']['shared_faces'] == 1
    assert result['prepared']['components'] == 2 and result['prepared']['closed']
    assert result['hole_filling']['filled'] == 0
    assert result['surface_union']['method'] == 'shared_sheets'
    assert result['source_deviation']['max_deviation_mm'] <= settings.quality_mm
    assert engine.valid(result['after']) and result['after']['components'] == 1
    assert 3.29 < result['after']['signed_volume_mm3'] < 3.31


def test_multiple_shared_interfaces_and_disjoint_solid():
    mesh = pyramids()
    mesh.addMesh(pyramids(rotated=True))
    mesh.addMesh(mm.makeCube(mm.Vector3f.diagonal(1), mm.Vector3f.diagonal(20)))
    audit = {}
    rebuilt = sheets.separate(mesh, mm, .01, True, audit)
    assert rebuilt.topology.isClosed()
    assert audit['bodies'] == 5 and audit['layer_bodies'] == 4
    assert audit['shared_faces'] == 2
    assert rebuilt.volume() == pytest.approx(11.2, abs=.0001)


def test_common_base_must_pass_the_source_check_even_if_closed(tmp_path, monkeypatch):
    source = tmp_path/'source.stl'
    mm.saveMesh(pyramids(), source)
    calls = []
    def reject(original, candidate, mm, quality, acceleration):
        calls.append(original.topology.numValidFaces())
        return {'accepted': False}
    monkeypatch.setattr(surface_union, 'surface_fidelity', reject)
    with pytest.raises(engine.SurfaceUnavailable):
        engine.run(source, settings=engine.Settings(.002, disable_cuda=True),
                   work_dir=tmp_path/'job', surface_only=True,
                   array_output=(tmp_path/'v.npy', tmp_path/'f.npy'))
    assert calls and set(calls) == {7}
    assert not (tmp_path/'v.npy').exists()


def test_oppositely_wound_base_uses_ordinary_solid_path():
    mesh = pyramids(duplicate=True)
    v = mn.getNumpyVerts(mesh)
    v[np.argmax(v[:, 2]), 2] *= -1
    adjacent = mn.meshFromFacesVerts(mn.getNumpyFaces(mesh.topology), v)
    orientation.orient_closed_components(adjacent, mm)
    assert sheets.separate(adjacent, mm, .01, True, {}) is None


def test_open_sheet_is_not_lost_beside_shared_bodies():
    mesh = pyramids()
    mesh.addMesh(mn.meshFromFacesVerts(np.int32([[0, 1, 2]]), np.float32([[0, 0, 10], [1, 0, 10], [0, 1, 10]])))
    assert sheets.separate(mesh, mm, .01, True, {}) is None
    assert mesh.topology.numValidFaces() == 8


def test_reject_inconsistent_incidence_and_three_overlapping_layers():
    model = pyramids()
    v, f = mn.getNumpyVerts(model), mn.getNumpyFaces(model.topology)
    v, inv = np.unique(v, axis=0, return_inverse=True)
    f = inv.ravel()[f]
    f[-1] = f[-1, ::-1]
    assert sheets._layers(f, v, {}) is None
    f[-1] = f[-1, ::-1]
    apex = np.argmax(v[:, 2])
    other = f[np.any(f == apex, axis=1)].copy()
    other[other == apex] = len(v)
    assert sheets._layers(np.vstack([f, other]), np.vstack([v, [1., 1., 5.]]), {}) is None


def test_collinear_connector_not_removed_if_it_opens_closed_shell():
    cube = mm.makeCube()
    v, f = mn.getNumpyVerts(cube), mn.getNumpyFaces(cube.topology)
    a, b, c = f[0]
    m = len(v)
    v = np.vstack([v, (v[a]+v[b])*.5])
    f = np.vstack([f[1:], [a, m, c], [m, b, c], [a, b, m]])
    mesh = mn.meshFromFacesVerts(f, v)
    assert mesh.topology.isClosed()
    result, report = orientation.prepare_orientation(mesh, mm, weld_tolerance=.001)
    assert result.topology.isClosed() and result.topology.numValidFaces() == len(f)
    assert report['rejected_edits'][0]['reason'] == 'increased_boundary'
    assert report['removed_degenerate_faces'] == 0


@pytest.mark.parametrize('collision', [False, True])
def test_batch_of_small_rims_checks_each_patch_against_the_whole_scene(collision):
    mesh = mm.Mesh()
    for i in range(12):
        tetra = np.float32([[0., 0., 0.], [.02, 0., 0.], [0., .02, 0.], [.005, .005, .02]]) + [i, 0, 0]
        mesh.addMesh(mn.meshFromFacesVerts(np.int32([[0, 1, 3], [1, 2, 3], [2, 0, 3]]), tetra))
    if collision:
        mesh.addMesh(mm.makeCube(mm.Vector3f.diagonal(.002), mm.Vector3f(.004, .004, -.001)))
    before = mesh.topology.numValidFaces()
    result, report = holes.fill_simple_holes(mesh, mm, .002)
    assert report['batch_small_rims']['filled'] == 12-int(collision)
    assert mesh.topology.numValidFaces() == before and mesh.topology.findNumHoles() == 12
    assert result.topology.findNumHoles() == int(collision)
    assert not mm.findSelfCollidingTrianglesBS(mm.MeshPart(result)).any()
