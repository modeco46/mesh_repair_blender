"""Open extrusions with a redundant wall welded to both ends of a real wall."""
import numpy as np
import pytest
from meshlib import mrmeshpy as mm, mrmeshnumpy as mn

from mesh_repair_blender.core import engine
from mesh_repair_blender.core.wall_strips import recover_strips


def forked_frame(offset=.003, *, angle=0., flipped=False, islands=False, tabs_only=False):
    from rim_fixture import forked_frame_arrays
    coords, faces = forked_frame_arrays(offset, islands=islands, tabs_only=tabs_only)
    if flipped:
        faces = faces[::-1, ::-1].copy()
    body = mn.meshFromFacesVerts(faces, coords)
    body.transform(mm.AffineXf3f.linear(mm.Matrix3f.rotation(mm.Vector3f(1, 2, 1).normalized(), angle)))
    return body


@pytest.mark.parametrize("angle,flipped", [(0., False), (.42, True), (1.91, False)])
def test_forked_walls_retain_the_opening_and_all_front_faces(tmp_path, angle, flipped):
    source = tmp_path/'open.stl'
    mm.saveMesh(forked_frame(angle=angle, flipped=flipped), source)
    report = engine.run(source, tmp_path/'closed.stl',
                        settings=engine.Settings(.01, restore_sharp_edges=False, disable_cuda=True))
    assert engine.valid(report['after']) and not report.get('voxel_passes')
    assert report['after']['triangles'] == 32 and report['after']['vertices'] == 16
    assert report['after']['signed_volume_mm3'] == pytest.approx(12., abs=1e-5)
    detail, = report['relief_backing']['details']
    assert detail['contours'] == 2
    proof = detail['wall_recovery']
    assert proof['fork_edges'] == 2 and proof['redundant_faces'] == 5
    assert .0029 <= proof['upper_bound_mm'] <= .01
    assert report['source_deviation']['vertices_over_quality'] == 0


def test_over_budget_strips_and_ordinary_holes_are_untouched():
    body = forked_frame(.1)
    before = mn.getNumpyFaces(body.topology).copy()
    assert recover_strips(body, mm, .01, {'cuda_disabled': True}) is None
    assert np.array_equal(mn.getNumpyFaces(body.topology), before)
    assert recover_strips(mm.makeCube(), mm, .01, {'cuda_disabled': True}) is None


def test_collapsed_remote_island_reported_without_hiding_global_deviation(tmp_path):
    source = tmp_path/'loose.stl'
    mm.saveMesh(forked_frame(islands=True), source)
    settings = engine.Settings(.01, restore_sharp_edges=False, disable_cuda=True, weld_close_vertices=True)
    report = engine.run(source, tmp_path/'closed.stl', settings=settings)
    assert engine.valid(report['after']) and not report.get('voxel_passes')
    deviation = report['source_deviation']
    assert deviation['max_deviation_mm'] > .9 and deviation['vertices_over_quality'] == 4
    assert deviation['welded_fragments']['components'] == 1
    assert deviation['welded_fragments']['remaining_vertices_over_quality'] == 0


@pytest.mark.parametrize("angle", [0., .47])
def test_planar_tab_cannot_be_covered_by_a_duplicate_face(tmp_path, angle):
    source = tmp_path/'tab.stl'
    mm.saveMesh(forked_frame(tabs_only=True, angle=angle), source)
    outputs = tmp_path/'verts.npy', tmp_path/'faces.npy'
    report = engine.run(source, settings=engine.Settings(.01, disable_cuda=True), array_output=outputs)
    assert not report.get('voxel_passes')
    assert report['orientation']['nonmanifold_edges'] == 0
    assert report['serialization']['unique_edges_and_faces']
    faces = np.load(outputs[1])
    assert len(np.unique(np.sort(faces, axis=1), axis=0)) == len(faces)
    edges = np.sort(np.vstack([faces[:, [i, (i+1)%3]] for i in range(3)]), axis=1)
    assert np.all(np.unique(edges, axis=0, return_counts=True)[1] == 2)
    assert report['after']['signed_volume_mm3'] == pytest.approx(12., abs=1e-5)
