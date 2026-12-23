"""Open backs, creased boundaries and non-manifold tabs, generated in memory."""
import numpy as np
import pytest
from meshlib import mrmeshpy as mm, mrmeshnumpy as mn

from mesh_repair_blender.core import engine, orientation, relief
from mesh_repair_blender.core.relief_envelope import recover_envelope
from rim_fixture import uneven_annulus_arrays


def folded_corner(d=.00012):
    # One folded triangle at the bottom of a wall. The corner of the next
    # wall penetrates the first wall by d, right by the open boundary.
    base = np.array([[0,0,0], [2,0,0], [2,2,0], [0,2,0]], float)
    points = np.vstack((base, base + [0,0,1], [.001,-d,0]))
    faces = [(4,5,6), (4,6,7), (3,8,7), (8,0,7), (0,4,7), (1,0,8)]
    for i in range(3):
        faces.extend([(i,i+1,i+5), (i,i+5,i+4)])
    return mn.meshFromFacesVerts(np.array(faces, np.int32), points)


def close(body, tmp_path, enable=True):
    audit = {'acceleration': {'cuda_disabled': True}}
    settings = engine.Settings(.002, disable_cuda=True, extend_relief_base=enable)
    result = relief.try_relief_backing(body, engine.diagnostics(body, mm), mm, settings,
                                       engine.Progress(lambda _: None), audit, tmp_path)
    return result, audit.get('relief_backing', {})


@pytest.mark.parametrize('angle, reverse', [(0., False), (.63, True), (1.97, False)])
def test_uneven_wall_follows_extrusion_axis_and_preserves_hole(tmp_path, angle, reverse):
    vertices, faces = uneven_annulus_arrays()
    body = mn.meshFromFacesVerts(faces, vertices)
    xf = mm.AffineXf3f.linear(mm.Matrix3f.rotation(mm.Vector3f(1, 2, 1).normalized(), angle))
    body.transform(xf)
    if reverse:
        body.topology.flipOrientation()
    assert close(body, tmp_path, False)[0] is None
    source = mn.getNumpyVerts(body).copy()
    result, audit = close(body, tmp_path)
    assert result is not None, audit
    _, solid, info, _ = result
    detail, = audit['details']
    assert detail['direction'] == 'walls' and detail['contours'] == 2
    assert engine.valid(info) and info['triangles'] == 2*info['vertices']
    assert np.array_equal(source, mn.getNumpyVerts(body))
    normal = np.array(detail['normal'])
    heights = mn.getNumpyVerts(solid) @ normal
    assert np.min(source @ normal)-min(heights) == pytest.approx(detail['clearance_mm'], abs=2e-6)
    opts = mm.SignedDistanceToMeshOptions()
    opts.signMode = mm.SignDetectionMode.WindingRule
    for x, sign in [(0., 1), (2., -1)]:
        assert sign*mm.signedDistanceToMesh(mm.MeshPart(solid), xf(mm.Vector3f(x, 0, .1)), opts) > 0


@pytest.mark.parametrize('angle', [0., .73])
def test_rim_fold_is_corrected_before_the_shared_lid(tmp_path, angle):
    body = folded_corner()
    body.transform(mm.AffineXf3f.linear(mm.Matrix3f.rotation(mm.Vector3f(1, 2, 1).normalized(), angle)))
    assert mm.findSelfCollidingTrianglesBS(mm.MeshPart(body)).any()
    source = mn.getNumpyVerts(body).copy()
    result, audit = close(body, tmp_path)
    assert result is not None, audit
    assert engine.valid(result[2]) and not mm.hasMultipleEdges(result[1].topology)
    repair = audit['details'][0]['rim_repair']
    assert repair['moved_vertices'] == 1 and 0 < repair['max_movement_mm'] <= repair['limit_mm']
    assert np.array_equal(source, mn.getNumpyVerts(body))


def test_oversize_fold_does_not_authorize_moving_the_wall():
    body = folded_corner(.003)
    before = mn.getNumpyVerts(body).copy()
    rings = relief._rims(body, mm, 65536)
    trial, _, _ = recover_envelope(body, rings, mm, .002, independent=True)
    assert trial is body and np.array_equal(before, mn.getNumpyVerts(trial))


def test_duplicate_tab_lost_on_import_is_not_a_bore():
    vertices = np.array([[0.,0.,0.], [2.,0.,0.], [0.,1.,0.], [0.,-1.,0.], [1.,0.,.0001]])
    faces = np.array([[0,1,2], [1,0,3], [0,1,4]], dtype=np.int32)
    for source in (faces, np.vstack((faces, [1,0,4]))):
        v, f, _, _ = orientation.clean_triangles(vertices, source)
        assert len(orientation._prune_fins(v, f, .00005)[0]) == 3
        result, bound = orientation._prune_fins(v, f, .0005)
        assert len(result) == 2 and bound == pytest.approx(.0001)
    # A legitimate tab on a free edge must not be removed.
    assert len(orientation._prune_fins(vertices, faces[[0, 2]], .0005)[0]) == 2


def test_decimation_keeps_the_extension_and_the_first_original_wall_faces(tmp_path):
    from mesh_repair_blender.core.reduction import prepare_reduction, propose_reduction
    vertices, faces = uneven_annulus_arrays()
    source = mn.meshFromFacesVerts(faces, vertices)
    result, audit = close(source, tmp_path)
    solid = result[1]
    detail, = audit['details']
    prepared = prepare_reduction(solid, mm)
    prepared['back_planes'] = [detail]
    output, _ = propose_reduction(solid, mm, engine.Settings(.2, simplify_curved=True),
                                  engine.Progress(lambda _: None), prepared=prepared)
    assert set(map(tuple, vertices)) <= set(map(tuple, mn.getNumpyVerts(output)))
    assert engine.valid(engine.diagnostics(output, mm))


def test_intersection_vertices_are_tracked_by_position_not_old_face_ids(tmp_path):
    body = folded_corner()
    result, audit = close(body, tmp_path)
    detail, = audit['details']
    points = detail['rim_repair']['protected_points_mm']
    assert len(points) >= 4
    assert set(map(tuple, points)) <= set(map(tuple, mn.getNumpyVerts(result[1])))
