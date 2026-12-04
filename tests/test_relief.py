import time

import numpy as np
import pytest
from meshlib import mrmeshpy as mm, mrmeshnumpy as mn

from mesh_repair_blender.core import engine, relief, surface_union


def open_prism(xy, base, top, *, bottom_heights=None, draft=1., rotation=None):
    """Closed top, triangulated side walls, no bottom faces."""
    xy = np.asarray(xy)
    count = len(xy)
    lower = np.column_stack((xy, np.full(count, base) if bottom_heights is None else bottom_heights))
    upper_xy = xy.mean(axis=0) + draft*(xy-xy.mean(axis=0))
    upper = np.column_stack((upper_xy, np.full(count, top)))
    points = np.vstack((lower, upper, upper.mean(axis=0)))
    if rotation is not None:
        points = points @ rotation.T + [4, -8, 12]
    faces = []
    for a in range(count):
        b = (a+1) % count
        faces.extend([(a, b, b+count), (a, b+count, a+count), (a+count, b+count, 2*count)])
    return mn.meshFromFacesVerts(np.asarray(faces, dtype=np.int32), points.astype(np.float32))


def rectangle(x, y, w=1., h=1.):
    return [(x, y), (x+w, y), (x+w, y+h), (x, y+h)]


def repair(tmp_path, mesh):
    source = tmp_path/'open.stl'
    target = tmp_path/'solid.stl'
    mm.saveMesh(mesh, source)
    settings = engine.Settings(.001, disable_cuda=True, restore_sharp_edges=False)
    report = engine.run(source, target, settings=settings, work_dir=tmp_path/'job')
    assert report['relief_backing']['accepted'] and not report.get('voxel_passes')
    check = engine.diagnostics(mm.loadMesh(target), mm)
    assert engine.valid(check) and check['triangles'] == report['after']['triangles']
    return report, check


def test_rotated_draft_wall_keeps_large_rim_and_volume(tmp_path):
    angles = 2*np.pi*np.arange(64)/64
    polygon = 9*np.stack((np.cos(angles), np.sin(angles)), axis=1)
    c, s = np.cos(.63), np.sin(.63)
    rotation = np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    part = open_prism(polygon, 0., 2., draft=.97, rotation=rotation)
    report, check = repair(tmp_path, part)
    detail, = report['relief_backing']['details']
    assert detail['boundary_edges'] == 64 and detail['patch_triangles'] == 62
    assert not detail['interior_only'] and abs(np.dot(detail['normal'], rotation[:, 2])) > .999999
    area = 64/2 * 9**2 * np.sin(2*np.pi/64)
    volume = area * 2/3 * (1.+.97+.97**2)
    assert check['signed_volume_mm3'] == pytest.approx(volume, rel=1e-6)
    assert report['source_deviation']['max_deviation_all_mm'] <= 3e-6


def radial_profile(profile, count=72):
    angles = np.arange(count)*(2*np.pi/count)
    xy = np.stack((np.cos(angles), np.sin(angles)), axis=1)
    points = np.vstack([np.column_stack((radius*xy, np.full(count, height))) for radius, height in profile])
    faces = []
    for row in range(len(profile)-1):
        for col in range(count):
            nxt = (col+1) % count
            a, b = row*count+col, (row+1)*count+col
            c, d = (row+1)*count+nxt, row*count+nxt
            faces.extend([(a,b,c), (a,c,d)])
    return mn.meshFromFacesVerts(np.asarray(faces, np.int32), points.astype(np.float32))


@pytest.mark.parametrize('reversed_winding', [False, True])
def test_sloping_annular_relief_closes_the_back_and_keeps_the_bore(tmp_path, reversed_winding):
    part = radial_profile([(2,0), (4,1.4), (7,1), (9,0)])
    src = mn.getNumpyVerts(part)[mn.getNumpyFaces(part.topology)].astype(float)
    projected_area = np.cross(src[:,1]-src[:,0], src[:,2]-src[:,0])[:,2]*.5
    expected_volume = np.sum(projected_area*src[:,:,2].mean(axis=1))
    part.transform(mm.AffineXf3f.linear(mm.Matrix3f.rotation(mm.Vector3f(1,0,0), .49)))
    if reversed_winding:
        part.topology.flipOrientation()
    report, after = repair(tmp_path, part)
    detail, = report['relief_backing']['details']
    assert detail['recognition'] == 'height_field' and detail['method'] == 'joint_planar_contours'
    assert detail['back_offset_mm'] == 0 and detail['contours'] == 2
    assert after['components'] == 1 and after['triangles'] == 2*after['vertices']
    assert after['signed_volume_mm3'] == pytest.approx(expected_volume, rel=1e-5)
    assert report['source_deviation']['max_deviation_all_mm'] <= 3e-6


def test_existing_flat_back_can_have_a_large_open_contour(tmp_path):
    # Radial cross-section of a disk including part of its underside.
    part = radial_profile([(6,0), (10,0), (10,1), (6,1)])
    edge = max(part.topology.findHoleRepresentiveEdges(), key=lambda e: part.orgPnt(e).z)
    mm.fillContours2D(part, mm.std_vector_Id_EdgeTag([edge]))
    report, after = repair(tmp_path, part)
    detail, = report['relief_backing']['details']
    assert detail['recognition'] == 'existing_planar_back' and detail['boundary_edges'] == 72
    assert detail['back_offset_mm'] == 0 and after['triangles'] == 2*after['vertices']-4
    assert after['signed_volume_mm3'] == pytest.approx(36*100*np.sin(2*np.pi/72), rel=1e-6)


def test_contact_with_flat_corner_adds_only_numerical_clearance(tmp_path):
    xy = np.array([(x,y) for y in (-6.,0.,6.) for x in (-8.,0.,8.)])
    points = np.column_stack((xy, [0,0,0,0,1,0,0,0,0]))
    faces = [(0,1,4),(0,4,3),(1,2,5),(1,5,4),(3,4,7),(3,7,6),(4,5,8),(4,8,7)]
    part = mn.meshFromFacesVerts(np.asarray(faces,np.int32),points.astype(np.float32))
    report, after = repair(tmp_path, part)
    detail, = report['relief_backing']['details']
    gap = detail['back_offset_mm']
    assert detail['recognition'] == 'height_field' and 0 < gap < .1*report['settings']['quality_mm']
    assert detail['side_triangles_added'] == 16 and after['signed_volume_mm3'] == pytest.approx(48+192*gap)
    result = mm.loadMesh(tmp_path/'solid.stl')
    verts = mn.getNumpyVerts(result)
    indices = mn.getNumpyFaces(result.topology)
    assert np.unique(np.sort(indices, axis=1), axis=0).shape == indices.shape
    assert verts[:,2].min() == pytest.approx(-gap)
    assert set(map(tuple,points)) <= set(map(tuple,verts))
    assert report['source_deviation']['max_deviation_all_mm'] < 1e-6


def test_overhang_around_small_hole_is_not_an_open_back():
    # Two rings in the same supporting plane, but an outward fold projects
    # beyond the outer rim. The area or winding of the projection must reject it.
    part = radial_profile([(2,0),(4,2),(11,1),(8,0)])
    rings = relief._rims(part, mm, 65536)
    assert relief._supporting_plane(part, rings, .002) is None


@pytest.mark.parametrize('tilted', [False, True])
def test_two_sloping_reliefs_share_only_their_overlapping_footprint(tmp_path, tilted):
    side, height, shift = 12., 2., 3.
    points = [(x, y, 0.) for x, y in rectangle(0, 0, side, side)]
    points = np.array(points + [(side/2, side/2, height)], np.float32)
    faces = np.array([(i, (i+1)%4, 4) for i in range(4)], np.int32)
    assembly = mn.meshFromFacesVerts(faces, points)
    assembly.addMesh(mn.meshFromFacesVerts(faces, points+[shift, 0, 0]))
    if tilted:
        axis = mm.Vector3f(1, 2, 3).normalized()
        assembly.transform(mm.AffineXf3f.linear(mm.Matrix3f.rotation(axis, .31)))
    report, after = repair(tmp_path, assembly)
    backing = report['relief_backing']
    assert backing['group_sizes'] == [2] and [d['recognition'] for d in backing['details']] == ['height_field']*2
    assert report['algorithm'] == 'surface_solid_union' and after['components'] == 1
    # At height z the square footprints narrow to side*(1-z/height).
    overlap = height/side*((side**3-shift**3)/3-shift*(side**2-shift**2)/2)
    assert after['signed_volume_mm3'] == pytest.approx(2*side**2*height/3-overlap, rel=1e-5)
    assert backing['fidelity']['exterior_to_result_mm'] <= .01*report['settings']['quality_mm']
    assert report['source_deviation']['vertices_over_quality'] == 0


def test_joint_union_keeps_steps_gap_and_buried_curved_rim(tmp_path):
    mesh = open_prism(rectangle(0, 0, 4, 3), 0, 1)
    mesh.addMesh(open_prism(rectangle(.5, .5), .4, 1.5, bottom_heights=[.4, .4, .5, .4]))
    mesh.addMesh(open_prism(rectangle(5, .25), .25, .75))
    report, check = repair(tmp_path, mesh)
    assert report['algorithm'] == 'surface_solid_union' and check['components'] == 2
    assert report['after_hole_filling']['components'] == 3 and report['after_hole_filling']['boundary_loops'] == 0
    assert check['signed_volume_mm3'] == pytest.approx(12+1*.5+1*.5, rel=1e-6)
    backing = report['relief_backing']
    assert sorted(backing['group_sizes']) == [1, 2]
    assert backing['interior_only_triangles'] == 2 and backing['interior_cap_faces_on_result'] == 0
    assert sum(d['interior_only'] for d in backing['details']) == 1


def test_partly_exposed_curved_cap_rejects_without_changing_source(tmp_path):
    # The entire rim is inside the triangular base's box, but a corner crosses
    # its diagonal wall. Only the exact Boolean provenance check detects it.
    mesh = open_prism([(0, 0), (3, 0), (0, 3)], 0, 1)
    mesh.addMesh(open_prism(rectangle(.9, .9), .4, 1.5, bottom_heights=[.4, .4, .5, .4]))
    before = engine.diagnostics(mesh, mm)
    points = mn.getNumpyVerts(mesh).copy()
    report = {'acceleration': {'cuda_disabled': True}}
    attempt = relief.try_relief_backing(mesh, before, mm, engine.Settings(.001),
                                        engine.Progress(lambda _: None), report, tmp_path)
    assert attempt is None and not report['relief_backing']['accepted']
    assert report['relief_backing']['reason_code'] == 'interior_cap_on_boundary'
    assert np.array_equal(mn.getNumpyVerts(mesh), points) and engine.diagnostics(mesh, mm) == before


def test_closed_solid_can_cover_the_only_bent_opening(tmp_path):
    mesh = mm.makeCube(mm.Vector3f(3, 3, 1), mm.Vector3f(0, 0, 0))
    mesh.addMesh(open_prism(rectangle(.5, .5), .4, 1.5, bottom_heights=[.4, .4, .5, .4]))
    report, check = repair(tmp_path, mesh)
    assert check['components'] == 1 and check['signed_volume_mm3'] == pytest.approx(9.5)
    assert report['relief_backing']['interior_cap_faces_on_result'] == 0


def test_packed_face_provenance_survives_unused_face_slots(tmp_path):
    scene = mm.makeCube(mm.Vector3f.diagonal(1))
    # Delete the first component before adding two solids. Face IDs are sparse.
    scene.addMesh(mm.makeCube(mm.Vector3f.diagonal(3)))
    scene.addMesh(mm.makeCube(mm.Vector3f.diagonal(.5), mm.Vector3f(.75, .75, .75)))
    scene.topology.deleteFaces(mm.FaceBitSet(12, True))
    regions = sorted(mm.MeshComponents.getAllComponents(mm.MeshPart(scene)), key=lambda r: int(r.find_first()))
    remaining = surface_union._exact(scene, 'union', mm, tmp_path, time.monotonic()+30, interior_only_faces=regions[1])
    assert engine.valid(engine.diagnostics(remaining, mm))
    assert remaining.volume() == pytest.approx(27)
    with pytest.raises(RuntimeError, match='interior_cap_on_boundary'):
        surface_union._exact(scene, 'union', mm, tmp_path, time.monotonic()+30, interior_only_faces=regions[0])


def test_seam_conditioning_leaves_distant_faces_intact():
    patch = mm.makeUVSphere(1, 32, 32)
    other = mm.Mesh(patch)
    other.transform(mm.AffineXf3f.translation(mm.Vector3f(4, 0, 0)))
    patch_faces = mm.FaceBitSet(patch.topology.getValidFaces())
    patch.addMesh(other)
    candidate, measured = surface_union._condition_operand(patch, mm, .1, region=patch_faces)
    assert measured is not None and measured <= .05 and candidate.topology.numValidFaces() < patch.topology.numValidFaces()
    regions = mm.MeshComponents.getAllComponents(mm.MeshPart(candidate))
    assert len(regions) == 2
    untouched, = [candidate.cloneRegion(r) for r in regions if candidate.computeBoundingBox(r).min.x > 2.]
    def triangle_coordinates(mesh):
        points = mn.getNumpyVerts(mesh)
        return sorted(tuple(sorted(map(tuple, tri))) for tri in points[mn.getNumpyFaces(mesh.topology)])
    assert triangle_coordinates(untouched) == triangle_coordinates(other)


@pytest.mark.parametrize('size', [1., 5.])
def test_extreme_open_grid_stops_before_any_winding_probe(size):
    mesh = open_prism(rectangle(0, 0, size, size), 0, size, bottom_heights=[0, 0, .5, 0])
    assert not mesh.topology.isClosed()
    settings = engine.Settings(.001, disable_cuda=True)
    report = {'warnings': [], 'hole_filling': {'holes_after': 1}}
    with pytest.raises(engine.VoxelFallbackRequired):
        engine.sparse_repair(mesh, mm, settings, engine.Progress(lambda _: None), report, lambda _: None)
    assert report['status'] == 'voxel_fallback_available'
    budget = report['voxel_preflight']
    assert not report['voxel_passes'] and not budget['explicit_fallback'] and '1' in budget['surface_reason']
    if size == 1:
        assert budget['grid_cells'] < settings.voxel_max_cells and budget['estimated_surface_faces'] < 100_000_000
        assert budget['estimated_surface_faces'] > max(engine.OUTPUT_FACE_BUDGET, 256*budget['input_triangles'])
    else:
        assert budget['grid_cells'] > 60_000_000_000


def test_warped_extrusion_inside_plane_tolerance_keeps_its_3d_rim(tmp_path):
    angles = np.arange(48)*(2*np.pi/48)
    xy = 6*np.column_stack((np.cos(angles), np.sin(angles)))
    body = open_prism(xy, 0, 2, bottom_heights=.00015*np.sin(3*angles))
    body.transform(mm.AffineXf3f.linear(mm.Matrix3f.rotation(mm.Vector3f(1, 2, 0).normalized(), .6)))
    report, check = repair(tmp_path, body)
    detail, = report['relief_backing']['details']
    assert detail['recognition'] == 'near_planar_walls' and detail['method'] == 'fixed_3d_rim'
    assert set(map(tuple, mn.getNumpyVerts(body))) <= set(map(tuple, mn.getNumpyVerts(mm.loadMesh(tmp_path/'solid.stl'))))
    assert check['components'] == 1 and check['boundary_loops'] == 0


def relief_layers(overhang=False):
    first = open_prism(rectangle(0, 0, 4, 3), 0, 1)
    second = open_prism(rectangle(3, 0, 2, 3), 0, 1)
    outside = open_prism(rectangle(4.5, .25, 1.5, 1), .4, 1.6, bottom_heights=[.4, .5, .55, .4])
    x = 4.5 if overhang else 1.
    tapered = open_prism(rectangle(x, 1, 1.5, 1.5), .3, 1.6, bottom_heights=[.3, .6, .7, .35], draft=.12)
    return [first, second, outside, tapered]


@pytest.mark.parametrize('tilted', [False, True])
def test_supported_layers_keep_the_original_rims_and_buried_join(tmp_path, tilted):
    parts = relief_layers()
    if tilted:
        parts.reverse()
    assembly = mm.Mesh()
    for part in parts:
        assembly.addMesh(part)
    if tilted:
        axis = mm.Vector3f(1, 2, 3).normalized()
        assembly.transform(mm.AffineXf3f.linear(mm.Matrix3f.rotation(axis, .57)))
    report, check = repair(tmp_path, assembly)
    backing = report['relief_backing']
    assert backing['layered_groups'] == 1 and backing['group_sizes'] == [4]
    assert any(d['method'] == 'fixed_3d_rim' for d in backing['details'])
    assert any(d['method'] == 'join_to_supported_back' for d in backing['details'])
    assert all(g['verified'] and g['exposed_triangles'] == 0 for g in backing['exposed_joins'])
    assert check['components'] == 1 and 15 < check['signed_volume_mm3'] < 19
    assert report['source_deviation']['vertices_over_quality'] == 0


def test_join_exposed_across_empty_space_is_rejected_and_source_is_preserved(tmp_path):
    assembly = mm.Mesh()
    for part in relief_layers(overhang=True):
        assembly.addMesh(part)
    before = engine.diagnostics(assembly, mm)
    points = mn.getNumpyVerts(assembly).copy()
    report = {'acceleration': {'cuda_disabled': True}}
    result = relief.try_relief_backing(assembly, before, mm, engine.Settings(.002),
                                       engine.Progress(lambda _: None), report, tmp_path)
    assert result is None
    backing = report['relief_backing']
    assert not backing['accepted'] and not backing['exposed_joins'][0]['verified']
    assert backing['exposed_joins'][0]['exposed_triangles'] > 0
    assert np.array_equal(points, mn.getNumpyVerts(assembly)) and engine.diagnostics(assembly, mm) == before


@pytest.mark.parametrize('tilted', [False, True])
def test_coplanar_seam_retry_changes_only_a_new_overlapping_lid(tmp_path, monkeypatch, tilted):
    parts = [open_prism(rectangle(0, 0, 3, 2), 0, 1), open_prism(rectangle(2, .2, 2, 1), 0, 1.5),
             open_prism(rectangle(5, .2), 0, 1)]
    contact = mm.Vector3f(2.5, .7, 0)
    transform = mm.AffineXf3f.linear(mm.Matrix3f.rotation(mm.Vector3f(1, 2, 3).normalized(), .43))
    mesh = mm.Mesh()
    for part in parts:
        mesh.addMesh(part)
    if tilted:
        mesh.transform(transform)
        contact = transform(contact)
    close = relief._close_backs
    attempts = []

    def first_rounding_contact(*args, **kwargs):
        attempts.append(True)
        if len(attempts) == 1:
            raise relief._UnresolvedSeam(np.array([list(contact)]))
        return close(*args, **kwargs)

    monkeypatch.setattr(relief, '_close_backs', first_rounding_contact)
    report, after = repair(tmp_path, mesh)
    audit = report['relief_backing']
    assert audit['coincident_back_retry'] and len(attempts) == 2
    shifted, = [d for d in audit['details'] if 'contact_lid_displacement_mm' in d]
    assert shifted['projected_area_mm2'] == pytest.approx(2.)
    assert 0 < shifted['contact_lid_displacement_mm'] <= .1*report['settings']['quality_mm']
    assert after['components'] == 2 and after['signed_volume_mm3'] == pytest.approx(9., abs=.0003)
    assert report['source_deviation']['vertices_over_quality'] == 0


def test_touching_edges_and_parallel_steps_do_not_trigger_lid_shift():
    parts = [open_prism(rectangle(0, 0), 0, 1), open_prism(rectangle(1, 0), 0, 1),
             open_prism(rectangle(0, 0), .1, 1)]
    bodies = []
    for part in parts:
        rims = relief._rims(part, mm, 16)
        bodies.append((part, rims, relief._supporting_plane(part, rims, .01)))
    sites = np.array([[1, .5, 0], [.5, .5, 0], [.5, .5, .1]])
    assert relief.separate_contact_backs(bodies, [0]*3, sites, .01, mm) is None


def test_exact_zero_edge_contraction_preserves_shell_and_positive_area_faces():
    mesh = mm.makeCube(mm.Vector3f.diagonal(2))
    edge = mesh.topology.edgeWithLeft(mm.FaceId(0))
    endpoint = mesh.orgPnt(edge)
    new_edge = mesh.splitEdge(edge)
    mesh.points[mesh.topology.dest(new_edge)] = endpoint
    mesh.invalidateCaches()
    original = engine.diagnostics(mesh, mm)
    audit = {}
    candidate, after = surface_union.contract_zero_edges(mesh, original, mm, audit)
    assert audit['collapsed_zero_area_faces'] == 2 and after['triangles'] == 12
    assert after['signed_volume_mm3'] == original['signed_volume_mm3']
    assert engine.valid(after) and engine.same_closed_surface_topology(original, after)
    assert not mm.findCloseVertices(candidate, 0.).any()


def test_collinear_seam_is_retriangulated_without_moving_any_vertex():
    points = np.array([[0, 0, 0], [2, 0, 0], [1, 0, 0], [0, 2, 0], [0, 0, 2]], np.float32)
    faces = np.array([[0, 3, 1], [0, 1, 2], [2, 1, 4], [0, 2, 4], [0, 4, 3], [1, 3, 4]], np.int32)
    mesh = mn.meshFromFacesVerts(faces, points)
    original = engine.diagnostics(mesh, mm)
    audit = {}
    result, after = surface_union.retriangulate_collinear_seams(mesh, original, mm, audit)
    assert audit['retriangulated_collinear_faces'] == 1 and engine.valid(after)
    assert np.array_equal(mn.getNumpyVerts(result), mn.getNumpyVerts(mesh))
    assert after['signed_volume_mm3'] == original['signed_volume_mm3'] and after['triangles'] == len(faces)
    assert not mm.findDegenerateFaces(mm.MeshPart(result)).any()


def test_closed_surface_sign_rechecks_an_interior_point_and_retains_a_gap(monkeypatch):
    from types import SimpleNamespace
    from mesh_repair_blender.core.deviation import inside_flags
    mesh = mm.makeCube(mm.Vector3f.diagonal(1), mm.Vector3f(0, 0, 0))
    mesh.addMesh(mm.makeCube(mm.Vector3f.diagonal(1), mm.Vector3f(2, 0, 0)))
    xyz = np.array([[.5, .5, .5], [1.5, .5, .5], [-.5, .5, .5]])
    monkeypatch.setattr(mm, 'findSignedDistances', lambda *args: SimpleNamespace(vec_=[.5]*3))
    assert inside_flags(xyz, np.full(3, .5), mesh, mm, .01).tolist() == [True, False, False]
