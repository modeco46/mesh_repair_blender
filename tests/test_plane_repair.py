"""Independent, generated inputs for directional closure of open reliefs."""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from meshlib import mrmeshpy as mm, mrmeshnumpy as mn

from mesh_repair_blender.core import engine, plane_repair, relief_grid
from mesh_repair_blender.core.inspection import inspect_mesh


def open_ring(inner, outer, base, height, count=80):
    # Three loops of vertices: warped bottom of the outer wall, the
    # outer top edge and the inner edge of an uncapped sloping relief.
    theta = np.arange(count)*(2*np.pi/count)
    xy = np.column_stack((np.cos(theta), np.sin(theta)))
    levels = [(outer, base+.05*np.cos(5*theta)), (outer, height+.03*np.sin(3*theta)),
              (inner, height+.07*np.sin(5*theta)), (inner, base+.07*np.sin(2*theta))]
    v = np.vstack([np.column_stack((radius*xy, z)) for radius, z in levels])
    f = []
    for row in range(len(levels)-1):
        for i in range(count):
            a, b = row*count+i, row*count+(i+1) % count
            f += [(a, b, a+count), (a+count, b, b+count)]
    return mn.meshFromFacesVerts(np.asarray(f, np.int32), v.astype(np.float32))


def layers():
    mesh = open_ring(.8, 3., .1, .64)
    mesh.addMesh(open_ring(1.2, 2.2, .25, .9))
    mesh.addMesh(open_ring(1.35, 2., .31, .48))  # completely buried
    return mesh


@pytest.mark.parametrize('tilt,reverse', [(0, False), (.67, False), (1.8, True)])
def test_solid_relief_ignores_internal_boundaries_and_preserves_the_bore(tmp_path, tilt, reverse):
    mesh = layers()
    xf = mm.AffineXf3f.linear(mm.Matrix3f.rotation(mm.Vector3f(1, 0, 0), tilt))
    mesh.transform(xf)
    if reverse:
        mesh.topology.flipOrientation()
    src = tmp_path/'input.stl'
    mm.saveMesh(mesh, src)
    original = src.read_bytes()
    q = .04
    settings = engine.Settings(q, voxel_policy='off', disable_cuda=True)
    profile = inspect_mesh(src, settings=settings, measure_tolerance=False)['plane_offer']
    assert profile['contours'] == 6 and profile['warped_contours'] >= 3
    assert np.dot(profile['normal'], [0., -np.sin(tilt), np.cos(tilt)]) > .999
    out = tmp_path/'repaired.stl'
    report = engine.run(src, out, settings=replace(settings, request_plane=True), work_dir=tmp_path/'job')
    assert src.read_bytes() == original and not report['voxel_passes']
    assert report['algorithm'] == 'projected_relief' and engine.valid(report['after'])
    assert report['plane_repair']['through_holes'] == 1
    assert report['after']['components'] == 1 and report['source_deviation']['vertices_over_quality'] == 0
    assert report['final_roundtrips'] == 1
    result = mm.loadMesh(out)
    options = mm.SignedDistanceToMeshOptions()
    options.signMode = mm.SignDetectionMode.WindingRule
    for point, inside in [((0, 0, .4), False), ((1.6, 0, .75), True), ((2.7, 0, .85), False),
                          ((2.7, 0, .36), True), ((1.6, 0, .14), True)]:
        d = mm.signedDistanceToMesh(mm.MeshPart(result), xf(mm.Vector3f(*point)), options)
        assert d < -q if inside else d > q


def test_no_implicit_projection_and_no_automatic_voxels(tmp_path, monkeypatch):
    src = tmp_path/'layers.stl'
    mm.saveMesh(layers(), src)
    monkeypatch.setattr(engine, 'DENSE_MESH_FACES', 5)
    original = plane_repair.proposal

    def long_rims(mesh, mm):
        return dict(original(mesh, mm), longest_contour=4096)

    monkeypatch.setattr(plane_repair, 'proposal', long_rims)
    monkeypatch.setattr(plane_repair, 'reconstruct', lambda *a: pytest.fail('unrequested plane'))
    monkeypatch.setattr(engine, 'sparse_repair', lambda *a: pytest.fail('unrequested voxels'))
    with pytest.raises(engine.PlaneClosureAvailable) as pending:
        engine.run(src, settings=engine.Settings(.04, voxel_policy='off'), work_dir=tmp_path/'job')
    report = pending.value.report
    assert report['status'] == 'plane_closure_available' and report['plane_offer']['contours'] == 6
    assert 'after' not in report and not report['voxel_passes']


def test_do_not_project_a_closed_mesh_a_puncture_or_strict_job(tmp_path):
    closed = mm.makeCube(mm.Vector3f(6, 6, 1))
    assert plane_repair.proposal(closed, mm) is None
    punctured = mm.Mesh(closed)
    params = mm.SubdivideSettings()
    params.maxEdgeLen = .5
    mm.subdivideMesh(punctured, params)
    punctured.topology.deleteFace(mm.FaceId(0))
    assert plane_repair.proposal(punctured, mm) is None
    assert plane_repair.offer(layers(), mm, engine.Settings(.04, strict_tolerance=True)) is None
    for flags in ({'strict_tolerance': True}, {'request_voxel_fallback': True}):
        with pytest.raises(ValueError):
            engine.Settings(.04, request_plane=True, **flags).validate()
    src = tmp_path/'closed.stl'
    mm.saveMesh(closed, src)
    with pytest.raises(ValueError, match='основания'):
        engine.run(src, settings=engine.Settings(.04, request_plane=True), work_dir=tmp_path/'job')


def test_reject_oversize_before_casting_without_changing_quality(tmp_path, monkeypatch):
    src = tmp_path/'open.stl'
    mm.saveMesh(layers(), src)
    monkeypatch.setattr(plane_repair, 'MAX_RAYS', 100000)
    monkeypatch.setattr(plane_repair, '_project', lambda *a: pytest.fail('oversize map allocated'))
    with pytest.raises(ValueError, match='допуск') as refused:
        engine.run(src, settings=engine.Settings(.001, request_plane=True), work_dir=tmp_path/'job')
    assert refused.value.report['plane_repair']['minimum_quality_mm'] > .001
    assert refused.value.report['settings']['quality_mm'] == .001


def test_tile_seams_and_isolated_samples():
    n = relief_grid.TILE
    z = np.full((n*2+1, n*3+1), np.nan, np.float32)
    z[6:n+10, 3:n*2+4] = 1.
    z[n, n] = 3.
    z[n-3:n+3, 11:19] = np.nan
    z[n+17, n*2+7] = 1.
    v, f = relief_grid.build_solid(z, np.zeros(2), 1., .01, 0.,
                                       lambda a, b, h: ((a+b)*.5, h), {})
    mesh = mn.meshFromFacesVerts(f, v.astype(np.float32))
    info = engine.diagnostics(mesh, mm)
    assert engine.valid(info) and info['components'] == 2 and v[:, 2].max() == 3.
    assert 2*info['vertices']-info['triangles'] == 4


def test_real_gap_survives_subpixel_validation():
    z = np.ones((20, 20), dtype=np.float32)
    z[:, 0] = z[0] = np.nan
    z[8, 4] = z[8, 15] = np.nan
    z[4, :8] = np.nan
    z[11:14, 10:15] = np.nan
    audit = {}
    plane_repair._inspect_gaps(z, np.zeros(2), 1., 1., lambda xy: np.where(xy[:, 0] < 6, .5, np.nan), audit)
    assert audit['substep_gaps_closed'] == 1 and z[8, 4] == .5 and np.isnan(z[8, 15])
    assert np.isnan(z[4, :8]).all() and np.isnan(z[11:14, 10:15]).all()


def test_long_open_ridge_is_protected_between_supported_endpoints(monkeypatch):
    # A narrow lip half way between rows. Endpoints already have support,
    # and a taller layer covers a short stretch in the middle.
    vertices = np.array([[2., 4.5, 2.], [18., 4.5, 2.], [10., 4.6, 0.]])
    mesh = mn.meshFromFacesVerts(np.array([[0, 1, 2]], np.int32), vertices.astype(np.float32))
    z = np.zeros((10, 21), np.float32)
    z[4, [2, 18]] = 2.
    z[4, 10] = 3.
    audit = {}
    monkeypatch.setattr(plane_repair, 'RAY_BATCH', 8)
    plane_repair._protect_rims(mesh.topology, vertices, z, np.zeros(2), 1., 1.2, audit)
    assert 0 < audit['protected_rim_samples'] <= audit['rim_samples'] <= 16*8
    assert np.all(z[4, 2:19] >= 2.) and z[4, 10] == 3.


def test_grazing_rays_cannot_cross_the_base_or_raise_a_false_spike(monkeypatch):
    mesh = open_ring(.8, 3., .1, .64)
    vertices = mn.getNumpyVerts(mesh).astype(float)
    q = .04
    shape = plane_repair._shape(np.ptp(vertices, axis=0), q)
    original = mn.toNumpyArray

    def grazing(points):
        hits = original(points).copy()
        if len(hits) < np.prod(shape):  # contour refinement
            ids = np.flatnonzero(np.isfinite(hits[:, 2]))
            if len(ids) >= 2:
                hits[ids[:2], 2] = [-10., 10.]
        return hits

    monkeypatch.setattr(mn, 'toNumpyArray', grazing)
    audit = {}
    v, f = plane_repair._project(mesh, mm, np.eye(3), vertices, plane_repair.PITCH*q, shape, q,
                                 SimpleNamespace(update=lambda *args: None), audit)
    assert audit['out_of_bounds_hits'] >= 2
    assert v[:, 2].min() == audit['base_mm'] and v[:, 2].max() <= vertices[:, 2].max()
    assert engine.valid(engine.diagnostics(mn.meshFromFacesVerts(f, v.astype(np.float32)), mm))


def test_diagonally_connected_slit_never_becomes_a_chain_of_bores():
    z = np.full((33, 33), np.nan, np.float32)
    z[4:29, 4:29] = 1.
    np.fill_diagonal(z[:20, :20], np.nan)
    v, f = relief_grid.build_solid(z, np.zeros(2), .1, .01, 0.,
                                   lambda a, b, h: ((a+b)*.5, h), {})
    mesh = mn.meshFromFacesVerts(f, v.astype(np.float32))
    info = engine.diagnostics(mesh, mm)
    assert engine.valid(info) and info['components'] == 1
    assert 2*info['vertices']-info['triangles'] == 4
