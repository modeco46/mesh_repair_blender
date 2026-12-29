"""Exterior junctions must survive conversion to an indexed mesh and STL."""
import time

import numpy as np
import pytest
from meshlib import mrmeshpy as mm, mrmeshnumpy as mn

from mesh_repair_blender.core import contact_hull as hull, engine, surface_union as su


def touching_boxes(offset, size=1.):
    boxes = mm.makeCube(mm.Vector3f.diagonal(size), mm.Vector3f(0, 0, 0))
    boxes.addMesh(mm.makeCube(mm.Vector3f.diagonal(size), mm.Vector3f(*(size*np.array(offset)))))
    points, ids = np.unique(mn.getNumpyVerts(boxes), axis=0, return_inverse=True)
    faces = ids.ravel()[mn.getNumpyFaces(boxes.topology)].astype(np.int32)
    return boxes, points, faces


@pytest.mark.parametrize('size,axis', [(.25, 0), (2., 1), (10., 2)])
def test_four_way_edge_with_reordered_facets_and_rotated_axis(tmp_path, size, axis):
    shift = [1, 1, 1]
    shift[axis] = 0
    source, points, faces = touching_boxes(shift, size)
    rng = np.random.default_rng(axis)
    order = rng.permutation(len(points))
    faces = np.argsort(order)[rng.permutation(faces)].astype(np.int32)
    report = {}
    result, info, reference = hull.recover(
        source, mm, engine.Settings(.003, disable_cuda=True), {'cuda_disabled': True}, tmp_path,
        time.monotonic()+20, report, points=points[order], faces=faces)
    assert report['four_way_edges'] == 1 and report['surface']['accepted']
    assert report['occupancy']['disagreements'] == 0
    assert info['components'] == 2 and engine.valid(info) and engine.valid(report['stl'])
    assert info['triangles'] == 24 and not mm.findCloseVertices(result, 0.).any()
    assert info['signed_volume_mm3'] == pytest.approx(source.volume(), rel=.001)
    assert reference.topology.isClosed() and report['displacement']['verified']


def test_opposite_facets_cancel_but_coincident_same_winding_is_rejected(tmp_path):
    source, points, faces = touching_boxes((0, 0, 1))
    audit = {}
    _, info, _ = hull.recover(source, mm, engine.Settings(.002), {'cuda_disabled': True},
                              tmp_path, time.monotonic()+20, audit, points=points, faces=faces)
    assert audit['opposite_pairs'] == 2 and info['components'] == 1
    assert info['triangles'] == 20 and info['signed_volume_mm3'] == pytest.approx(2.)
    with pytest.raises(ValueError, match='ориентация'):
        hull._cancel(points, np.vstack((faces[:12], faces[0])), .002, {})


def test_contact_split_fails_closed_on_holes_and_unbalanced_halfedges():
    _, points, faces = touching_boxes((1, 1, 0))
    with pytest.raises(ValueError, match='открытые'):
        hull._split(points, faces[:-1], {})
    faces[0] = faces[0, ::-1]
    with pytest.raises(ValueError, match='несогласованно'):
        hull._split(points, faces, {})


def test_distinct_close_walls_are_not_welded_by_position():
    _, points, faces = touching_boxes((0, 0, 1.00001))
    # Simulate an arbitrarily close pair without a connecting edge.
    points[points[:, 2] > 1, 2] -= points[points[:, 2] > 1, 2].min() - (1+1.e-10)
    original = points.copy()
    out, triangles = hull._cancel(points, faces, .003, {})
    assert np.array_equal(out, original) and len(triangles) == 24


@pytest.mark.parametrize('strict', [False, True])
def test_assembly_reuses_exterior_once_and_honors_strict_tolerance(tmp_path, monkeypatch, strict):
    source, points, faces = touching_boxes((1, 1, 0))
    # An intersection split introduced an edge shorter than a float32
    # step. One adjacent triangle still terminates at the original point.
    i, j, k = faces[0]
    points = np.vstack((points, points[i]+1.e-10))
    faces = np.vstack((faces[1:], [len(points)-1, j, k], [i, len(points)-1, k])).astype(np.int32)
    calls = []

    def failed_union(*args):
        raise ValueError('operand failure')

    def exterior(cmd, folder, deadline):
        calls.append(cmd[-1])
        np.save(folder/'points.npy', points)
        np.save(folder/'triangles.npy', faces)

    monkeypatch.setattr(mm, 'uniteManyMeshes', failed_union)
    monkeypatch.setattr(su, 'run_solver', exterior)
    report, refs = {'acceleration': {'cuda_disabled': True}}, {}
    result, info = su.repair_assembly(
        source, engine.diagnostics(source, mm), mm, engine.Settings(.003, strict_tolerance=strict),
        engine.Progress(lambda _: None), report, lambda _: None, tmp_path, references=refs)
    assert calls == ['exterior']
    if strict:
        assert result is None and not refs
    else:
        assert report['surface_union']['method'] == 'contact_hull'
        assert engine.valid(info) and 'exterior' in refs


@pytest.mark.parametrize('shift,copies', [((1, 1, 0), 1), ((1, 1, 1), 36)])
def test_colliding_initial_move_rolls_back_whole_site_and_recovers(shift, copies, monkeypatch):
    """A colliding first move must still reach the constrained fan search."""
    mesh = mm.Mesh()
    for i in range(copies):
        pair = touching_boxes(shift)[0]
        pair.transform(mm.AffineXf3f.translation(mm.Vector3f(3*(i % 6), 3*(i//6), 0)))
        mesh.addMesh(pair)
    original = mn.getNumpyVerts(mesh).copy()
    q = .02

    def cross_contacts(trial, params):
        # Move the two sides into each other at a shared edge or corner.
        for v in params.region:
            direction = 1 if int(v) % 16 < 8 else -1
            trial.points[v] += mm.Vector3f(*shift) * (direction*.5*params.maxInitialDist)
        trial.invalidateCaches()
        assert mm.findSelfCollidingTrianglesBS(mm.MeshPart(trial)).count() >= 2*copies

    monkeypatch.setattr(mm, 'relax', cross_contacts)
    report = {}
    out = hull._separate(mesh, mm, engine.Settings(q), time.monotonic()+20, report)
    if copies > 1:
        assert report['batch_rejection'] and report['local_fan_vertices'] > 64
        assert sum(report['rolled_back_sites']) >= copies
        assert 0 < report['retry_step_mm'] <= 8*np.spacing(np.float32(abs(original).max()))
    assert report['displacement']['verified']
    assert np.array_equal(original, mn.getNumpyVerts(mesh))
    assert not mm.findCloseVertices(out, 0.).any()
    assert engine.valid(engine.diagnostics(out, mm))
