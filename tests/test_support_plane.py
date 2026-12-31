"""Intersecting sheets on supporting planes, including a genuine through bore."""
from dataclasses import replace

import numpy as np
import pytest
from meshlib import mrmeshpy as mm, mrmeshnumpy as mn

from mesh_repair_blender.core import canonical, engine, intersections, support_plane


def slab(*, handle=False, tilt=0., lift=0., cross_bore=False):
    # A grid with one square through hole. Fold the top surface by adding
    # a flat, self-intersecting tube between two of its triangles.
    grid = [(x, y, 1.) for x in range(7) for y in range(7)]
    top = []
    for x in range(6):
        for y in range(6):
            if (x, y) != (3, 3):
                a = x*7+y
                top.extend([(a, a+7, a+8), (a+8, a+1, a)])
    n = len(grid)
    v = np.array(grid+[(x, y, 0.) for x, y, z in grid])
    sides = []
    for i, j in support_plane._rim(np.array(top)).items():
        sides.extend([(j, i, i+n), (i+n, j+n, j)])
    base = [tuple(i+n for i in reversed(row)) for row in top]
    if handle:
        first = top.pop(14)
        second = top.pop(51 if cross_bore else 47)[::-1]
        for k in range(3):
            i, j = first[k-1], first[k]
            a, b = second[k-1], second[k]
            top.extend([(i, j, b), (i, b, a)])
        v[list(first), 2] += lift
    c, s = np.cos(tilt), np.sin(tilt)
    v = v @ np.array([[c, 0., -s], [0., 1., 0.], [s, 0., c]]) + [1., 2., 3.]
    mesh = mn.meshFromFacesVerts(np.array(top+base+sides), v)
    mesh.pack()
    assert mesh.topology.isClosed() and mesh.topology.checkValidity()
    return mesh


@pytest.mark.parametrize('tilt', [0., .53, np.pi/2, 3.5])
def test_retriangulate_intersecting_handle_preserves_bore(tilt):
    mesh = slab(handle=True, tilt=tilt)
    hits = intersections.check(mesh, {})
    assert len(hits)
    before = canonical.signature(mesh)
    trial, proof = support_plane.recover(mesh, hits, mm, .002, {'cuda_disabled': True})
    assert canonical.signature(mesh) == before
    assert proof['verified'] and proof['contours'] == 2 and proof['folded_handles'] == 1
    assert proof['rim_shift_mm'] == 0 and proof['upper_bound_mm'] < .001
    after = engine.diagnostics(trial, mm)
    assert engine.valid(after) and not len(intersections.check(trial, {}))
    assert engine.same_closed_surface_topology(engine.topology_info(slab(), mm), after)
    assert after['signed_volume_mm3'] == pytest.approx(35., rel=1.e-6)


def test_validation_requires_exact_rerun_and_respects_protected_modes(monkeypatch):
    mesh = slab(handle=True)
    source = slab()
    info = engine.diagnostics(mesh, mm)
    settings = engine.Settings(.002, disable_cuda=True)
    monkeypatch.setattr(intersections, '_proposals', lambda *a: iter(()))
    for flags in ({'preserve_cavities': True}, {'strict_tolerance': True}, {}):
        report = {'acceleration': {'cuda_disabled': True}}
        trial, after = intersections.validate(source, mesh, info, mm, replace(settings, **flags), report)
        audit = report['output_intersections']
        if flags:
            assert trial is None and not audit['accepted']
        else:
            assert trial is not None and engine.valid(after)
            assert audit['method'] == 'support_plane' and audit['retry']['pairs'] == 0
            assert audit['fidelity']['accepted'] and report['warnings']


def test_no_flattening_of_a_raised_bridge():
    m = slab(handle=True, lift=.03)
    hits = intersections.check(m, {})
    assert len(hits) and support_plane.recover(m, hits, mm, .002, {}) is None


def test_fold_reaching_inside_bore_is_not_discarded():
    m = slab(handle=True, cross_bore=True)
    hits = intersections.check(m, {})
    assert len(hits) and support_plane.recover(m, hits, mm, .002, {}) is None


def test_collapsed_rim_reopens_without_moving_other_vertices_or_reversing_walls():
    q = .02
    theta = (1-6*np.arange(3))*np.pi/9
    wall = np.column_stack([np.cos(theta), np.sin(theta), np.ones(3)])
    collapsed = wall.copy()
    collapsed[:, 1:] = 0
    v = np.vstack((collapsed*.0004*q, wall)).astype(np.float32).astype(float)
    ring = np.arange(3)
    sides = np.array([r for i in range(3) for j in [(i+1)%3] for r in [(i, j, i+3), (i+3, j, j+3)]])
    w, shift = next(support_plane._positions(v, sides, [ring], (0, 1, 2), q))
    assert 0 < shift <= .01*q and np.array_equal(w[3:], v[3:])
    assert support_plane._normals(w, ring[None, :])[0, 2] < 0
    assert ((support_plane._normals(v, sides)*support_plane._normals(w, sides)).sum(axis=1) > 0).all()
    assert not len(intersections._pairs(w, sides))
    # A long straight seam is not a microscopic collapsed opening.
    v[ring, 0] *= 100
    unchanged, shift = next(support_plane._positions(v, sides, [ring], (0, 1, 2), q))
    assert shift == 0. and unchanged is v
