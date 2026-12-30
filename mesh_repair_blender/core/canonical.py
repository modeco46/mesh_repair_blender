"""Deterministic geometry identities, never a licence to join topological fans."""
import hashlib
import math

import numpy as np


def grid(points):
    lo = points.min(axis=0).astype(float)
    diagonal = math.dist(lo, points.max(axis=0))
    step = diagonal / (1 << 38) if diagonal else 1.
    # A local origin also works for details far from the scene origin.
    return lo + 0., step


def keys(points, origin, step):
    return np.rint((points-origin)/step).astype('<i8')


def ordered_faces(faces, ranks):
    ids = ranks[faces]
    offset = ids.argmin(axis=1)
    cols = (offset[:, None]+np.arange(3)) % 3
    rotated = np.take_along_axis(faces, cols, axis=1)
    a, b, c = ranks[rotated].T
    order = np.lexsort((b > c, np.maximum(b, c), np.minimum(b, c), a))
    return rotated[order], order


def ranks_for(points):
    origin, step = grid(points)
    lattice = keys(points, origin, step)
    # Fall back to exact coordinates for distinct points in one cell.
    order = np.lexsort((*points.T[::-1], *lattice.T[::-1]))
    rank = np.empty(len(points), np.int64)
    sorted_points = points[order]
    first = np.r_[True, np.any(sorted_points[1:] != sorted_points[:-1], axis=1)]
    rank[order] = np.cumsum(first)-1
    return rank, order[first], origin, step, lattice


def signature(mesh):
    from meshlib import mrmeshnumpy as mn
    v, f = mn.getNumpyVerts(mesh), mn.getNumpyFaces(mesh.topology)
    return ordered_snapshot(v, f)[1]


def ordered_snapshot(v, f):
    # The hash and the indexed export must refer to the exact same order.
    # BMesh can still cycle a triangle's corners afterwards without changing it.
    v = np.asarray(v, dtype=np.float64)
    ranks, unique, origin, step, lattice = ranks_for(v)
    faces, _ = ordered_faces(f, ranks)
    h = hashlib.sha256()
    h.update(np.asarray([*origin, step, len(unique), len(f)], '<f8'))
    h.update(lattice[unique])
    # A grid hash alone cannot distinguish sub-cell movement or prove equality.
    h.update(np.asarray(v[unique]+0., '<f8'))
    h.update(np.ascontiguousarray(ranks[faces], dtype='<i8'))
    return faces, (h.hexdigest(), dict(origin_mm=origin.tolist(), step_mm=step, bits=38))


def changed(source, result):
    """Exact multiset difference of triangle supports. Ignore winding, not multiplicity."""
    from meshlib import mrmeshnumpy as mn, mrmeshpy as mm
    arrays = []
    for mesh in (source, result):
        if mesh.topology.faceSize() != mesh.topology.numValidFaces():
            mesh = mm.Mesh(mesh)
            mesh.pack()
        arrays.append((mn.getNumpyVerts(mesh), mn.getNumpyFaces(mesh.topology)))
    (v, a), (w, b) = arrays
    # The SDK stores binary32. Unique rows are exact packed coordinate keys.
    coords = np.vstack((v, w)).astype(np.float32)
    coords[coords == 0] = 0
    ids = np.unique(coords.view('V12').ravel(), return_inverse=True)[1].ravel()
    rows = np.vstack((ids[a], ids[len(v):][b]))
    rows.sort(axis=1)
    if len(coords) <= 1 << 21:
        x, y, z = rows.T
        codes = (x << 42) | (y << 21) | z
    else:
        codes = rows.view(f'V{rows.itemsize*3}').ravel()
    order = np.argsort(codes, kind='stable')
    sorted_codes = codes[order]
    first = np.r_[0, np.flatnonzero(sorted_codes[1:] != sorted_codes[:-1])+1]
    left = order < len(a)
    n = np.add.reduceat(left, first)
    lengths = np.diff(np.r_[first, len(order)])
    pairs = np.minimum(n, lengths-n)
    keep = np.ones(len(order), bool)
    # Stable sort puts the source run before the result run in every group.
    offsets = np.arange(len(order)) - np.repeat(first, lengths)
    offsets -= np.where(left, 0, np.repeat(n, lengths))
    keep[order] = offsets >= np.repeat(pairs, lengths)
    return keep[:len(a)], keep[len(a):]
