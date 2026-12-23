"""Resolve overlapping extruded walls using the boundary of the intact surface."""

import numpy as np


def _edges(faces, size):
    a, b = faces.ravel(), faces[:, [1, 2, 0]].ravel()
    keys = np.minimum(a, b).astype(np.int64)*size + np.maximum(a, b)
    return np.unique(keys, return_counts=True)


def _bases(vertices, faces, repeated, precision, plane):
    """Only consider a fork when its columns end on the same supporting plane."""
    if plane:
        normal = np.asarray(plane['normal'])
        height = (vertices-plane['point_mm']) @ normal
        yield abs(height) <= precision, normal, 0
        return
    # STL import can give different vertex IDs to the same point on each
    # sheet. Only faces touching such points can contribute a fork.
    edges, count = _edges(faces[repeated[faces].any(axis=1)], len(vertices))
    fork = edges[count > 2]
    if not len(fork):
        return
    a, b = np.divmod(fork, len(vertices))
    columns = vertices[b]-vertices[a]
    axis = columns[np.argmax(np.linalg.norm(columns, axis=1))]
    length = np.linalg.norm(axis)
    if length <= precision:
        return
    axis = axis/length
    if np.max(np.linalg.norm(np.cross(columns, axis), axis=1)) > precision:
        return
    heights = (vertices-vertices[a[0]]) @ axis
    for sign in (1, -1):
        height = sign * heights
        base = height <= height.min()+precision
        if np.all(base[a] ^ base[b]):
            yield base, sign*axis, len(fork)


def _strip(vertices, faces, base, normal, precision):
    """Identify a complete pair of existing triangles per exposed front edge."""
    from scipy.spatial import cKDTree

    side = base[faces].any(axis=1)
    if not side.any() or side.all():
        return
    edges, counts = _edges(faces[~side], len(vertices))
    rim = edges[counts == 1]
    if not 3 <= len(rim) <= 65536 or counts.max() > 2:
        return
    ends = np.column_stack(np.divmod(rim, len(vertices)))
    top, degree = np.unique(ends, return_counts=True)
    if not np.all(degree == 2):
        return  # No branches or pinched loops on the front.
    floor = np.flatnonzero(base)
    points = vertices[top]-vertices[floor[0]]
    foot = points-(points @ normal)[:, None]*normal
    distances, indices = cKDTree(vertices[floor]-vertices[floor[0]]).query(foot, k=2)
    if np.any(distances[:, 0] > precision) or np.any(distances[:, 1] <= precision):
        return
    matching = floor[indices[:, 0]]
    if len(np.unique(matching)) != len(top):
        return

    # Both diagonals of a wall quad are possible. Keep the existing diagonal,
    # and reject gaps, overlapping alternatives or an incomplete strip.
    columns = np.full(len(vertices), -1, dtype=np.int64)
    columns[top] = columns[matching] = top
    wall = np.flatnonzero(side & ~base[faces].all(axis=1))
    pairs = columns[faces[wall]]
    lo, hi = pairs.min(axis=1), pairs.max(axis=1)
    keys = lo*len(vertices)+hi
    valid = (lo >= 0) & ((pairs == lo[:, None]) | (pairs == hi[:, None])).all(axis=1)
    selected = valid & np.isin(keys, rim)
    ids = wall[selected]
    if len(ids) != 2*len(rim):
        return
    order = np.argsort(keys[selected])
    if not np.array_equal(keys[selected][order], np.repeat(rim, 2)):
        return
    quads = faces[ids[order]].reshape(-1, 2, 3)
    first, second = quads[:, 0], quads[:, 1]
    shared = (first[:, :, None] == second[:, None, :]).any(axis=2)
    if not np.all(shared.sum(axis=1) == 2):
        return
    diagonal = first[shared].reshape(-1, 2)
    if not np.all(base[diagonal].sum(axis=1) == 1) or np.any(np.diff(columns[diagonal], axis=1) == 0):
        return
    keep = ~side
    keep[ids] = True
    if not 0 < (~keep).sum() <= 50000:
        return
    return keep, ids, len(rim)


def recover_strips(part, mm, quality, acceleration, *, plane=None):
    """Discard only redundant triangles proved close to retained walls, never the front."""
    from meshlib import mrmeshnumpy as mn
    from .layered_relief import check_exposed_join

    if part.topology.isClosed():
        return
    vertices, inverse, counts = np.unique(mn.getNumpyVerts(part), axis=0, return_inverse=True, return_counts=True)
    if counts.max() == 1 and not plane:
        return
    raw = mn.getNumpyFaces(part.topology)
    faces = inverse.ravel()[raw[(raw >= 0).all(axis=1)]].astype(np.int32)
    precision = 32*np.finfo(np.float32).eps*max(1., float(abs(vertices).max()))
    if precision > .1*quality:
        return
    for base, normal, forks in _bases(vertices, faces, counts > 1, precision, plane):
        strip = _strip(vertices, faces, base, normal, precision)
        if strip is None:
            continue
        keep, ids, edges = strip
        walls = mn.meshFromFacesVerts(faces[ids], vertices)
        walls.pack()
        if walls.topology.numValidFaces() != len(ids):
            continue
        proof = check_exposed_join(vertices[faces[~keep]], walls, quality, acceleration, mm)
        if not proof['verified']:
            continue
        result = mn.meshFromFacesVerts(faces[keep], vertices)
        result.pack()
        if (result.topology.numValidFaces() != int(keep.sum()) or not result.topology.checkValidity()
                or result.topology.findLeftBdEdges().count() != edges or mm.hasMultipleEdges(result.topology)
                or mm.MeshComponents.getNumComponents(mm.MeshPart(result)) != 1
                or mm.findSelfCollidingTriangles(mm.MeshPart(result), outCollidingPairs=None)):
            continue
        return result, dict(fork_edges=forks, redundant_faces=int((~keep).sum()), wall_triangles=len(ids),
                            plane_precision_mm=float(precision),
                            upper_bound_mm=float(proof['upper_bound_mm']), limit_mm=quality,
                            checked_subtriangles=proof['checked_subtriangles'])
