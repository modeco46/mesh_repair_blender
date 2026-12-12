"""Recover closed bodies sharing triangulated patches, including deduplicated STL.

One edge with three incident triangles can be two bodies using a common
triangle. Never cap those edges individually. Split only when the oriented
incidences give two consistent layers and both layers close independently.
"""
import math

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


def _layers(faces, vertices, audit):
    n = len(faces)
    a = faces.ravel()
    b = faces[:, (1, 2, 0)].ravel()
    keys = np.minimum(a, b).astype(np.int64)*len(vertices) + np.maximum(a, b)
    order = np.argsort(keys, kind='stable')
    sorted_keys = keys[order]
    first = np.r_[0, np.flatnonzero(sorted_keys[1:] != sorted_keys[:-1])+1]
    counts = np.diff(np.r_[first, len(order)])
    if counts.max() > 4 or not np.any(counts == 3):
        return None
    audit.update(triple_edges=int((counts == 3).sum()), four_way_edges=int((counts == 4).sum()))
    # Ordinary manifold edges join triangles of the same patch.
    ordinary = first[counts == 2]
    i, j = order[ordinary], order[ordinary+1]
    if np.any(a[i] == a[j]):
        return None
    graph = coo_matrix((np.ones(len(i), np.int8), (i//3, j//3)), shape=(n, n))
    size, labels = connected_components(graph, directed=False)
    del graph, i, j, ordinary, sorted_keys
    # Two triangles traversing a seam in the same direction cannot be in
    # the same layer. Solve all such inequalities as a bipartite graph.
    seams = order[np.repeat(counts >= 3, counts)]
    groups = np.lexsort((a[seams] < b[seams], keys[seams]))
    seams = seams[groups]
    together = (keys[seams[1:]] == keys[seams[:-1]]) & (a[seams[1:]] == a[seams[:-1]])
    if np.any(together[1:] & together[:-1]):
        return None
    ids = labels[seams//3]
    x, y = ids[1:][together], ids[:-1][together]
    graph = coo_matrix((np.ones(2*len(x), np.int8), (np.r_[x, x+size], np.r_[y+size, y])),
                       shape=(2*size, 2*size))
    _, colors = connected_components(graph, directed=False)
    if np.any(colors[:size] == colors[size:]):
        return None
    # 0 = independent body, 1/2 = separate layers, 3 = shared by both.
    membership = np.zeros(size, dtype=np.uint8)
    membership[ids] = 3
    distinct = np.unique(np.r_[x, y])
    membership[distinct] = np.where(colors[distinct] < colors[distinct+size], 1, 2)
    if not np.any(membership == 3):
        return None
    # An unmatched boundary is not an invitation to make a second copy
    # of an unrelated open sheet.
    if np.any(membership[labels[order[first[counts == 1]]//3]] == 3):
        return None
    return membership[labels]


def separate(mesh, mm, quality, remove_small, audit):
    from meshlib import mrmeshnumpy as mn
    from .orientation import orient_closed_components
    coords = mn.getNumpyVerts(mesh)
    vertices, inverse = np.unique(coords, axis=0, return_inverse=True)
    if len(vertices) == len(coords):
        return None
    mapped = inverse.ravel()[mn.getNumpyFaces(mesh.topology)].astype(np.int32)
    keys = np.sort(mapped, axis=1)
    if np.any(keys[:, :2] == keys[:, 1:]):
        return None
    _, idx, inverse, copies = np.unique(keys, axis=0, return_index=True, return_inverse=True, return_counts=True)
    if copies.max() > 2:
        return None
    faces = mapped[idx]
    del keys
    membership = _layers(faces, vertices, audit)
    if membership is None:
        return None
    if copies.max() > 1:
        # Opposite windings indicate a contact between adjacent solids,
        # not two skins sharing the same exterior. Use the ordinary solver.
        repeated = (copies == 2) & (membership == 3)
        groups = inverse.ravel()
        rows = mapped[repeated[groups]]
        a, b, c = rows.T
        parity = (a > b) ^ (b > c) ^ (c > a)
        sums = np.bincount(groups[repeated[groups]], weights=parity)
        if np.any(sums == 1):
            return None
    del inverse, mapped
    audit.update(shared_faces=int((membership == 3).sum()), duplicate_faces=int((copies == 2).sum()))
    result = mm.Mesh()
    loose = []
    unassigned = (copies == 2) & (membership != 3)
    for bit in (1, 2, 0):
        mask = (membership & bit) != 0 if bit else membership == 0
        if not bit:
            audit['layer_bodies'] = mm.MeshComponents.getNumComponents(mm.MeshPart(result))
        if not mask.any():
            continue
        layer = mn.meshFromFacesVerts(faces[mask], vertices)
        layer.pack()
        if layer.topology.numValidFaces() != int(mask.sum()):
            return None
        # A duplicated face assigned to just one body would change the
        # winding of the solid. Only an isolated two-sided flap may vanish.
        extra = np.flatnonzero(unassigned[mask])
        if len(extra) > 64 or (len(extra) and layer.topology.isClosed()):
            return None
        if not layer.topology.isClosed():
            # A lone flap can remain at a fork after STL deduplication.
            # Never drop a connected open body or a remote triangle.
            edges = layer.topology.findLeftBdEdges()
            if not bit or not remove_small or edges.count() > 192:
                return None
            border = mm.FaceBitSet()
            for e in edges:
                border.autoResizeSet(layer.topology.right(e))
            if not border.any() or edges.count() != 3*border.count():
                return None
            if len(extra) and not set(extra).issubset(map(int, border)):
                return None
            loose.append(layer.cloneRegion(border))
            layer.deleteFaces(border)
            layer.pack()
        if not layer.topology.isClosed() or not layer.topology.numValidFaces():
            return None
        result.addMesh(layer)
    if not result.topology.checkValidity():
        return None
    count = mm.MeshComponents.getNumComponents(mm.MeshPart(result))
    if not 2 <= count <= 32:
        return None
    for fragment in loose:
        distance = math.sqrt(mm.findMaxDistanceSqOneWay(mm.MeshPart(result), mm.MeshPart(fragment)))
        if not math.isfinite(distance) or distance > .5*quality:
            return None
        audit['flap_distance_mm'] = max(distance, audit.get('flap_distance_mm', 0.))
    audit['flap_triangles'] = sum(f.topology.numValidFaces() for f in loose)
    audit['flipped'] = orient_closed_components(result, mm)
    audit['bodies'] = count
    return result
