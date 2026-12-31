"""Cancel doubled-back, nearly coplanar triangle strips before solid union.

A fold can be closed and consistently wound, yet project three layers onto
one wall.  Work on edge-connected disks only.  Never join separate sheets,
move the rim, bridge a bore, or blindly reverse an individual triangle.
"""
import math

import numpy as np

from .work import capacity, limit as record_limit


ANGLE = math.radians(.15)



def _disks(mesh, creases, mm):
    """Walk only from near-180-degree edges across locally coplanar neighbours."""
    topo = mesh.topology
    limit = math.cos(ANGLE)
    seen = set()
    edges = [mm.EdgeId() for _ in range(3)]
    budget = capacity(topo.numValidFaces())['sheet_faces']
    for crease in creases:
        edge = mm.EdgeId(crease)
        start = int(topo.left(edge))
        if start in seen or start < 0 or not topo.right(edge).valid():
            continue
        queue = [start]
        seen.add(start)
        for face in queue:
            if len(seen) > budget:
                record_limit('folds:disk', len(seen), budget, 'union')
                return
            topo.getTriEdges(mm.FaceId(face), *edges)
            for e in edges:
                other = int(topo.right(e))
                if other < 0 or other in seen:
                    continue
                if abs(mesh.dihedralAngleCos(e.undirected())) >= limit:
                    queue.append(other)
                    seen.add(other)
        if len(queue) >= 2:
            yield queue


def _boundary(triangles, points):
    edges = set()
    for row in triangles.tolist():
        for a, b in zip(row, row[1:]+row[:1]):
            if (b, a) in edges:
                edges.remove((b, a))
            else:
                edges.add((a, b))
    nxt = dict(edges)
    # A disk with k interior vertices has n-2+2k triangles. Reject
    # pinches and additional rings, including through holes.
    if not nxt or len(nxt) != len(edges) or set(nxt) != set(nxt.values()):
        return
    inner = set(triangles.ravel())-nxt.keys()
    cap = 16+math.isqrt(len(triangles))
    if len(inner) > cap:
        record_limit('folds:inner', len(inner), cap, 'union')
        return
    if len(edges)+2*len(inner) != len(triangles)+2:
        return
    x = min(nxt, key=lambda i: tuple(points[i]))
    loop = []
    while x in nxt:
        loop.append(x)
        x = nxt.pop(x)
    if not nxt and x == loop[0]:
        return np.array(loop, dtype=np.int32), sorted(inner, key=lambda i: tuple(points[i]))


def _insert(tri, inner, v, axis):
    # Preserve the original point only when the new projected disk
    # contains it unambiguously. Never snap a tip across the boundary.
    for vertex in inner:
        a, b, c = (v[tri]-v[vertex]).transpose(1, 0, 2)
        signs = np.column_stack([np.cross(a, b) @ axis, np.cross(b, c) @ axis, np.cross(c, a) @ axis])
        where = np.flatnonzero(np.all(signs > 0, axis=1) | np.all(signs < 0, axis=1))
        if len(where) != 1:
            return None
        i = where[0]
        x, y, z = tri[i]
        tri[i] = [x, y, vertex]
        tri = np.vstack((tri, [y, z, vertex], [z, x, vertex]))
    return tri


def _minimum_area(p):
    """Minimum area triangulation of a directed 3D contour, including concave rims."""
    n = len(p)
    costs = np.zeros((n, n))
    split = np.zeros((n, n), dtype=np.int32)
    for span in range(2, n):
        i = np.arange(n-span)[:, None]
        k = i+span
        j = i+np.arange(1, span)
        area = np.linalg.norm(np.cross(p[j]-p[i], p[k]-p[i]), axis=2)
        total = costs[i, j]+costs[j, k]+np.where(area > 0, area, np.inf)
        costs[i[:, 0], k[:, 0]] = total.min(axis=1)
        split[i[:, 0], k[:, 0]] = i[:, 0]+total.argmin(axis=1)+1
    if not np.isfinite(costs[0, -1]):
        return None, math.inf
    todo = [(0, n-1)]
    tris = []
    while todo:
        i, k = todo.pop()
        if k > i+1:
            j = int(split[i, k])
            tris.append((i, j, k))
            todo.extend(((i, j), (j, k)))
    return np.asarray(tris), costs[0, -1]/2


def unfold(mesh, mm, q, audit):
    from meshlib import mrmeshnumpy as mn
    creases = mesh.findCreaseEdges(math.pi-ANGLE)
    audit['crease_candidates'] = creases.count()
    size = mesh.topology.numValidFaces()
    cap = capacity(size)['fold_edges']
    if creases.count() > cap:
        record_limit('folds:creases', creases.count(), cap, 'union')
        return mesh
    if not creases.any():
        return mesh
    if mesh.topology.faceSize() != mesh.topology.numValidFaces():
        return mesh
    vertices = mn.getNumpyVerts(mesh).astype(float, copy=False)
    faces = mn.getNumpyFaces(mesh.topology).copy()
    changes = []
    budget = 4_000_000+min(16_000_000, 32*size)
    for ids in _disks(mesh, creases, mm):
        old = faces[ids]
        disk = _boundary(old, vertices)
        if disk is None:
            continue
        rim, inner = disk
        p = vertices[rim]
        xyz = vertices[np.unique(old)] if inner else p
        local = xyz-xyz.mean(axis=0)
        axis = np.linalg.svd(local, full_matrices=False)[-1][-1]
        width = float(np.ptp(local @ axis))
        if width > .1*q:
            continue
        a, b, c = vertices[old].transpose(1, 0, 2)
        normals = np.cross(b-a, c-a)
        area = np.linalg.norm(normals, axis=1).sum()/2
        signed = abs(normals.sum(axis=0) @ axis)/2
        if not signed < area*.99:
            continue
        if len(rim)**3 > budget:
            record_limit('folds:triangulation_work', len(rim)**3, budget, 'projected_triangulation')
            import manifold3d
            xy = np.delete(p, int(np.abs(axis).argmax()), axis=1)
            reverse = np.dot(xy[:, 0], np.roll(xy[:, 1], -1)-np.roll(xy[:, 1], 1)) < 0
            try:
                tri = manifold3d.triangulate([xy[::-1].copy() if reverse else xy])
            except (ValueError, RuntimeError):
                continue
            if len(tri) != len(rim)-2:
                continue
            if reverse:
                tri = len(rim)-1-tri[:, ::-1]
            a, b, c = p[tri].transpose(1, 0, 2)
            reduced = np.linalg.norm(np.cross(b-a, c-a), axis=1).sum()/2
        else:
            budget -= len(rim)**3
            tri, reduced = _minimum_area(p)
        if reduced >= area*.99:
            continue
        new = rim[tri]
        if inner:
            new = _insert(new, inner, vertices, axis)
            if new is None:
                continue
            a, b, c = vertices[new].transpose(1, 0, 2)
            reduced = np.linalg.norm(np.cross(b-a, c-a), axis=1).sum()/2
            if reduced >= area*.99:
                continue
        faces[ids] = new
        changes.append(dict(faces=len(ids), width_mm=width, cancelled_area_mm2=float(area-reduced)))
    if not changes:
        return mesh
    trial = mn.meshFromFacesVerts(faces, vertices)
    from .transfer import indexable
    if (trial.topology.numValidFaces() != len(faces) or trial.topology.numValidVerts() != len(vertices)
            or not trial.topology.isClosed() or not trial.topology.checkValidity() or not indexable(trial, mm)):
        audit['reason'] = 'connectivity'
        return mesh
    audit.update(patches=len(changes), faces=sum(x['faces'] for x in changes),
                 cancelled_area_mm2=sum(x['cancelled_area_mm2'] for x in changes),
                 max_width_mm=max(x['width_mm'] for x in changes))
    return trial


def join_contacts(mesh, pairs, mm, q, audit):
    """Overlap only facing sheets which already intersect across distinct solids.

    Grow the two planes from actual collision pairs, not proximity. Keep the
    operands unchanged for the subsequent independent fidelity/occupancy checks.
    """
    from meshlib import mrmeshnumpy as mn
    if not len(pairs) or len(pairs) > 250_000 or mesh.topology.numValidFaces() != mesh.topology.faceSize():
        return mesh
    f = mn.getNumpyFaces(mesh.topology)
    v = mn.getNumpyVerts(mesh).astype(float, copy=False)

    def cross(points, ids):
        a, b, c = points[f[ids]].transpose(1, 0, 2)
        return np.cross(b-a, c-a)

    limit = math.cos(ANGLE)
    ids, inv = np.unique(pairs.ravel(), return_inverse=True)
    normals = cross(v, ids)
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-30)
    a, b = normals[inv.reshape(-1, 2)].transpose(1, 0, 2)
    opposed = pairs[np.einsum('ij,ij->i', a, b) < -limit]
    if len(opposed) < 2:
        return mesh
    topo = mesh.topology
    labels, patches = {}, []
    edges = [mm.EdgeId() for _ in range(3)]
    cap = capacity(topo.numValidFaces())['sheet_faces']
    for seed in np.unique(opposed).tolist():
        if seed in labels:
            continue
        labels[seed] = len(patches)
        region = [seed]
        for face in region:
            if len(labels) > cap:
                record_limit('folds:contacts', len(labels), cap, 'union')
                return mesh
            topo.getTriEdges(mm.FaceId(face), *edges)
            for e in edges:
                nbr = int(topo.right(e))
                if nbr >= 0 and nbr not in labels and mesh.dihedralAngleCos(e.undirected()) >= limit:
                    labels[nbr] = len(patches)
                    region.append(nbr)
        patches.append(region)
    shared = {}
    for i, j in opposed.tolist():
        if labels[i] > labels[j]:
            i, j = j, i
        left, right = shared.setdefault((labels[i], labels[j]), (set(), set()))
        left.add(i)
        right.add(j)
    zones = {k for pair, sides in shared.items() if all(len(side) >= 2 for side in sides) for k in pair}
    if not zones:
        return mesh
    offsets = np.zeros_like(v)
    shifts = {}
    for k in sorted(zones):
        faces = patches[k]
        normals = cross(v, faces)
        area = np.linalg.norm(normals, axis=1).sum()
        direction = normals.sum(axis=0)/max(area, 1e-30)
        ids = np.unique(f[faces])
        # Reject a slow drift around a curved surface or a conflicting corner.
        if np.linalg.norm(direction) >= .9999 and np.ptp(v[ids] @ direction) <= q:
            shifts[k] = (ids, direction)
            offsets[ids] += direction
    # If two walls of a thin part share vertices, leave that contact
    # alone. An unrelated ambiguous corner must not veto all other pairs.
    keep = {k for k, (ids, d) in shifts.items() if np.all((offsets[ids] @ d) > .5)}
    zones = {k for pair, sides in shared.items() if keep.issuperset(pair) and
             all(len(side) >= 2 for side in sides) for k in pair}
    offsets.fill(0.)
    for k in sorted(zones):
        ids, direction = shifts[k]
        offsets[ids] += direction
    moved = np.flatnonzero(np.any(offsets, axis=1))
    offset = offsets[moved]
    offset /= np.maximum(1., np.linalg.norm(offset, axis=1, keepdims=True))
    points = v.copy()
    points[moved] = (v[moved]+offset*(.05*q)).astype(np.float32)
    distance = float(np.linalg.norm(points[moved]-v[moved], axis=1).max(initial=0.))
    if not 0 < distance <= .06*q:
        return mesh
    affected = np.any(np.any(v != points, axis=1)[f], axis=1)
    if np.any(np.einsum('ij,ij->i', cross(v, affected), cross(points, affected)) <= 0):
        return mesh
    trial = mn.meshFromFacesVerts(f, points)
    if not trial.topology.isClosed() or trial.topology.numValidFaces() != len(f):
        return mesh
    audit.update(planes=len(zones), moved_vertices=len(moved), maximum_shift_mm=distance)
    return trial


def finish(source, mesh, mm, q, report):
    """A Boolean can expose a smaller folded disk across formerly separate bodies."""
    from meshlib import mrmeshnumpy as mn
    from .engine import diagnostics, same_closed_surface_topology, valid
    from .deviation import source_deviation
    from .intersections import check
    from .policy import DoubleTree
    audit = report.setdefault('final_folds', {})
    trial = unfold(mesh, mm, q, audit)
    if trial is mesh:
        return None
    audit['accepted'] = False
    info = diagnostics(trial, mm)
    if not valid(info) or not same_closed_surface_topology(report['after'], info):
        return None
    if len(check(trial, audit.setdefault('exact', {}))):
        return None
    # Vertex projections alone cannot tell two triangulations apart.
    # Test new edges and interiors against the original, before any edits.
    vertices = mn.getNumpyVerts(trial)
    faces = mn.getNumpyFaces(trial.topology)
    changed = np.any(faces != mn.getNumpyFaces(mesh.topology), axis=1)
    cap = capacity(len(faces))['sheet_faces']
    if changed.sum() > cap:
        record_limit('folds:validation', changed.sum(), cap, 'unmodified_candidate')
        return None
    tri = vertices[faces[changed]]
    xyz = np.vstack((tri.mean(axis=1), ((tri+tri[:, [1, 2, 0]])*.5).reshape(-1, 3)))
    peak = float(DoubleTree(source).query(xyz)[0].max())
    audit['patch_to_source_mm'] = peak
    if peak > q:
        return None
    measured = source_deviation(source, trial, mm, q, None, report['acceleration'])
    if measured['vertices_over_quality'] or not measured['max_deviation_mm'] <= q:
        return None
    audit['accepted'] = True
    return trial, info, measured
