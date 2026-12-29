"""Resolve closed, crossing sheets on an otherwise unusable outer hull.

CGAL reports every facet reachable from the unbounded cell. Four such
facets can end at one edge. Feeding these to a manifold importer loses
the cyclic order and can leave artificial boundaries. Resolve the incidence
in double precision, then validate the actual float32 solid.
"""
from pathlib import Path
import tempfile
import time

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from .adaptive import check_deadline
from .orientation import unique_rows


def _groups(size, a, b):
    graph = coo_matrix((np.ones(len(a), np.int8), (a, b)), shape=(size, size))
    return connected_components(graph, directed=False)


def _cancel(points, faces, q, audit):
    # Contract only edges shorter than a fraction of one float32 coordinate
    # step. Never weld unrelated points on opposite walls across a gap.
    epsilon = min(q/1024, float(np.spacing(np.float32(np.abs(points).max())))/8)
    a, b = faces.ravel(), faces[:, (1, 2, 0)].ravel()
    tiny = np.linalg.norm(points[a]-points[b], axis=1) < epsilon
    if tiny.any():
        count, ids = _groups(len(points), a[tiny], b[tiny])
        representatives = np.zeros(count, dtype=np.int32)
        representatives[ids] = np.arange(len(ids))
        merged = points[representatives]
        movement = float(np.linalg.norm(points-merged[ids], axis=1).max())
        if movement > .01*q:
            raise ValueError('Слишком длинная цепочка совпадающих рёбер.')
        audit.update(merged_vertices=len(points)-count, maximum_merge_mm=movement)
        points, faces = merged, ids[faces]
    a, b, c = faces.T
    faces = faces[(a != b) & (b != c) & (a != c)]
    if not len(faces):
        raise ValueError('Нет граней ненулевой площади.')
    _, _, groups, counts = unique_rows(np.sort(faces, axis=1))
    repeated = counts[groups] > 1
    if repeated.any():
        a, b, c = faces[repeated].T
        winding = (a > b) ^ (b > c) ^ (c > a)
        parity = np.bincount(groups[repeated], weights=winding, minlength=len(counts))
        if counts.max() > 2 or np.any(parity[counts == 2] != 1):
            raise ValueError('Неоднозначная ориентация совпадающих граней.')
    audit['opposite_pairs'] = int(repeated.sum()//2)
    return points, faces[~repeated]


def _junction_pairs(points, start, end, opposite, junctions, audit):
    lo = np.minimum(start[junctions[:, 0]], end[junctions[:, 0]])
    hi = np.maximum(start[junctions[:, 0]], end[junctions[:, 0]])
    axis = points[hi]-points[lo]
    rays = points[start[opposite[junctions]]]-points[lo, None]
    # A forward halfedge has its outward normal pointing towards the
    # next counterclockwise sector. Pair across that exterior sector.
    y = np.cross(axis, rays[:, 0])
    x = np.cross(y, axis)
    x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-30)
    y /= np.maximum(np.linalg.norm(y, axis=1, keepdims=True), 1e-30)
    angles = np.arctan2((rays*y[:, None]).sum(-1), (rays*x[:, None]).sum(-1))
    ordered = np.take_along_axis(junctions, angles.argsort(axis=1), axis=1)
    forward = start[ordered] == lo[:, None]
    if np.any(forward.sum(axis=1)*2 != junctions.shape[1]):
        raise ValueError('Стык содержит несогласованные направления рёбер.')
    # A collapsed sector can tie the angles. Preserve cyclic order within
    # each orientation. This is only a proposal until both shape tests pass.
    tied = (forward == np.roll(forward, 1, axis=1)).any(axis=1)
    if tied.any():
        edges, signs = ordered[tied], forward[tied]
        ordered[tied] = np.column_stack((edges[signs], edges[~signs])).reshape(-1, junctions.shape[1])
        forward = start[ordered] == lo[:, None]
    audit.setdefault('junctions', {})[str(junctions.shape[1])] = len(lo)
    audit['ambiguous_edges'] = audit.get('ambiguous_edges', 0) + int(tied.sum())
    if junctions.shape[1] == 4:
        audit['four_way_edges'] = len(lo)
    return np.column_stack((ordered[forward], np.roll(ordered, -1, axis=1)[forward]))


def _split(points, faces, audit):
    if not len(faces):
        raise ValueError('Пустая наружная поверхность.')
    corners = np.arange(faces.size, dtype=np.int32).reshape(-1, 3)
    nxt, prev = corners[:, (1, 2, 0)].ravel(), corners[:, (2, 0, 1)].ravel()
    start = faces.ravel()
    end = start[nxt]
    keys = np.minimum(start, end).astype(np.int64)*len(points) + np.maximum(start, end)
    order = np.argsort(keys, kind='stable')
    first = np.r_[0, np.flatnonzero(np.diff(keys[order]))+1]
    counts = np.diff(np.r_[first, len(order)])
    if np.any(counts % 2):
        raise ValueError('Остались открытые или многослойные рёбра.')
    simple = first[counts == 2]
    left, right = order[simple], order[simple+1]
    if np.any(start[left] != end[right]):
        raise ValueError('Соседние грани направлены несогласованно.')
    if not np.any(counts > 2):
        return points, faces
    blocks = []
    # Even, balanced fans of arbitrary multiplicity. Do not pair a sheet
    # with a made-up neighbour when an open / odd incidence is detected.
    for k in np.unique(counts[counts > 2]):
        junctions = order[first[counts == k, None]+np.arange(k)]
        blocks.append((int(k)//2, _junction_pairs(points, start, end, prev, junctions, audit)))
    pairs = np.vstack([p for _, p in blocks])
    # Only corners at the junctions need a graph. Each connected fan gets
    # its own index before any constrained separation of coincident points.
    marked = np.zeros(len(points), dtype=bool)
    marked[start[pairs]] = True
    mask = marked[start]
    ids = np.flatnonzero(mask)
    local = np.zeros(len(start), dtype=np.int32)
    local[ids] = np.arange(len(ids))
    # Retain only graph edges incident to junctions. A contact between
    # two solids can share both endpoint fans after the first pairing.
    # In that case connect each solid to itself around the material
    # sector instead of leaving two edges with identical endpoints.
    src, dst = np.r_[left, right], np.r_[nxt[right], nxt[left]]
    keep = mask[src]
    src, dst = local[src[keep]], local[dst[keep]]

    def fans():
        a, b = pairs.T
        return _groups(len(ids), np.r_[src, local[a], local[b]], np.r_[dst, local[nxt[b]], local[nxt[a]]])

    size, groups = fans()
    offset = 0
    for width, block in blocks:
        view = pairs[offset:offset+len(block)].reshape(-1, width, 2)
        offset += len(block)
        edge = view[:, :, 0]
        labels = groups[local[edge]].astype(np.int64)*size + groups[local[nxt[edge]]]
        joined = (np.diff(np.sort(labels, axis=1), axis=1) == 0).any(axis=1)
        if joined.any():
            view[joined, :, 1] = np.roll(view[joined, :, 1], 1, axis=1)
            audit['repaired_double_edges'] = audit.get('repaired_double_edges', 0) + int(joined.sum())
            size, groups = fans()
    origins = np.empty(size, dtype=np.int32)
    origins[groups] = start[ids]
    result = start.copy()
    result[ids] = len(points)+groups
    return np.vstack((points, points[origins])), result.reshape(-1, 3)


def _solids(mesh, mm, q, remove_small):
    if not mesh.topology.isClosed() or not mesh.topology.checkValidity():
        raise ValueError('Не удалось получить замкнутые стенки.')
    regions = mm.MeshComponents.getAllComponents(mm.MeshPart(mesh))
    keep = mm.FaceBitSet()
    for region in regions:
        volume = mesh.volume(region)
        if remove_small and region.count() < 50 and abs(volume) < q**3:
            continue
        if not volume > 0:
            raise ValueError('Обнаружена оболочка с неположительным объёмом.')
        keep |= region
    if not keep.any():
        raise ValueError('Не найдено замкнутого тела.')
    if keep.count() != mesh.topology.numValidFaces():
        mesh = mesh.cloneRegion(keep)
        mesh.pack()
    return mesh


def _clean(mesh, mm, settings, deadline, audit):
    from .surface_recovery import _cut_contacts
    q = settings.quality_mm
    mesh = _solids(mesh, mm, q, settings.remove_small_shells)
    hits = mm.findSelfCollidingTrianglesBS(mm.MeshPart(mesh))
    counts = audit['intersecting_faces'] = [hits.count()]
    if not hits.any():
        return mesh
    if hits.count() > 2048:
        raise ValueError('Слишком много пересечений для локальной правки стыков.')
    check_deadline(deadline)
    region = hits | mm.findDegenerateFaces(mm.MeshPart(mesh))
    mm.expand(mesh.topology, region, 1)
    trial = mm.Mesh(mesh)
    params = mm.ResolveMeshDegenSettings()
    params.region = region
    params.maxDeviation = params.tinyEdgeLength = q/300
    params.criticalAspectRatio = 1000
    params.maxAngleChange = -1.
    mm.resolveMeshDegenerations(trial, params)
    trial.pack()
    mesh = _solids(trial, mm, q, settings.remove_small_shells)
    hits = mm.findSelfCollidingTrianglesBS(mm.MeshPart(mesh))
    counts.append(hits.count())
    for expand, movement in ((0, 0.), (0, .01*q), (1, 0.), (1, q/30)):
        if not hits.any():
            break
        check_deadline(deadline)
        trial = _cut_contacts(mesh, mm, hits, expand, movement)
        trial = _solids(trial, mm, q, settings.remove_small_shells)
        remaining = mm.findSelfCollidingTrianglesBS(mm.MeshPart(trial))
        counts.append(remaining.count())
        if remaining.count() < hits.count():
            mesh, hits = trial, remaining
    if hits.any():
        raise ValueError('Не устранены пересечения на стыках стенок.')
    return mesh


def _separate(mesh, mm, settings, deadline, audit):
    from .reduction import vertex_displacement_bound
    from .surface_union import _contact_faces_preserved, _relax_contacts, _separate_local_fans
    contacts = mm.findCloseVertices(mesh, 0.)
    audit['coincident_vertices'] = contacts.count()
    if not contacts.any():
        return mesh
    if contacts.count() > 8192:
        raise ValueError('Слишком много совпадающих вершин на стыках.')
    affected = mm.getIncidentFaces(mesh.topology, contacts)
    try:
        # Keep the established solution if it works. Even a one-ULP
        # difference at a contact can change the subsequent QEM order.
        candidate = _relax_contacts(mesh, mm, contacts, settings, audit, affected)
    except ValueError as exc:
        # The batch move failed. Start again on the untouched mesh, limit
        # movement by coordinate precision and let the site solver below
        # handle the remaining intersections together with their neighbours.
        check_deadline(deadline)
        box = mesh.computeBoundingBox()
        magnitude = max(abs(v) for v in (*box.min, *box.max))
        spacing = float(np.spacing(np.float32(magnitude)))
        step = min(.001*settings.quality_mm, 8*spacing)
        audit.update(batch_rejection=str(exc), retry_step_mm=step)
        relax = mm.MeshRelaxParams()
        relax.region, relax.iterations, relax.force = contacts, 1, .25
        relax.limitNearInitial, relax.maxInitialDist = True, step
        candidate = mm.Mesh(mesh)
        mm.relax(candidate, relax)
    # Moving just one of two incident fans can invert a thin triangle.
    # Roll back the entire contact and its newly intersecting neighbours.
    groups = {}
    for v in contacts:
        groups.setdefault(tuple(mesh.points[v]), []).append(v)
    rolled_back = audit['rolled_back_sites'] = []
    for _ in range(8):
        check_deadline(deadline)
        bad = mm.findSelfCollidingTrianglesBS(mm.MeshPart(candidate))
        for f in affected:
            old, new = mesh.dirDblArea(f), candidate.dirDblArea(f)
            if new.lengthSq() == 0 or (old.lengthSq() and mm.dot(old, new) <= 0):
                bad.autoResizeSet(f)
        if not bad.any():
            break
        sites = {tuple(mesh.points[v]) for v in mm.getIncidentVerts(mesh.topology, bad) & contacts}
        sites.intersection_update(groups)
        if not sites:
            # A zero-area triangle can only open after separating its
            # coincident fans. The local solver and final checks own it.
            break
        rolled_back.append(len(sites))
        for key in sites:
            for v in groups.pop(key, ()):
                candidate.points[v] = mesh.points[v]
        candidate.invalidateCaches()
    remaining = mm.findCloseVertices(candidate, 0.)
    audit['local_fan_vertices'] = remaining.count()
    if remaining.any():
        # Several independent contacts can all need one neighbouring
        # float. Bound the extra work on large sets instead of rejecting
        # every site just because the total exceeds the small-set limit.
        stop = min(deadline, time.monotonic()+3.) if remaining.count() > 64 else deadline
        candidate = _separate_local_fans(candidate, remaining, mm, settings.quality_mm, stop)
    if candidate is None or not _contact_faces_preserved(mesh, candidate, affected, mm):
        raise ValueError('Не удалось развести стенки с сохранением ориентации.')
    proof = audit['displacement'] = vertex_displacement_bound(mesh, candidate, settings.quality_mm*.01)
    if not proof['verified']:
        raise ValueError('Превышено смещение вершин на стыках.')
    return candidate


def recover(source, mm, settings, acceleration, folder, deadline, audit, *, points, faces):
    from meshlib import mrmeshnumpy as mn
    from .engine import DENSE_MESH_FACES, diagnostics, valid
    from .surface_recovery import check_occupancy, check_surface
    from .surface_union import _stl_connectivity
    from .transfer import indexable

    check_deadline(deadline)
    if len(faces) > DENSE_MESH_FACES or not source.topology.isClosed():
        raise ValueError('Для разделения стыков нужна замкнутая сборка в пределах бюджета.')
    q = settings.quality_mm
    points, faces = _cancel(points, faces, q, audit)
    points, faces = _split(points, faces, audit)
    reference = mn.meshFromFacesVerts(faces, points)
    reference.pack()
    if reference.topology.numValidFaces() != len(faces):
        raise ValueError('При разделении стыков потеряны грани.')
    mesh = _clean(reference, mm, settings, deadline, audit)
    candidate = _separate(mesh, mm, settings, deadline, audit)
    info = diagnostics(candidate, mm)
    if not valid(info) or not indexable(candidate, mm) or mm.findCloseVertices(candidate, 0.).any():
        raise ValueError('Не удалось восстановить корректную связность стыков.')
    # Original exterior vertices are checked once more by repair_assembly.
    # Compare face interiors to the actual exterior, excluding internal
    # sheets and cancelling pairs which bound no material.
    audit['reference'] = 'split_outer_hull'
    if not check_surface(reference, candidate, mm, q, acceleration, audit.setdefault('surface', {}), deadline):
        from .regions import improve
        candidate, info = improve(reference, candidate, info, mm, q, acceleration, deadline, audit,
                                  grid_seconds=.05*settings.union_max_seconds if settings.local_voxel_patch else 0.)
        # Failure to meet q is a measurement, not a topological rejection.
        # Independent occupancy and STL tests remain mandatory for review.
    if not check_occupancy(source, candidate, mm, q, audit.setdefault('occupancy', {}), deadline):
        raise ValueError('Изменилось заполнение внутреннего объёма.')
    sizes = sorted(r.count() for r in mm.MeshComponents.getAllComponents(mm.MeshPart(candidate)))
    with tempfile.TemporaryDirectory(prefix='hull-', dir=folder) as tmp:
        stable, audit['stl'] = _stl_connectivity(candidate, Path(tmp)/'check.stl', mm, info, sizes)
    if not stable:
        raise ValueError('Не сохранилась связность стыков при записи STL.')
    check_deadline(deadline)
    return candidate, info, reference
