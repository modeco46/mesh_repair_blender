"""Bounded repairs for the few contacts left by rounding an exact Boolean."""
import subprocess
import time

import numpy as np


def _replace_patch(mesh, region, triangles, mm):
    # Stitch only the original boundary. A solver that cut or welded this
    # boundary cannot be spliced into the untouched global mesh.
    candidate = mm.Mesh(mesh)
    candidate.topology.deleteFaces(region)
    candidate.invalidateCaches()
    boundary = {}
    for loop in mm.findRightBoundary(candidate.topology):
        for edge in loop:
            v = candidate.topology.org(edge)
            key = tuple(candidate.points[v])
            if key in boundary and boundary[key] != v:
                raise ValueError('Неоднозначные вершины на границе локального Boolean.')
            boundary[key] = v
    if not boundary or not len(triangles):
        raise ValueError('У локального Boolean нет пригодной границы.')
    points, inverse = np.unique(triangles.reshape(-1, 3), axis=0, return_inverse=True)
    faces = inverse.reshape(-1, 3)
    edges = np.sort(np.vstack((faces[:, :2], faces[:, 1:], faces[:, [2, 0]])), axis=1)
    edges, incidence = np.unique(edges, axis=0, return_counts=True)
    actual = {frozenset((tuple(points[a]), tuple(points[b]))) for a, b in edges[incidence == 1]}
    expected = {frozenset((tuple(candidate.orgPnt(e)), tuple(candidate.destPnt(e))))
                for loop in mm.findRightBoundary(candidate.topology) for e in loop}
    if np.any(incidence > 2) or actual != expected:
        raise ValueError('Локальный Boolean изменил контур заплатки.')
    vertices = [boundary[tuple(p)] if tuple(p) in boundary else candidate.addPoint(mm.Vector3f(*p)) for p in points]
    indices = mm.std_vector_Id_VertTag([vertices[i] for i in faces.ravel()])
    added = mm.FaceBitSet()
    mm.MeshBuilder.addTriangles(candidate.topology, indices, added)
    candidate.invalidateCaches()
    if len(indices) or added.count() != len(faces):
        raise ValueError('Не удалось соединить локальный Boolean с исходной сеткой.')
    return candidate


def closed_patch(mesh, region, mm):
    local = mesh.cloneRegion(region)
    original = mm.FaceBitSet(local.topology.getValidFaces())
    edges = list(local.topology.findHoleRepresentiveEdges())
    if not 0 < len(edges) <= 16:
        raise ValueError('Слишком много границ локального Boolean.')
    for edge in edges:
        rim = np.array([list(local.orgPnt(e)) for e in mm.trackRightBoundaryLoop(local.topology, edge)])
        center = rim.mean(axis=0)
        centered = rim-center
        normal = np.cross(centered, np.roll(centered, -1, axis=0)).sum(axis=0)
        length = np.linalg.norm(normal)
        if not length:
            raise ValueError('Локальная область не ограничивает объём.')
        apex = mm.fillHoleTrivially(local, edge)
        local.points[apex] = mm.Vector3f(*(center+normal/length*np.linalg.norm(np.ptp(rim, axis=0))))
    local.invalidateCaches()
    if not local.topology.isClosed() or any(local.volume(r) <= 0 for r in mm.MeshComponents.getAllComponents(mm.MeshPart(local))):
        raise ValueError('Локальная область не образует замкнутое тело.')
    return local, original


def exact_patch(mesh, region, mm, folder, deadline):
    from .surface_union import _arrangement
    local, original = closed_patch(mesh, region, mm)
    # Provenance discards every temporary lid before the splice.
    _, triangles = _arrangement(local, 'union', mm, folder, deadline, trace_faces=original)
    return _replace_patch(mesh, region, triangles, mm)


def repair_boolean_residual(reference, current, info, mm, q, acceleration, folder, deadline):
    from .engine import same_closed_surface_topology, topology_info, valid
    from .reduction import verify_local_surface_bound
    audit = {'accepted': False, 'attempts': []}
    if not 0 < info['self_intersecting_faces'] <= 64 or info['triangles'] > 1_000_000:
        return current, info, audit
    deadline = min(deadline, time.monotonic()+4.)
    hits = mm.findSelfCollidingTrianglesBS(mm.MeshPart(current))
    region = mm.FaceBitSet(hits)
    mm.expand(current.topology, region, 1)
    if region.count() > 2048:
        return current, info, audit

    def check(candidate, method):
        if method == 'bounded_vertex_shift':
            # Cheap rejection only. Even a clean local copy must pass the
            # full check below, including contacts outside the old seam.
            from .collisions import region_collisions
            local = region_collisions(candidate, region, mm)
            if local is not None and local.any():
                return None
        if not candidate.topology.isClosed() or not candidate.topology.checkValidity():
            return None
        if mm.findSelfCollidingTriangles(mm.MeshPart(candidate), outCollidingPairs=None):
            return None
        after = dict(topology_info(candidate, mm), self_intersecting_faces=0)
        if not valid(after) or not same_closed_surface_topology(info, after):
            return None
        proof = verify_local_surface_bound(reference, candidate, q, acceleration=acceleration)
        if proof['verified']:
            audit.update(method=method, accepted=True, verification=proof)
            return candidate, after, audit
        return None

    try:
        if time.monotonic() >= deadline:
            return current, info, audit
        audit['attempts'].append('refill_one_ring')
        trial = mm.Mesh(current)
        trial.topology.deleteFaces(region)
        trial.invalidateCaches()
        rims = list(trial.topology.findHoleRepresentiveEdges())
        if 0 < len(rims) <= 16:
            for edge in rims:
                params = mm.FillHoleParams()
                params.metric = mm.getUniversalMetric(trial)
                mm.fillHole(trial, edge, params)
            result = check(trial, 'refill_one_ring')
            if result:
                return result

        audit['attempts'].append('bounded_vertex_shift')
        vertices = mm.getIncidentVerts(current.topology, hits)
        trial = mm.Mesh(current)
        shift_deadline = min(deadline, time.monotonic()+1.)
        for v in list(vertices)[:12]:
            if time.monotonic() >= shift_deadline:
                break
            p, normal = current.points[v], current.normal(v)
            for fraction in (.025, -.025, .095, -.095):
                if time.monotonic() >= shift_deadline:
                    break
                position = p+normal*(fraction*q)
                if (position-p).length() > .1*q:
                    continue
                trial.points[v] = position
                trial.invalidateCaches()
                result = check(trial, 'bounded_vertex_shift')
                if result:
                    return result
            trial.points[v] = p
        if time.monotonic() < deadline:
            audit['attempts'].append('exact_local_boolean')
            trial = exact_patch(current, region, mm, folder, deadline)
            result = check(trial, 'exact_local_boolean')
            if result:
                return result
    except (RuntimeError, ValueError, MemoryError, TimeoutError, subprocess.TimeoutExpired) as exc:
        audit['reason'] = str(exc)
    return current, info, audit
