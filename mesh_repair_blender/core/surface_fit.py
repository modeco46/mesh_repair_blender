"""Fit small deviations of an already closed Boolean surface without changing connectivity."""
import math

import numpy as np

from .adaptive import check_deadline


MAX_SAMPLES = 64
MAX_MOVED = 2048


def remove_fins(mesh, info, mm, q, audit):
    """Remove pairs of opposite triangles attached to a solid along one edge.

    A halfedge mesh can be closed yet have two different edges between the
    same vertices. Blender merges those edges, leaving a non-manifold fan.
    Only discard a zero-volume fin when its tip is within q of its base.
    """
    from meshlib import mrmeshnumpy as mn
    from .engine import diagnostics, same_closed_surface_topology, valid
    tips = mm.findInnerVertsOfDegree(mesh.topology, 2)
    if not 0 < tips.count() <= MAX_MOVED:
        return mesh, info
    packed = mm.Mesh(mesh)
    packed.pack()
    topo = packed.topology
    v, f = mn.getNumpyVerts(packed), mn.getNumpyFaces(topo)
    keep = np.ones(len(f), dtype=bool)
    deviation = 0.
    for tip in mm.findInnerVertsOfDegree(topo, 2):
        e = topo.edgeWithOrg(tip)
        i, j = int(topo.left(e)), int(topo.right(e))
        if i == j or i < 0 or j < 0 or not keep[i] or not keep[j]:
            continue
        if not np.array_equal(np.sort(f[i]), np.sort(f[j])):
            continue
        a, b = f[i][f[i] != int(tip)]
        edge, delta = v[b]-v[a], v[int(tip)]-v[a]
        ratio = np.clip((delta @ edge)/max(float(edge @ edge), 1e-30), 0., 1.)
        distance = float(np.linalg.norm(delta-ratio*edge))
        if distance <= q:
            keep[i] = keep[j] = False
            deviation = max(deviation, distance)
    if keep.all() or not keep.any():
        return mesh, info
    trial = mn.meshFromFacesVerts(f[keep], v)
    trial.pack()
    after = diagnostics(trial, mm)
    if (not valid(after) or not same_closed_surface_topology(info, after)
            or after['triangles'] != int(keep.sum()) or mm.hasMultipleEdges(trial.topology)
            or not math.isclose(info['signed_volume_mm3'], after['signed_volume_mm3'],
                                rel_tol=1e-7, abs_tol=1e-12)):
        return mesh, info
    audit['removed_fins'] = {'triangles': int((~keep).sum()), 'max_distance_mm': deviation}
    return trial, after


def vertex_outliers(source, target, mm, q, acceleration, deadline, defects, exterior):
    from .local_tolerance import projected_excesses
    from .deviation import inside_flags
    points = set()
    for _, xyz, distances in projected_excesses(source, target, mm, q, acceleration):
        check_deadline(deadline)
        if exterior:
            keep = ~inside_flags(xyz, distances, target, mm, q)
            xyz, distances = xyz[keep], distances[keep]
        if len(xyz) > MAX_SAMPLES or np.any(distances > 2*q):
            return
        points.update(map(tuple, xyz))
        if len(points) > MAX_SAMPLES:
            return
    defects.extend((p, exterior) for p in sorted(points))


def _seed_groups(source, mesh, defects, mm, q):
    """A displacement acts on the entire supporting triangle, including thin slivers."""
    groups = []
    for point, exterior in defects:
        hit = mesh.projectPoint(mm.Vector3f(*point)).proj
        if not hit.face.valid():
            raise ValueError('Нет проекции на исправленную поверхность.')
        target = point if exterior else list(source.projectPoint(mm.Vector3f(*point)).proj.point)
        offset = np.asarray(target) - list(hit.point)
        d = np.linalg.norm(offset)
        if d <= q:
            continue
        # Leave a small margin for single precision. A near-limit defect
        # must never require a translation larger than the requested step.
        move = offset * (min(q, d-.94*q)/d)
        ids = {int(v) for v in mesh.topology.getTriVerts(hit.face)}
        groups.append((ids, move))
    return groups


def _merge(groups):
    # Any shared vertex must have one displacement. Give precedence to the
    # worst sample and verify every constraint again on the whole surface.
    merged = []
    for region, move in groups:
        rest = []
        for other, delta in merged:
            if other.isdisjoint(region):
                rest.append((other, delta))
            else:
                region |= other
                if np.dot(delta, delta) > np.dot(move, move):
                    move = delta
        merged = rest + [(region, move)]
    return merged


def _translate(mesh, groups, mm):
    trial = mm.Mesh(mesh)
    moved = mm.VertBitSet()
    for region, move in groups:
        displacement = mm.Vector3f(*move)
        for index in region:
            v = mm.VertId(index)
            moved.autoResizeSet(v)
            trial.points[v] = mesh.points[v] + displacement
    trial.invalidateCaches()
    return trial, moved


def _fit(source, mesh, defects, mm, q, deadline, audit):
    """Grow the translated patch only through contacts and inverted triangles.

    Always restart from the last verified topology. A trial with a new contact
    cannot become a reference for the next move.
    """
    from .engine import topology_info, valid
    from meshlib import mrmeshnumpy as mn
    groups = _seed_groups(source, mesh, defects, mm, q)
    if not groups:
        raise ValueError('Нет локального смещения в пределах допуска.')
    previous = 0
    xyz = mn.getNumpyVerts(mesh)
    for iteration in range(16):
        check_deadline(deadline)
        groups = _merge(groups)
        count = sum(len(region) for region, _ in groups)
        if count <= previous or count > MAX_MOVED:
            break
        previous = count
        trial, moved = _translate(mesh, groups, mm)
        affected = mm.getIncidentFaces(mesh.topology, moved)
        if affected.count() > 16384:
            break
        from .collisions import moved_face_conflicts
        conflicts = moved_face_conflicts(mesh, trial, affected, mm)
        if conflicts is None:
            conflicts = mm.findSelfCollidingTrianglesBS(mm.MeshPart(trial))
        else:
            audit['local_rejections'] = audit.get('local_rejections', 0) + 1
        for f in affected:
            old, new = mesh.dirDblArea(f), trial.dirDblArea(f)
            if (old.lengthSq() > 0 and mm.dot(old, new) <= 0) or (old.lengthSq() == 0 and new.lengthSq() == 0):
                conflicts.autoResizeSet(f)
        audit.update(moved_vertices=count, rounds=iteration+1, conflicts=conflicts.count())
        if not conflicts.any():
            info = dict(topology_info(trial, mm), self_intersecting_faces=0)
            if valid(info):
                return trial, info
            break
        if conflicts.count() > MAX_MOVED:
            break
        # A collision can also involve a different fan across a thin wall.
        # Move both sides together. Distance only selects a trial, never acceptance.
        for f in conflicts:
            vs = {int(v) for v in mesh.topology.getTriVerts(f)}
            neighbour = next((r for r, _ in groups if not r.isdisjoint(vs)), None)
            if neighbour is None:
                tri = xyz[list(vs)]
                neighbour = min((r for r, _ in groups),
                                key=lambda r: np.sum((xyz[list(r), None]-tri)**2, axis=2).min())
            neighbour.update(vs)
    raise ValueError('Не удалось устранить локальное отклонение без новых пересечений.')


def verify_and_fit(source, result, info, mm, q, acceleration, tracker, deadline, audit, *, retain=False, local_grid=False):
    """Recheck every vertex, edge and face after a bounded local correction."""
    from .surface_recovery import check_surface
    result, info = remove_fins(result, info, mm, q, audit)
    original = result
    best = None
    for attempt in range(3):
        surface = audit['surface'] = {}
        defects = []
        if check_surface(source, result, mm, q, acceleration, surface, deadline, defects=defects):
            if 'local_fit' in audit:
                audit['local_fit']['accepted'] = True
            return result, info
        key = surface['max_mm'], surface['over_count']
        audit.setdefault('fit_candidates', []).append(dict(attempt=attempt, max_mm=key[0], over_count=key[1]))
        if best is None or key < best[0]:
            best = key, result, info, surface
        else:
            break
        if not defects or attempt == 2:
            break
        tracker.update(61, 'Локальная правка отклонений')
        fit = audit.setdefault('local_fit', {'accepted': False, 'attempts': []})
        detail = {'before': surface, 'samples': len(defects),
                  'points_mm': [list(map(float, p)) for p, _ in defects]}
        fit['attempts'].append(detail)
        try:
            proposed, updated = _fit(source, result, defects, mm, q, deadline, detail)
        except ValueError as exc:
            detail['reason'] = str(exc)
            break
        from .reduction import vertex_displacement_bound
        proof = vertex_displacement_bound(original, proposed, q)
        detail['max_displacement_mm'] = proof.get('max_vertex_displacement_mm')
        if not proof['verified'] or not math.isfinite(updated['signed_volume_mm3']):
            break
        result, info = proposed, updated
        tracker.update(62, 'Повторная проверка всей поверхности')
    from .regions import improve
    _, result, info, audit['surface'] = best
    result, info = improve(source, result, info, mm, q, acceleration, deadline, audit, grid_seconds=int(local_grid))
    if audit['surface']['accepted'] or retain:
        return result, info
    raise ValueError('Отклонение поверхности на стыках превышает допуск.')
