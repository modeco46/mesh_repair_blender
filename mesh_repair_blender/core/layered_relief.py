"""Close overlapping relief layers along measured rims and verify exposed joins."""
import math

import numpy as np

from .height_field import _back_points, append_rim_strip


def _footprint_axes(normal):
    tangent = np.cross(normal, np.eye(3)[np.argmin(np.abs(normal))])
    tangent /= np.linalg.norm(tangent)
    return np.column_stack((tangent, np.cross(normal, tangent)))


def _contact_sites_in_rim(rim, plane, sites, q, mm):
    origin, normal = np.asarray(plane['point_mm']), np.asarray(plane['normal'])
    nearby = np.flatnonzero(np.abs((sites-origin) @ normal) <= .04*q)
    if not len(nearby):
        return set()
    axes = _footprint_axes(normal)
    xy = (rim.points-origin) @ axes
    edges = np.roll(xy, -1, axis=0)-xy
    squares = np.einsum('ij,ij->i', edges, edges)
    if squares.min() <= 0:
        return set()
    contour = [mm.Vector2f(*p) for p in xy]
    polyline = mm.Polyline2(mm.std_vector_Vector2_float(contour+contour[:1]))
    inside = set()
    for index, point in zip(nearby, (sites[nearby]-origin) @ axes):
        if mm.isPointInsidePolyline(polyline, mm.Vector2f(*point)):
            # Edge-only contact is insufficient evidence of overlapping lids.
            delta = point-xy
            t = np.einsum('ij,ij->i', delta, edges)/squares
            closest = delta-np.clip(t, 0, 1)[:, None]*edges
            if np.min(np.einsum('ij,ij->i', closest, closest)) > (.04*q)**2:
                inside.add(index)
    return inside


def separate_contact_backs(bodies, labels, sites, q, mm):
    """Stagger only new lids whose interiors coincide at an unresolved Boolean contact."""
    candidates = []
    result = list(bodies)
    for i, (_, rings, plane) in enumerate(bodies):
        if len(rings) == 1 and plane and plane['recognition'] == 'extrusion_walls' and plane['rim_error_mm'] <= .01*q:
            sites_in_rim = _contact_sites_in_rim(rings[0], plane, sites, q, mm)
            if sites_in_rim:
                candidates.append((i, plane, rings[0], sites_in_rim))
    candidates.sort(key=lambda item: (-item[1]['projected_area_mm2'], tuple(item[1]['point_mm'])))
    levels = {}
    for i, plane, rim, inside in candidates:
        normal, origin = np.asarray(plane['normal']), np.asarray(plane['point_mm'])
        neighbors = [levels[j] for j, other, other_rim, contacts in candidates
                     if j in levels and labels[i] == labels[j] and inside & contacts
                     and np.dot(normal, other['normal']) > math.cos(math.radians(1))
                     and np.max(np.abs((other_rim.points-origin) @ normal)) <= .04*q
                     and np.max(np.abs((rim.points-other['point_mm']) @ other['normal'])) <= .04*q]
        levels[i] = 0
        if not neighbors:
            continue
        level = 1+max(neighbors)
        offset = .08*q*level/(level+1)
        new = _back_points(rim.points, origin, normal, offset)
        distance = float(np.linalg.norm(new-rim.points, axis=1).max())
        if 0 < distance <= .1*q and np.max((new-origin) @ normal) < -plane['rim_error_mm']:
            result[i] = (*bodies[i][:2], dict(plane, back_offset_mm=offset, contact_lid_displacement_mm=distance))
            levels[i] = level
    return result if any(levels.values()) else None


def shared_back_planes(bodies, labels, tolerance):
    """Require independent outlines in the same spatial group to corroborate a back."""
    result = {}
    for group in np.unique(labels):
        members = (bodies[i] for i in np.flatnonzero(labels == group))
        anchors = [(plane, rings) for _, rings, plane in members if plane]
        anchors.sort(key=lambda a: (a[0]['recognition'] == 'near_planar_walls', -a[0]['projected_area_mm2']))
        for plane, _ in anchors:
            normal = np.asarray(plane['normal'])
            origin = np.asarray(plane['point_mm'])
            if any(other is not plane and np.dot(normal, other['normal']) > math.cos(math.radians(1))
                   and all(np.max(np.abs((r.points-origin) @ normal)) <= .25*tolerance for r in rings)
                   for other, rings in anchors):
                result[group] = plane
                break
    return result


def projected_cap(part, normal, mm):
    """Triangulate one simple footprint in 2D, then restore ALL its original rim coordinates."""
    from meshlib import mrmeshnumpy as mn
    edge, = part.topology.findHoleRepresentiveEdges()
    ids = [part.topology.org(e) for e in mm.trackRightBoundaryLoop(part.topology, edge)]
    points = np.array([list(part.points[v]) for v in ids])
    xy = (points-points.mean(axis=0)) @ _footprint_axes(normal)
    candidate = mm.Mesh(part)
    for vertex, p in zip(ids, xy):
        candidate.points[vertex] = mm.Vector3f(*p, 0.)
    candidate.invalidateCaches()
    mm.fillContours2D(candidate, mm.std_vector_Id_EdgeTag([edge]))
    for vertex in ids:
        candidate.points[vertex] = part.points[vertex]
    candidate.invalidateCaches()
    patch = candidate.topology.getValidFaces() - part.topology.getValidFaces()
    if (patch.count() != len(ids)-2 or candidate.topology.numValidVerts() != part.topology.numValidVerts()
            or not candidate.topology.isClosed() or not candidate.topology.checkValidity()):
        raise ValueError('Проекция кромки не образует простую замкнутую заплатку.')
    facets = np.fromiter(map(int, patch), dtype=np.int32, count=patch.count())
    triangles = mn.getNumpyVerts(candidate)[mn.getNumpyFaces(candidate.topology)[facets]].astype(float)
    areas = np.cross(triangles[:, 1]-triangles[:, 0], triangles[:, 2]-triangles[:, 0]) @ normal
    area = xy[:, 0] @ np.roll(xy[:, 1], -1) - xy[:, 1] @ np.roll(xy[:, 0], -1)
    if np.any(areas*np.sign(area) <= 0) or not math.isclose(abs(area), np.abs(areas).sum(), rel_tol=2e-5):
        raise ValueError('Проекция заплатки сложилась или перекрыла часть контура дважды.')
    return candidate, patch


def _overlap_rim(points, normal, heights, inset, tolerance):
    # Offset toward the neighbouring material along the outward bisector of the
    # two footprint edges. Reversing the rim reverses winding and tangents together.
    edges = np.roll(points, -1, axis=0)-points
    edges -= (edges @ normal)[:, None]*normal
    lengths = np.linalg.norm(edges, axis=1)
    if not np.all(lengths > 0):
        raise ValueError('Кромка складывается в точку в проекции на основание.')
    edges /= lengths[:, None]
    centered = points-points.mean(axis=0)
    winding = np.sign(np.cross(centered, np.roll(centered, -1, axis=0)).sum(axis=0) @ normal)
    outward = winding*np.cross(edges+np.roll(edges, 1, axis=0), normal)
    outward /= np.maximum(np.linalg.norm(outward, axis=1)[:, None], np.finfo(float).eps)
    offset = np.minimum(tolerance/math.sqrt(2), .25*np.minimum(lengths, np.roll(lengths, 1)))
    depth = np.minimum(.25*tolerance, .5*(heights-inset))
    overlap = (points + offset[:, None]*outward-depth[:, None]*normal).astype(np.float32)
    displacement = float(np.linalg.norm(overlap-points, axis=1).max())
    if displacement > tolerance:
        raise ValueError('Перекрытие кромки после округления превышает допуск.')
    return overlap, displacement


def close_layer(part, ring, support, tolerance, mm):
    """Keep a supported rim fixed. Otherwise extend into a confirmed receiving layer."""
    from meshlib import mrmeshnumpy as mn
    normal = np.asarray(support['normal'])
    origin = np.asarray(support['point_mm'])
    heights = (ring.points-origin) @ normal
    lengths = np.linalg.norm(np.roll(ring.points, -1, axis=0)-ring.points, axis=1)
    adjacent = (mn.getNumpyVerts(part)[ring.adjacent_vertices]-origin) @ normal
    upright = np.abs(ring.normals @ normal) <= math.sin(math.radians(15))
    rising = adjacent >= np.minimum(heights, np.roll(heights, -1))
    if lengths[upright & rising].sum() >= .9*lengths.sum():
        try:
            candidate, patch = projected_cap(part, normal, mm)
            # Existing intersections of the source faces belong to the exact
            # union. A cap which cuts its own front needs a different construction.
            hits = mm.findSelfCollidingTrianglesBS(mm.MeshPart(candidate))
            if not (hits & patch).any():
                return candidate, patch, 'fixed_3d_rim', {'source_intersecting_faces': hits.count()}
        except (ValueError, RuntimeError):
            pass

    inset = .2*tolerance
    if heights.min() <= inset:
        raise ValueError('Вспомогательное основание пересекло бы исходную кромку.')
    # Keep every source vertex; the strip and its lid are only construction
    # faces. Their surviving fragments must be certified against the input STL.
    overlap, displacement = _overlap_rim(ring.points, normal, heights, inset, tolerance)
    bottom = (overlap-(((overlap-origin) @ normal)-inset)[:, None]*normal).astype(np.float32)
    if np.max(np.abs((bottom-origin) @ normal)) > tolerance:
        raise ValueError('Точности координат недостаточно для соединения с общей плоскостью.')
    extended = mm.Mesh(part)
    middle = append_rim_strip(extended, ring.vertices, overlap, mm)
    append_rim_strip(extended, middle, bottom, mm)
    candidate, _ = projected_cap(extended, normal, mm)
    patch = candidate.topology.getValidFaces() - part.topology.getValidFaces()
    return candidate, patch, 'join_to_supported_back', {'back_inset_mm': inset, 'overlap_mm': displacement}


def check_exposed_join(triangles, source, tolerance, acceleration, mm, *, progress=lambda _: None):
    from meshlib import mrmeshnumpy as mn
    from .reduction import verify_surface_bound
    if not len(triangles):
        return {'verified': True, 'exposed_triangles': 0, 'upper_bound_mm': 0.}
    vertices = triangles.reshape(-1, 3)
    faces = np.arange(len(vertices), dtype=np.int32).reshape(-1, 3)
    patch = mn.meshFromFacesVerts(faces, vertices)
    if patch.topology.numValidFaces() != len(triangles):
        raise ValueError('Не удалось проверить все наружные части вспомогательной заплатки.')
    proof = verify_surface_bound(patch, mm.Mesh(source), tolerance, acceleration=acceleration,
                                 max_checks=150_000, one_way=True, progress=progress)
    proof.update(reference='original_surface_before_capping', exposed_triangles=len(triangles))
    return proof
