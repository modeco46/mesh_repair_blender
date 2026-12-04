"""Recognize an open relief from its footprint and keep its front intact."""
import math

import numpy as np


def _back_points(points, origin, normal, gap):
    depth = (points-origin) @ normal + gap
    return (points-depth[:, None]*normal).astype(np.float32)


def back_clearance(part, rings, vertices, height, normal, cap_area, precision, q):
    """Return None for a folded projection, zero for a free back, or a small gap in mm."""
    from meshlib import mrmeshnumpy as mn
    faces = mn.getNumpyFaces(part.topology)
    near = height <= precision
    successor = np.full(len(height), -1, dtype=np.int32)
    for ring in rings:
        ids = np.fromiter(map(int, ring.vertices), dtype=np.int32, count=len(ring.vertices))
        successor[ids] = np.roll(ids, -1)
    touching = np.any(near & (successor < 0))
    # The hole runs with the source on the right. Its cap and the front have
    # opposite windings. Reversing an entire input also reverses both signs.
    front = -math.copysign(1., cap_area)*normal
    projected_area = 0.
    for start in range(0, len(faces), 65536):
        indices = faces[start:start+65536]
        tri = vertices[indices].astype(np.float64)
        a, b = tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0]
        twice_area = np.cross(a, b) @ front
        reverse = twice_area < 0
        if reverse.any():
            # Vertical walls may project to slivers after float32 rotation.
            uncertainty = 2*precision*(np.linalg.norm(a[reverse], axis=1) + np.linalg.norm(b[reverse], axis=1))
            if np.any(-twice_area[reverse] > uncertainty):
                return None
        projected_area += .5*float(np.abs(twice_area).sum())
        if not touching:
            # A front touching the proposed lid at an interior point, edge,
            # or flat corner triangle would make a zero-thickness contact.
            for i, j in ((0, 1), (1, 2), (2, 0)):
                u, v = indices[:, i], indices[:, j]
                if np.any(near[u] & near[v] & (successor[u] != v) & (successor[v] != u)):
                    touching = True
                    break
    # The signed rim area subtracts bores. An extra sheet or a substantial
    # fold adds absolute triangle area beyond that footprint.
    if not math.isclose(projected_area, abs(cap_area), rel_tol=2e-5, abs_tol=precision**2):
        return None
    if not touching:
        return 0.
    # Move only the new lid enough to separate it from the original front in
    # float32. Allow for both world position along the normal and model extent.
    rim = np.concatenate([r.points for r in rings])
    coord_scale = max(1., np.ptp(rim, axis=0).max(), np.abs(rim).max(axis=0) @ np.abs(normal))
    rounding = 4*np.finfo(np.float32).eps*coord_scale
    gap = max(0., -float(height.min())) + rounding
    if gap + precision + rounding > .1*q:
        return None
    origin = rim.mean(axis=0)
    bottom = _back_points(rim, origin, normal, gap)
    if ((bottom-origin) @ normal).max() >= height.min() or np.linalg.norm(rim-bottom, axis=1).max() > .1*q:
        return None
    return float(gap)


def append_rim_strip(mesh, old, points, mm):
    new = [mesh.addPoint(mm.Vector3f(*point)) for point in points]
    strip = []
    for i, vertex in enumerate(old):
        j = (i+1) % len(new)
        strip.extend((vertex, old[j], new[j], vertex, new[j], new[i]))
    added = mm.FaceBitSet()
    remaining = mm.std_vector_Id_VertTag(strip)
    mm.MeshBuilder.addTriangles(mesh.topology, remaining, added)
    if len(remaining) or added.count() != 2*len(old):
        raise ValueError('Не удалось соединить кромку с задней плоскостью.')
    return new


def extend_rims(part, rings, plane, triangles, mm):
    """Add only a perimeter strip. All original faces and vertices keep their indices."""
    candidate = mm.Mesh(part)
    normal = np.asarray(plane['normal'])
    origin = np.asarray(plane['point_mm'])
    by_source = {}
    for ring in rings:
        points = _back_points(ring.points, origin, normal, plane['back_offset_mm'])
        new = append_rim_strip(candidate, ring.vertices, points, mm)
        by_source.update(zip(map(int, ring.vertices), map(int, new)))
    if candidate.topology.findNumHoles() != len(rings):
        raise ValueError('Не удалось соединить кромку с задней плоскостью.')
    if triangles:
        triangles = [[by_source[v] for v in face] for face in triangles]
    plane['side_triangles_added'] = 2*len(by_source)
    return candidate, triangles
