"""Recover a shared back from mostly coplanar boundaries of an open relief."""
import numpy as np


def _dominant_plane(points, q):
    # A short damaged arc can tip a least-squares fit enough to hide the
    # supporting plane. Refit the inliers only. Never project the input rim.
    selected = points
    for _ in range(4):
        origin = selected.mean(axis=0)
        _, singular, axes = np.linalg.svd(selected-origin, full_matrices=False)
        normal = axes[-1]
        rounding = 8*np.finfo(np.float32).eps*max(1., np.abs(points).max(axis=0) @ np.abs(normal))
        if singular[1] <= rounding or rounding > .05*q:
            return None
        distances = np.abs((points-origin) @ normal)
        selected = points[distances <= max(rounding, np.quantile(distances, .8))]
    return origin, normal, rounding


def _area(rings, normal, origin):
    return float(sum(.5*np.cross(r.points-origin, np.roll(r.points, -1, axis=0)-origin).sum(axis=0) @ normal
                     for r in rings))


def _wall_axis(rings, points, q):
    """An uneven cut through an extrusion still has a common wall direction."""
    walls = np.concatenate([r.normals for r in rings])
    weights = np.concatenate([np.linalg.norm(r.points-np.roll(r.points, -1, axis=0), axis=1) for r in rings])
    values, axes = np.linalg.eigh((walls.T*weights) @ walls)
    if values[1] <= values[2]*1e-5 or values[0] > values[1]*1e-4:
        return None
    normal = axes[:, 0]
    if any(np.abs(r.normals @ normal).max() > .02 for r in rings):
        return None
    rounding = 8*np.finfo(np.float32).eps*max(1., np.abs(points).max(axis=0) @ np.abs(normal))
    if rounding <= .05*q:
        return points.mean(axis=0), normal, rounding


def _plane(rings, vertices, faces, q, points, fit, direction):
    origin, normal, rounding = fit
    height = (vertices-origin) @ normal
    rim = (points-origin) @ normal
    if rim.min()-height.min() > height.max()-rim.max():
        normal, height = -normal, -height
    depth = float(height.max()-height.min())
    error = float(abs((points-origin) @ normal).max())
    # Different levels, a deep undercut or a second opening on a different
    # side are not evidence for a common base. Test length, not vertex density.
    if depth <= 0:
        return None
    if direction == 'walls':
        rim_heights = (points-origin) @ normal
        if rim_heights.min()-height.min() > .02*depth or rim_heights.max() >= height.max()-rounding:
            return None
    else:
        if max(error, -height.min()) > .02*depth:
            return None
        for ring in rings:
            on = np.abs((ring.points-origin) @ normal) <= rounding
            lengths = np.linalg.norm(np.roll(ring.points, -1, axis=0)-ring.points, axis=1)
            if lengths[on & np.roll(on, -1)].sum() < .9*lengths.sum():
                return None
    areas = np.array([_area([r], normal, origin) for r in rings])
    area = float(abs(areas.sum()))
    if (area <= rounding**2 or np.any(abs(areas) <= rounding**2)
            or np.count_nonzero(areas*areas.sum() > 0) != 1):
        return None
    # Signed rim area subtracts bores. A side opening or folded sheet has
    # substantially more absolute projected area than this footprint.
    projected = 0.
    for start in range(0, len(faces), 65536):
        block = faces[start:start+65536]
        a, b, c = vertices[block[np.all(block >= 0, axis=1)]].transpose(1, 0, 2)
        projected += .5*float(np.abs(np.cross(b-a, c-a) @ normal).sum())
        if projected > 1.001*area:
            return None
    # The missing lid is new geometry. Place it just beyond the deepest
    # existing point, even when that point lies below the dominant rim plane.
    clearance = max(rounding*2, min(.05*q, .001*depth))
    if clearance > .01*depth:
        return None
    offset = max(0., -float(height.min())) + clearance
    return dict(normal=normal.tolist(), point_mm=origin.tolist(), rim_error_mm=error,
                recognition='relief_envelope', direction=direction, projected_area_mm2=area,
                back_offset_mm=float(offset), clearance_mm=float(clearance),
                relative_depth=float(offset/depth), rounding_mm=float(rounding))


def _separation(vertices, moving, fixed, boundary, normal, gap, limit):
    """Shortest in-plane move separating one rim point from a crossed face."""
    a, b, c = vertices[fixed]
    axis = np.cross(b-a, c-a)
    length = np.linalg.norm(axis)
    if not length:
        return
    axis /= length
    direction = axis-normal*(axis @ normal)
    scale = direction @ direction
    if scale < 1e-6:
        return
    signed = (vertices[moving]-a) @ axis
    for i, vertex in enumerate(moving):
        if vertex not in boundary or vertex in fixed:
            continue
        other = np.delete(signed, i)
        side = np.sign(other.sum())
        if not side or min(other*side) < -gap or max(other*side) <= gap or side*signed[i] > gap:
            continue
        delta = direction*((side*gap-signed[i])/scale)
        distance = np.linalg.norm(delta)
        if 0 < distance <= limit:
            yield distance, int(vertex), delta


def _untangle(part, rings, mm, plane, vertices, faces, q):
    """Resolve small rim folds transactionally, with the original triangulation."""
    colliding = mm.findSelfCollidingTrianglesBS(mm.MeshPart(part))
    if not 0 < colliding.count() <= 64:
        return part
    pairs = mm.findSelfCollidingTriangles(mm.MeshPart(part, colliding))
    boundary = {int(v) for r in rings for v in r.vertices}
    normal = np.asarray(plane['normal'])
    gap = max(.05*q, 8*np.finfo(np.float32).eps*max(1., np.abs(vertices).max()))
    limit = .25*q
    shifts = {}
    for pair in pairs:
        a, b = faces[[int(pair.aFace), int(pair.bFace)]]
        choices = [choice for i, j in ((a, b), (b, a))
                   for choice in _separation(vertices, i, j, boundary, normal, gap, limit)]
        if not choices:
            continue
        length, vertex, delta = min(choices, key=lambda x: (x[0], x[1]))
        if vertex not in shifts or length > shifts[vertex][0]:
            shifts[vertex] = length, delta
    # At the edge of an existing thin planar patch float32 rotations can
    # push the foot of a rising triangle through it. Lift just that foot,
    # leaving the patch and all actual rim vertices in place.
    rounding = plane['rounding_mm']
    height = (vertices-plane['point_mm']) @ normal
    lifts = set()
    for pair in pairs:
        a, b = faces[[int(pair.aFace), int(pair.bFace)]]
        if height[a].max() > height[b].max():
            a, b = b, a
        if abs(height[a]).max() <= rounding and height[b].max() > gap:
            lifts.update(int(v) for v in b if v not in boundary and abs(height[v]) <= rounding)
    for vertex in lifts:
        shifts[vertex] = 2*gap, normal*(2*gap)
    if not shifts:
        return part
    trial = mm.Mesh(part)
    maximum = 0.
    for vertex, (_, delta) in shifts.items():
        point = (vertices[vertex]+delta).astype(np.float32)
        maximum = max(maximum, float(np.linalg.norm(point-vertices[vertex])))
        trial.points[mm.VertId(vertex)] = mm.Vector3f(*point)
    trial.invalidateCaches()
    # The vertex bound also bounds every barycentric point of each original
    # triangle. A new collision elsewhere invalidates the entire trial.
    if maximum > limit or mm.findSelfCollidingTriangles(mm.MeshPart(trial), outCollidingPairs=None):
        return part
    # Long skinny contact triangles can lose their middle while both endpoints
    # still satisfy a vertex-only distance test. Preserve both sides of the seam.
    anchors = [list(trial.points[v]) for v in mm.getIncidentVerts(trial.topology, colliding)]
    plane.update(rim_repair={'intersecting_faces_before': colliding.count(), 'intersecting_faces_after': 0,
                             'protected_points_mm': anchors,
                             'lifted_vertices': len(lifts),
                             'moved_vertices': len(shifts), 'max_movement_mm': maximum, 'limit_mm': limit})
    return trial


def recover_envelope(part, rings, mm, q, *, independent):
    from meshlib import mrmeshnumpy as mn
    from .relief import _rims
    vertices = mn.getNumpyVerts(part).astype(float, copy=False)
    faces = mn.getNumpyFaces(part.topology)
    points = np.concatenate([r.points for r in rings])
    fit = _dominant_plane(points, q)
    plane = _plane(rings, vertices, faces, q, points, fit, 'rim') if fit else None
    # A bent cut inside another body may be an internal join. Leave those
    # to the solver that proves the entire temporary lid was buried.
    if plane is None and independent:
        fit = _wall_axis(rings, points, q)
        plane = _plane(rings, vertices, faces, q, points, fit, 'walls') if fit else None
    if plane is None:
        return part, rings, None
    candidate = _untangle(part, rings, mm, plane, vertices, faces, q)
    if candidate is not part:
        rings = _rims(candidate, mm, 65536)
        plane['projected_area_mm2'] = abs(_area(rings, np.array(plane['normal']), np.array(plane['point_mm'])))
    return candidate, rings, plane


def check_base(mesh, plane, mm):
    """Verify the lid after decimation using its signed area and boundary count."""
    from meshlib import mrmeshnumpy as mn
    normal = np.asarray(plane['normal'])
    points = mn.getNumpyVerts(mesh)
    faces = mn.getNumpyFaces(mesh.topology)
    heights = (points-plane['point_mm']) @ normal + plane['back_offset_mm']
    near = abs(heights) <= plane['rounding_mm']
    lid = faces[np.all(near[faces], axis=1) & np.all(faces >= 0, axis=1)]
    # For a connected polygon with h holes and no interior vertices, F=N+2h-2.
    expected = plane['boundary_edges'] + 2*plane['contours']-4
    if len(lid) != expected or mm.hasMultipleEdges(mesh.topology):
        return False
    a, b, c = points[lid].transpose(1, 0, 2)
    areas = .5*np.cross(b-a, c-a) @ normal
    return bool(np.all(areas*areas.sum() > 0)
                and np.isclose(abs(areas.sum()), plane['projected_area_mm2'], rtol=2e-5, atol=0.))
