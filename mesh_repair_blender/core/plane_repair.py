"""Opt-in closure of a layered relief along its common viewing direction.

This is a directional reconstruction. It deliberately fills undercuts, so an
ordinary surface repair must never run it implicitly or use it for strict mode.
"""
import math
import time

import numpy as np

from .relief_grid import TILE, build_solid
from .transfer import indexable


MAX_RAYS = 64_000_000
RAY_BATCH = 131072
PITCH = .85


def _basis(normal):
    tangent = np.eye(3)[np.argmin(abs(normal))]
    tangent -= normal*np.dot(tangent, normal)
    tangent /= np.linalg.norm(tangent)
    return np.column_stack((tangent, np.cross(normal, tangent), normal))


def proposal(mesh, mm):
    """Offer only a shallow open surface with a large, consistently directed aperture."""
    from meshlib import mrmeshnumpy as mn
    if mesh.topology.isClosed() or mesh.topology.findLeftBdEdges().count() > 131072:
        return None
    edges = mesh.topology.findHoleRepresentiveEdges()
    if not 0 < len(edges) <= 2048:
        return None
    vertices = mn.getNumpyVerts(mesh)
    vectors, centers, lengths, warps = [], [], [], []
    for edge in edges:
        loop = mm.trackRightBoundaryLoop(mesh.topology, edge)
        indices = np.fromiter((int(mesh.topology.org(e)) for e in loop), dtype=np.int32, count=len(loop))
        points = vertices[indices]
        center = points.mean(axis=0)
        p = points-center
        vector = .5*np.cross(np.roll(p, -1, axis=0), p).sum(axis=0)
        norm = np.linalg.norm(vector)
        if not norm:
            continue
        centers.append(center)
        vectors.append(vector)
        lengths.append(len(points))
        warps.append(float(np.ptp(p @ (vector/norm))))
    if not vectors:
        return None
    weights = np.linalg.norm(vectors, axis=1)
    # Inner loops have opposite winding, as can a complete inverted layer.
    # Estimate the axis before deciding which side faces the viewer.
    vectors = np.asarray(vectors)
    axis = np.linalg.eigh(vectors.T @ (vectors/weights[:, None]))[1][:, -1]
    projected = vectors @ axis
    if abs(projected).sum() < .85*weights.sum():
        return None
    area = max(abs(projected.sum()), abs(projected).max())
    # Compare an area-weighted opening normal with the thickness direction.
    # Prefer a principal world axis only when it actually makes the part thinner.
    sample = vertices[::max(1, len(vertices)//65536)]
    short = np.linalg.eigh(np.cov(sample.T))[1][:, 0]
    options = [axis, short, np.eye(3)[np.argmax(abs(axis))]]
    normal = min((v for v in options if abs(v @ axis) > .95), key=lambda v: np.ptp(sample @ v))
    span = np.ptp(vertices @ _basis(normal), axis=0)
    if (span[2] <= 0 or span[2] > .35*min(span[:2]) or area < .12*span[0]*span[1]):
        return None
    # Correct reversed winding from the side carrying material. Reject a
    # two-sided part when the rims give no evidence for which side is open.
    offset = float((vertices.mean(axis=0)-np.average(centers, axis=0, weights=weights)) @ normal)
    if abs(offset) < .04*span[2]:
        return None
    if offset < 0:
        normal = -normal
    return dict(normal=normal.tolist(), span_mm=span.tolist(), opening_area_mm2=float(area),
                minimum_quality_mm=min_quality(span),
                contours=len(edges), longest_contour=max(lengths),
                warped_contours=int(np.count_nonzero(np.asarray(warps) > .01*span[2])))


def offer(mesh, mm, settings):
    if settings.strict_tolerance or settings.request_voxel_fallback:
        return None
    try:
        profile = proposal(mesh, mm)
        return profile if profile and profile['minimum_quality_mm'] <= .5 else None
    except (ValueError, RuntimeError, MemoryError, np.linalg.LinAlgError):
        return None


def _shape(span, q):
    return tuple(math.ceil((float(d)/(PITCH*q)+4)/TILE)*TILE+1 for d in span[1::-1])


def min_quality(span):
    """Smallest 0.001 mm UI increment fitting the ray budget, never applied automatically."""
    lo, hi = 0, 501
    while hi-lo > 1:
        mid = (hi+lo)//2
        if math.prod(_shape(span, float(np.float32(mid*.001)))) <= MAX_RAYS:
            hi = mid
        else:
            lo = mid
    return hi*.001


def _inspect_gaps(z, origin, step, q, batch, audit):
    """Resolve enclosed one-sample gaps, without bridging an exterior slit.

    A real bore can be smaller than two pixels. Retain it if a second set
    of rays confirms an empty disk of diameter q. Never touch a wide gap.
    """
    from scipy import ndimage
    empty = ~np.isfinite(z)
    labels, count = ndimage.label(empty, structure=np.ones((3, 3), dtype=bool))
    if count <= 1:
        return
    # Padding guarantees a single exterior component. Keep all regions
    # containing at least one complete empty cell, no matter their area.
    keep = np.zeros(count+1, dtype=bool)
    keep[0] = keep[labels[0, 0]] = True
    wide = empty[:-1, :-1] & empty[:-1, 1:] & empty[1:, :-1] & empty[1:, 1:]
    keep[labels[:-1, :-1][wide]] = True
    rows, cols = np.nonzero(~keep[labels])
    if not len(rows) or len(rows) > RAY_BATCH:
        return
    centers = origin+step*np.column_stack((cols, rows))
    angles = np.arange(8)*math.pi/4
    probes = centers[:, None, :]+.5*q*np.column_stack((np.cos(angles), np.sin(angles)))
    samples = batch(probes.reshape(-1, 2)).reshape(-1, 8)
    ids = labels[rows, cols]
    keep[ids[~np.isfinite(samples).any(axis=1)]] = True
    fill = ~keep[ids]
    if np.any(fill):
        # Fill at the lowest observed surface, so a closing seam cannot
        # drag the taller layer over the lower one.
        z[rows[fill], cols[fill]] = np.nanmin(samples[fill], axis=1)
        audit['substep_gaps_closed'] = len(np.unique(ids[fill]))


def _protect_points(z, origin, step, q, points):
    """Raise the nearest node only for peaks without a nearby supporting ray."""
    support = np.zeros(len(points), dtype=bool)
    coords = (points[:, :2]-origin)/step
    ix, iy = np.floor(coords).astype(np.int32).T
    for i in (ix, ix+1):
        for j in (iy, iy+1):
            near = (coords[:, 0]-i)**2+(coords[:, 1]-j)**2 <= 1.
            support |= near & (z[j, i] >= points[:, 2]-.1*q)
    x, y = np.rint(coords[~support]).astype(np.int32).T
    np.fmax.at(z, (y, x), points[~support, 2])
    return len(x)


def _protect_rims(topology, vertices, z, origin, step, q, audit):
    """Sample open edges between vertices. A steep rim can fall between rays
    even when both of its endpoints are supported. Bound work independently
    of the number of interior faces and process long contours in batches.
    """
    edges = topology.findLeftBdEdges()
    pairs = np.fromiter((int(v) for e in edges for v in (topology.org(e), topology.dest(e))),
                        dtype=np.int32, count=2*edges.count()).reshape(-1, 2)
    start, end = vertices[pairs.T]
    delta = end-start
    lengths = np.linalg.norm(delta[:, :2], axis=1)
    stride = max(.5*step, lengths.sum()/(16*RAY_BATCH))
    counts = np.maximum(0, np.ceil(lengths/stride).astype(np.int64)-1)
    offsets = np.cumsum(counts)
    total = int(counts.sum())
    protected = 0
    for i in range(0, total, RAY_BATCH):
        index = np.arange(i, min(i+RAY_BATCH, total))
        edge = np.searchsorted(offsets, index, side='right')
        fraction = 1.-(offsets[edge]-index)/(counts[edge]+1)
        points = start[edge]+fraction[:, None]*delta[edge]
        protected += _protect_points(z, origin, step, q, points)
    audit.update(rim_samples=total, protected_rim_samples=protected)


def _project(mesh, mm, frame, vertices, step, shape, q, tracker, audit):
    from meshlib import mrmeshnumpy as mn
    surface = mm.MeshPart(mesh)
    normal = frame[:, 2]
    bottom, top = vertices[:, 2].min(), vertices[:, 2].max()
    rounding = 8*np.finfo(np.float32).eps*max(1., float(abs(vertices).max()))
    gap = max(rounding, .025*q)
    if gap > .1*q:
        raise ValueError('Недостаточна точность координат. Переместите рельеф ближе к началу сцены.')
    origin = vertices[:, :2].min(axis=0)-2*step
    start = top+max(1., top-bottom)
    points = mm.std_vector_Vector3_float()
    result = mm.MultiRayMeshIntersectResult()
    result.isectPts = points
    direction = -normal.astype(np.float32)

    def cast(xy):
        xyz = np.ascontiguousarray(xy @ frame[:, :2].T+start*normal, dtype=np.float32)
        directions = np.broadcast_to(direction, xyz.shape).copy()
        mm.multiRayMeshIntersect(surface, mn.fromNumpyArray(xyz), mn.fromNumpyArray(directions), result)
        height = mn.toNumpyArray(points) @ normal  # NaN for empty space
        # A ray grazing a nearly parallel wall can give a finite intersection
        # outside the entire source. Reject it on every pass, including the
        # contour search after the base has already been chosen.
        invalid = (height < bottom-rounding) | (height > top+rounding)
        if invalid.any():
            audit['out_of_bounds_hits'] = audit.get('out_of_bounds_hits', 0)+int(invalid.sum())
            height[invalid] = np.nan
        return np.clip(height, bottom, top, out=height)

    def batch(xy):
        return np.concatenate([cast(xy[i:i+RAY_BATCH]) for i in range(0, len(xy), RAY_BATCH)])

    z = np.empty(shape, dtype=np.float32)
    for i in range(0, z.size, RAY_BATCH):
        rows, cols = np.divmod(np.arange(i, min(i+RAY_BATCH, z.size)), shape[1])
        z.ravel()[i:i+len(rows)] = cast(origin+step*np.column_stack((cols, rows)))
        tracker.update(10+40*(i+len(rows))/z.size, 'Проекция лицевой поверхности')
    audit['visible_samples'] = int(np.isfinite(z).sum())
    if not audit['visible_samples']:
        raise ValueError('В выбранном направлении не видна поверхность рельефа.')
    audit['protected_vertices'] = _protect_points(z, origin, step, q, vertices)
    _protect_rims(mesh.topology, vertices, z, origin, step, q, audit)
    tracker.update(51, 'Проверка просветов рельефа')
    _inspect_gaps(z, origin, step, q, batch, audit)

    def trace(inside, outside, height):
        # Locate the silhouette on the shared edges, never moving a contour
        # out of its cell. The same trace is used on both sides of the wall.
        for _ in range(2):
            mid = (inside+outside)*.5
            value = batch(mid)
            hits = np.isfinite(value)
            inside[hits], outside[~hits] = mid[hits], mid[~hits]
            height[hits] = value[hits]
        return (inside+outside)*.5, height

    base = bottom-gap
    audit.update(base_mm=float(base), clearance_mm=float(bottom-base))
    tracker.update(52, 'Построение поверхности и плоского основания')
    return build_solid(z, origin, step, .4*q, base, trace, audit)


def reconstruct(mesh, mm, settings, profile, tracker, report):
    from meshlib import mrmeshnumpy as mn
    from .engine import diagnostics, valid
    from .deviation import source_deviation

    started = time.monotonic()
    audit = report['plane_repair'] = dict(profile, accepted=False, method='visible_surface', fills_undercuts=True)
    q = settings.quality_mm
    frame = _basis(np.asarray(profile['normal']))
    vertices = mn.getNumpyVerts(mesh) @ frame
    span = np.ptp(vertices, axis=0)
    shape = _shape(span, q)
    audit.update(grid=list(shape), pitch_mm=PITCH*q, rays=math.prod(shape))
    if math.prod(shape) > MAX_RAYS:
        minimum = min_quality(span)
        audit.update(minimum_quality_mm=minimum)
        if minimum > .5:
            raise ValueError('Рельеф слишком велик для проекции. Выберите меньшую область.')
        raise ValueError(f'Для проекции этой детали нужен допуск от {minimum:g} мм.')
    local, faces = _project(mesh, mm, frame, vertices, PITCH*q, shape, q, tracker, audit)
    tracker.update(66, 'Проверка плоскости и замкнутости')
    world = np.ascontiguousarray(local @ frame.T, dtype=np.float32)
    if not np.isfinite(world).all():
        raise ValueError('Не удалось построить конечные координаты поверхности.')
    candidate = mn.meshFromFacesVerts(faces, world)
    info = diagnostics(candidate, mm)
    audit.update(degenerate_faces=mm.findDegenerateFaces(mm.MeshPart(candidate)).count(),
                 coincident_vertices=mm.findCloseVertices(candidate, 0.).count(), indexable=indexable(candidate, mm))
    if (not valid(info) or info['triangles'] != len(faces) or info['vertices'] != len(world)
            or not audit['indexable'] or audit['degenerate_faces'] or audit['coincident_vertices']):
        audit['rejected_mesh'] = info
        raise ValueError('Рельеф с плоским основанием не прошёл проверку сетки.')
    audit.update(through_holes=info['components']-(2*info['vertices']-info['triangles'])//4)
    tracker.update(80, 'Проверка наружных вершин исходника')
    measured = source_deviation(mesh, candidate, mm, q, None, report['acceleration'],
                                tracker.callback(80, 95, 'Проверка наружных вершин исходника'))
    audit.update(max_deviation_mm=measured['max_deviation_mm'], vertices_over_quality=measured['vertices_over_quality'],
                 elapsed_seconds=time.monotonic()-started)
    if measured['vertices_over_quality'] or not measured['max_deviation_mm'] <= q:
        raise ValueError('Проекция не сохранила наружные вершины в пределах допуска.')
    audit['accepted'] = True
    return candidate, info, measured
