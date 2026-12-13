"""Resolve overlapping open surfaces on a private copy of the original topology.

A missing seam and a hole in the exterior are different. Trial caps are allowed
to cross other triangles. Only the exposed pieces of those caps must have
support on the input. No trial is used as the input to the voxel fallback.
"""
import math
import subprocess
import time

import numpy as np

from . import surface_union as su
from .adaptive import check_deadline
from .compute import Projector, component_ids
from .deviation import inside_flags
from .orientation import orient_closed_components
from .reduction import projection_arrays


def _distances(points, target, projector, mm, q, exterior=False):
    from meshlib import mrmeshnumpy as mn
    xyz = np.ascontiguousarray(points, dtype=np.float32)
    out = mm.std_vector_MeshProjectionResult()
    projector.findProjections(out, mn.fromNumpyArray(xyz), None, None, float(np.finfo(np.float32).max), 0)
    ids, squared = projection_arrays(out, mm)
    if len(ids) != len(xyz) or (ids < 0).any() or not np.isfinite(squared).all():
        raise ValueError('Не удалось проверить расстояние до поверхности.')
    dist = np.sqrt(np.maximum(squared, 0))
    if exterior:
        dist[inside_flags(xyz, dist, target, mm, q)] = 0.
    return dist


def _samples(tri, vertices=False):
    samples = [tri.mean(axis=1, keepdims=True), (tri+np.roll(tri, 1, axis=1))*.5]
    if vertices:
        samples.append(tri)
    return np.concatenate(samples, axis=1).reshape(-1, 3)


def _face_errors(tri, target, projector, mm, q, *, vertices=False, exterior=False):
    pts = _samples(tri, vertices)
    return _distances(pts, target, projector, mm, q, exterior).reshape(len(tri), -1).max(axis=1)


def face_hotspots(reference, candidate, mm, q, acceleration, deadline):
    """Locate bad edge collapses even when all three vertices stayed close."""
    from meshlib import mrmeshnumpy as mn
    try:
        projector = Projector(reference, mm, acceleration)
        v = mn.getNumpyVerts(candidate)
        f = mn.getNumpyFaces(candidate.topology)
        if len(f) != candidate.topology.numValidFaces():
            return []
        points = []
        for start in range(0, len(f), 32768):
            if time.monotonic() >= deadline:
                return []
            pts = _samples(v[f[start:start+32768]])
            bad = pts[_distances(pts, reference, projector, mm, q) > q]
            if len(points)+len(bad) > 64:
                return []
            points.extend(bad.tolist())
        return points
    except (RuntimeError, MemoryError, ValueError):
        return []


def _supported_core(source, mm, settings, audit, acceleration):
    """Ignore small fragments only when the remaining surface already represents them."""
    from meshlib import mrmeshnumpy as mn
    if source.topology.faceSize() != source.topology.numValidFaces():
        source = mm.Mesh(source)
        source.pack()
    if not settings.remove_small_shells:
        return mm.Mesh(source)
    labels, count = mm.MeshComponents.getAllComponentsMap(mm.MeshPart(source))
    if count <= 1:
        return mm.Mesh(source)
    groups = component_ids(labels)
    sizes = np.bincount(groups, minlength=count)
    small = sizes[groups] < 50
    if not small.any() or small.all():
        return mm.Mesh(source)
    core = source.cloneRegion(mn.faceBitSetFromBools(~small))
    projector = Projector(core, mm, acceleration)
    v = mn.getNumpyVerts(source)
    faces = mn.getNumpyFaces(source.topology)[small]
    errors = np.zeros(count)
    small_groups = groups[small]
    for start in range(0, len(faces), 16384):
        sl = slice(start, start+16384)
        dist = _face_errors(v[faces[sl]], core, projector, mm, settings.quality_mm, vertices=True)
        np.maximum.at(errors, small_groups[sl], dist)
    redundant = (sizes < 50) & (errors <= settings.quality_mm*.5)
    audit.update(redundant_fragments=int(redundant.sum()), redundant_faces=int(sizes[redundant].sum()),
                 support_error_mm=float(errors[redundant].max(initial=0.)))
    if np.array_equal(redundant, sizes < 50):
        return core
    return source.cloneRegion(mn.faceBitSetFromBools(~redundant[groups]))


def temporary_closure(source, mm, settings, audit, acceleration):
    """Use the native halfedge fans, even if several rims touch at one position."""
    mesh = _supported_core(source, mm, settings, audit, acceleration)
    mesh.pack()
    rings = mesh.topology.findHoleRepresentiveEdges()
    audit['temporary_rims'] = len(rings)
    if mesh.topology.findLeftBdEdges().count() > 65536:
        raise ValueError('Слишком много открытых рёбер для временного закрытия.')
    for edge in rings:
        if len(mm.trackRightBoundaryLoop(mesh.topology, edge)) > 2048:
            raise ValueError('Слишком длинный контур для временного закрытия.')
    original = mm.FaceBitSet(mesh.topology.getValidFaces())
    if len(rings):
        params = mm.FillHoleParams()
        params.smoothBd = False
        mm.fillHoles(mesh, rings, params)
    if not mesh.topology.isClosed() or not mesh.topology.checkValidity():
        raise ValueError('Временные заплатки не замкнули сетку.')
    # FillHoles appends triangles, so packing does not remap the original faces.
    patch = mesh.topology.getValidFaces()-original
    audit['temporary_faces'] = patch.count()
    audit['reoriented'] = orient_closed_components(mesh, mm)
    if not mesh.volume() > 0 or not mesh.topology.checkValidity():
        raise ValueError('Временная оболочка не ограничивает объём.')
    return mesh, patch


def _solid_components(mesh, mm, settings):
    from .engine import topology_info
    info = topology_info(mesh, mm)
    if not info['closed'] or not info['topology_valid']:
        raise ValueError('Объединение не замкнуто.')
    if info['components'] == 1 and info['signed_volume_mm3'] > 0:
        return mesh
    if info['components']*((info['triangles']+7)//8) > 128*1024**2:
        raise ValueError('Слишком много фрагментов после объединения.')
    keep = mm.FaceBitSet()
    q = settings.quality_mm
    for region in mm.MeshComponents.getAllComponents(mm.MeshPart(mesh)):
        volume = mesh.volume(region)
        # The Boolean may split off zero-thickness sheets when rounded to
        # float32. Keep substantial cavities too, even with reversed winding.
        if not math.isfinite(volume):
            raise ValueError('Не удалось проверить объём оболочки.')
        if (volume > 0 and (not settings.remove_small_shells or volume > q**3)
                or abs(volume) > mesh.area(region)*q*.5):
            keep |= region
    if not keep.any():
        raise ValueError('После объединения не осталось объёмных оболочек.')
    return mesh.cloneRegion(keep)


def _sample_surface(source, target, mm, q, acceleration, exterior, deadline):
    from meshlib import mrmeshnumpy as mn
    if source.topology.faceSize() != source.topology.numValidFaces():
        source = mm.Mesh(source)
        source.pack()
    v, f = mn.getNumpyVerts(source), mn.getNumpyFaces(source.topology)
    projector = Projector(target, mm, acceleration)
    maximum = 0.
    for start in range(0, len(f), 32768):
        check_deadline(deadline)
        err = _face_errors(v[f[start:start+32768]], target, projector, mm, q, exterior=exterior)
        maximum = max(maximum, float(err.max()))
        if maximum > q:
            break
    return maximum


def check_surface(source, candidate, mm, q, acceleration, audit, deadline=math.inf):
    """Check both directions at vertices, edge midpoints and face centers."""
    audit['accepted'] = False
    check_deadline(deadline)
    # source_deviation packs its input. Preserve IDs of the original mesh.
    source = mm.Mesh(source)
    measured = audit['vertices'] = su.surface_fidelity(source, candidate, mm, q, acceleration)
    if not measured['accepted']:
        return False
    for name, first, second, exterior in [('result_to_input_mm', candidate, source, False),
                                           ('exterior_to_result_mm', source, candidate, True)]:
        audit[name] = _sample_surface(first, second, mm, q, acceleration, exterior, deadline)
        if not audit[name] <= q:
            return False
    audit['accepted'] = True
    return True


def check_occupancy(closed, result, mm, q, audit, deadline=math.inf):
    """Independently check the solid, since signed input volume counts overlaps repeatedly."""
    from meshlib import mrmeshnumpy as mn
    box = closed.computeBoundingBox()
    points = np.random.default_rng(0).random((16384, 3))*list(box.size()) + list(box.min)
    xyz = mn.fromNumpyArray(points.astype(np.float32))

    def inside(mesh):
        values = mm.std_vector_float()
        mm.IFastWindingNumber.calcFromVector(mm.FastWindingNumber(mesh), values, xyz, 3.)
        w = np.fromiter(values, dtype=np.float32, count=len(points))
        if not np.isfinite(w).all():
            raise ValueError('Ошибка проверки внутреннего объёма.')
        return w > .5

    occupied = inside(closed)
    different = points[occupied != inside(result)]
    audit.update(samples=len(points), inside=int(occupied.sum()), disagreements=len(different))
    if len(different):
        # Close to a surface the sign can change legitimately. Resolve other
        # disagreements with the exact ray-crossing rule instead of fast winding.
        options = mm.SignedDistanceToMeshOptions()
        options.signMode = mm.SignDetectionMode.WindingRule
        for p in different:
            check_deadline(deadline)
            a, b = [mm.signedDistanceToMesh(mm.MeshPart(m), mm.Vector3f(*p), options) for m in (closed, result)]
            if a is None or b is None or not math.isfinite(a+b) or (a*b < 0 and min(abs(a), abs(b)) > q):
                return False
    return True


def _verify_caps(triangles, source, result, mm, q, accel, deadline):
    """The exact solver's provenance also includes sheets lost during seam cleanup.

    A cap sample without source support is allowed only strictly inside the
    retained solid. Near-boundary samples cannot use this exception.
    """
    projector = Projector(source, mm, accel)
    options = mm.SignedDistanceToMeshOptions()
    options.signMode = mm.SignDetectionMode.WindingRule
    solid = mm.MeshPart(result)
    buried = 0
    for i in range(0, len(triangles), 16384):
        check_deadline(deadline)
        pts = _samples(triangles[i:i+16384], vertices=True)
        unsupported = pts[_distances(pts, source, projector, mm, q) > q]
        for point in unsupported:
            check_deadline(deadline)
            d = mm.signedDistanceToMesh(solid, mm.Vector3f(*point), options)
            if d is None or not math.isfinite(d) or d >= -q:
                raise ValueError('Временная заплатка вышла на неподтверждённый участок поверхности.')
            buried += 1
    return buried


def _cut_contacts(mesh, mm, hits, expand, movement):
    trial = mm.Mesh(mesh)
    if movement:
        relax = mm.MeshRelaxParams()
        relax.region = mm.getIncidentVerts(trial.topology, hits)
        relax.iterations, relax.force = 2, .25
        relax.limitNearInitial, relax.maxInitialDist = True, movement
        mm.relax(trial, relax)
    params = mm.FixSelfIntersectionSettings()
    params.method = mm.FixSelfIntersectionMethod.CutAndFill
    params.touchIsIntersection = False
    params.mimicPatch = True
    params.maxExpand = expand
    # Subdivision of long, narrow Boolean slivers drifts off the source.
    params.subdivideEdgeLen = float(np.finfo(np.float32).max)
    mm.SelfIntersections.fix(trial, params)
    trial.pack()
    return trial


def _resolve_seams(raw, mm, settings, tracker, report, deadline, audit):
    from .engine import diagnostics, repair_reconstruction_intersections
    hits = mm.findSelfCollidingTrianglesBS(mm.MeshPart(raw))
    if not hits.any():
        return raw, diagnostics(raw, mm)
    region = hits | mm.findDegenerateFaces(mm.MeshPart(raw))
    mm.expand(raw.topology, region, 3)
    trial = su.decimate_endpoints(raw, mm, settings.quality_mm, region=region, scale=2.)
    trial = _solid_components(trial, mm, settings)
    hits = mm.findSelfCollidingTrianglesBS(mm.MeshPart(trial))
    # Widen only the residual contacts. Cutting a full ring around every
    # initial collision can bridge a crease even when all vertices are close.
    for expand, movement in ((0, 0.), (0, settings.quality_mm*.02), (1, 0.), (1, 0.)):
        if not hits.any():
            break
        check_deadline(deadline)
        candidate = _cut_contacts(trial, mm, hits, expand, movement)
        candidate = _solid_components(candidate, mm, settings)
        remaining = mm.findSelfCollidingTrianglesBS(mm.MeshPart(candidate))
        audit.setdefault('cuts', []).append(dict(expansion=expand, movement_limit_mm=movement,
                                                  before=hits.count(), after=remaining.count()))
        if remaining.count() < hits.count():
            trial, hits = candidate, remaining
        elif expand:
            break
    info = diagnostics(trial, mm)
    if info['self_intersecting_faces']:
        edits = {'acceleration': report['acceleration'], 'warnings': []}
        trial, info = repair_reconstruction_intersections(
            trial, info, mm, settings, tracker, edits, lambda _: None, try_roundoff_repair=True,
            deadline=deadline, stage='Проверка стыков после объединения')
        audit['local_repair'] = edits['reconstruction_local_repair']
    return trial, info


def recover(source, mm, settings, tracker, report, folder):
    """Last surface attempt, retaining the unaltered input and the voxel route on any failure."""
    from .engine import valid
    start = time.monotonic()
    deadline = start+min(settings.union_max_seconds, 60.)
    audit = report['surface_recovery'] = {'accepted': False}
    accel = report['acceleration']
    q = settings.quality_mm
    try:
        tracker.update(32, 'Восстановление связности исходных оболочек')
        closed, patch = temporary_closure(source, mm, settings, audit, accel)
        check_deadline(deadline)
        # A lone, non-intersecting shell needs no arrangement. Unsupported
        # exterior caps on it are rejected by the same distance checks below.
        if (mm.MeshComponents.getNumComponents(mm.MeshPart(closed)) == 1 and
                not mm.findSelfCollidingTriangles(mm.MeshPart(closed), outCollidingPairs=None)):
            exact, exposed = closed, None
        else:
            tracker.update(36, 'Выделение наружной поверхности')
            exact, exposed = su._arrangement(closed, 'union', mm, folder, deadline, trace_faces=patch)
        check_deadline(deadline)
        raw = _solid_components(exact, mm, settings)
        del exact
        volume = audit['union_volume_mm3'] = raw.volume()
        slack = raw.area()*q
        check_deadline(deadline)
        tracker.update(50, 'Исправление стыков поверхности')
        candidate, after = _resolve_seams(raw, mm, settings, tracker, report, deadline, audit)
        audit['after'] = after
        if not valid(after) or abs(after['signed_volume_mm3']-volume) > slack:
            raise ValueError('Не удалось сохранить замкнутость и объём при исправлении стыков.')
        tracker.update(60, 'Проверка формы и объёма по исходнику')
        if exposed is not None and len(exposed):
            audit['buried_cap_samples'] = _verify_caps(exposed, source, candidate, mm, q, accel, deadline)
        del raw, exposed
        if not check_surface(source, candidate, mm, q, accel, audit.setdefault('surface', {}), deadline):
            raise ValueError('Отклонение поверхности на стыках превышает допуск.')
        if not check_occupancy(closed, candidate, mm, q, audit.setdefault('occupancy', {}), deadline):
            raise ValueError('Объединение изменило внутренний объём.')
        check_deadline(deadline)
        audit['accepted'] = True
        report['surface_union'] = {'accepted': True, 'method': 'verified_seams'}
        report['algorithm'] = 'surface_solid_union'
        return candidate, after
    except (RuntimeError, ValueError, OSError, MemoryError, subprocess.TimeoutExpired) as exc:
        audit['reason'] = str(exc)
    finally:
        audit['elapsed_seconds'] = time.monotonic()-start
    return None, None
