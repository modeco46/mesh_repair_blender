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
from .surface_fit import MAX_SAMPLES, verify_and_fit, vertex_outliers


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


def changed_faces(source, result):
    """Omit only identical triangles. Matching individual corners is insufficient."""
    from meshlib import mrmeshnumpy as mn
    from .compute import coincident_indices
    meshes = source, result
    sizes = [m.topology.numValidFaces() for m in meshes]
    if (min(sizes) < 10000 or max(sizes) > min(2_000_000, 3*min(sizes)) or
            any(m.topology.faceSize() != count or m.topology.numValidVerts() != len(m.points.vec_)
                for m, count in zip(meshes, sizes))):
        return None, None
    target = mn.getNumpyVerts(result)
    if not 0 < len(target) < 2**21:
        return None, None
    mapping = coincident_indices(mn.getNumpyVerts(source), target)
    if np.count_nonzero(mapping >= 0) < len(mapping)//8:
        return None, None
    # Three 21-bit IDs fit exactly. Orientation is checked separately by
    # the topology and occupancy tests. Here only geometric distance matters.
    def codes(faces):
        i, j, k = np.sort(faces, axis=1).astype(np.int64).T
        return (i << 42) | (j << 21) | k

    a = codes(mapping[mn.getNumpyFaces(source.topology)])
    b = codes(mn.getNumpyFaces(result.topology))
    _, ia, ib = np.intersect1d(a, b, return_indices=True)
    left, right = (np.ones(size, dtype=bool) for size in sizes)
    left[ia] = right[ib] = False
    return left, right


def _sample_surface(source, target, mm, q, acceleration, exterior, deadline, defects=None, changed=None):
    from meshlib import mrmeshnumpy as mn
    if source.topology.faceSize() != source.topology.numValidFaces():
        source = mm.Mesh(source)
        source.pack()
    v, f = mn.getNumpyVerts(source), mn.getNumpyFaces(source.topology)
    projector = Projector(target, mm, acceleration)
    # Interior edges occur twice with opposite directions. Boundary faces
    # retain all three samples, including the unpaired edges of open inputs.
    boundary = None
    if not source.topology.isClosed():
        boundary = np.zeros(len(f), dtype=bool)
        bd = np.asarray(mn.getNumpyBitSet(source.topology.findBdFaces()), dtype=bool)
        boundary[:min(len(f), len(bd))] = bd[:len(f)]
    if changed is not None:
        f = f[changed]
        if boundary is not None:
            boundary = boundary[changed]
    maximum = 0.
    for start in range(0, len(f), 32768):
        check_deadline(deadline)
        block = f[start:start+32768]
        prev = np.roll(block, 1, axis=1)
        edges = block < prev
        if boundary is not None:
            edges[boundary[start:start+len(block)]] = True
        points = np.vstack((v[block].mean(axis=1), (v[block[edges]]+v[prev[edges]])*.5))
        err = _distances(points, target, projector, mm, q, exterior)
        maximum = max(maximum, float(err.max()))
        if maximum > q:
            if defects is None or maximum > 2*q:
                break
            bad = points[err > q]
            if len(bad) > MAX_SAMPLES:
                bad = np.unique(bad, axis=0)
            defects.update(map(tuple, bad[:MAX_SAMPLES+1]))
            if len(defects) > MAX_SAMPLES:
                break
    return maximum


def check_surface(source, candidate, mm, q, acceleration, audit, deadline=math.inf, *, defects=None):
    """Check both directions at vertices, edge midpoints and face centers."""
    audit['accepted'] = False
    check_deadline(deadline)
    # Reuse the native AABB tree through multiple fitting rounds.
    # Only a sparse mesh with unused points needs a private packed copy.
    if source.topology.numValidVerts() != len(source.points.vec_):
        source = mm.Mesh(source)
        source.pack()
    measured = audit['vertices'] = su.surface_fidelity(source, candidate, mm, q, acceleration)
    if not measured['accepted']:
        if defects is not None:
            if measured['result_to_operands_mm'] > q:
                vertex_outliers(candidate, source, mm, q, acceleration, deadline, defects, False)
            elif measured['exterior_over_tolerance']:
                vertex_outliers(source, candidate, mm, q, acceleration, deadline, defects, True)
        return False
    source_faces, candidate_faces = changed_faces(source, candidate)
    if source_faces is not None:
        audit['identical_faces'] = int(len(source_faces)-np.count_nonzero(source_faces))
    for name, first, second, exterior, changed in [('result_to_input_mm', candidate, source, False, candidate_faces),
                                                   ('exterior_to_result_mm', source, candidate, True, source_faces)]:
        bad = set() if defects is not None else None
        audit[name] = _sample_surface(first, second, mm, q, acceleration, exterior, deadline, bad, changed)
        if not audit[name] <= q:
            if defects is not None and audit[name] <= 2*q and len(bad) <= MAX_SAMPLES:
                defects.extend((p, exterior) for p in sorted(bad))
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
        return w

    winding = inside(closed)
    occupied = winding > .5
    different = points[occupied != (inside(result) > .5)]
    audit.update(samples=len(points), inside=int(occupied.sum()), disagreements=len(different))
    # Integrate extra winding independently of the Boolean result. A folded
    # input counts the intersection volume more than once in mesh.volume().
    extra = np.rint(winding.astype(float))-occupied
    box_volume = math.prod(box.size())
    audit.update(overlap_samples=int((extra > 0).sum()), overlap_mm3=float(extra.mean()*box_volume),
                 overlap_std_error_mm3=float(extra.std()*box_volume/math.sqrt(len(extra))))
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


def repair_fine_contacts(mesh, hits, mm, settings, tracker, report, deadline, audit):
    """Resolve numerous sub-tolerance folds without arranging the entire solid."""
    from .engine import diagnostics, valid
    from .transfer import indexable
    q = settings.quality_mm
    count, area = hits.count(), mesh.area(hits)
    audit.update(accepted=False, contacts=count, area_mm2=area)
    if not 0 < area <= min(mesh.area()*.01, count*q*q):
        audit['reason'] = 'broad_contacts'
        return None
    tracker.update(34, 'Очистка мелких складок')
    check_deadline(deadline)
    trial = mm.Mesh(mesh)
    region = mm.FaceBitSet(hits)
    mm.expand(trial.topology, region, 1)
    params = mm.DecimateSettings()
    params.region, params.maxError, params.tinyEdgeLength = region, .18*q, .45*q
    params.optimizeVertexPos, params.maxAngleChange = False, -1
    params.angleWeightedDistToPlane, params.stabilizer = True, 1e-6
    mm.decimateMesh(trial, params)
    trial.pack()
    hits = mm.findSelfCollidingTrianglesBS(mm.MeshPart(trial))
    audit['remaining'] = [hits.count()]
    if hits.count() > count//2:
        audit['reason'] = 'insufficient_reduction'
        return None
    for step in range(8):
        if not hits.any():
            break
        check_deadline(deadline)
        tracker.update(35 + step, 'Локальное закрытие складок')
        candidate = _cut_contacts(trial, mm, hits, int(step >= 2), q*(.15 if not step else .06))
        remaining = mm.findSelfCollidingTrianglesBS(mm.MeshPart(candidate))
        audit['remaining'].append(remaining.count())
        if remaining.count() >= hits.count():
            break
        trial, hits = candidate, remaining
    if settings.remove_small_shells:
        # Cutting a folded strip may detach tiny double-sided fans. Only a
        # single input body enters this path, and every removed face is still
        # part of the source-side shape check.
        from .inspection import small_shell_faces
        components = mm.MeshComponents.getNumComponents(mm.MeshPart(trial))
        if 1 < components and components*((trial.topology.faceSize()+7)//8) <= 128*1024**2:
            islands = small_shell_faces(trial, mm)
            if 0 < islands.count() < trial.topology.numValidFaces():
                audit['detached_faces'] = islands.count()
                trial = trial.cloneRegion(trial.topology.getValidFaces()-islands)
    after = diagnostics(trial, mm)
    audit['final_intersecting_faces'] = after['self_intersecting_faces']
    if (not valid(after) or after['components'] != 1 or not indexable(trial, mm)
            or abs(after['signed_volume_mm3']-mesh.volume()) > q*mesh.area()):
        audit['reason'] = 'topology_or_volume'
        return None
    tracker.update(50, 'Контроль формы после исправления складок')
    if not check_surface(mesh, trial, mm, q, report['acceleration'], audit.setdefault('surface', {}), deadline):
        audit['reason'] = 'shape_changed'
        return None
    if not check_occupancy(mesh, trial, mm, q, audit.setdefault('occupancy', {}), deadline):
        audit['reason'] = 'occupancy_changed'
        return None
    check_deadline(deadline)
    audit['accepted'] = True
    return trial, after


def _resolve_seams(raw, mm, settings, tracker, report, deadline, audit, *, initial_collisions=None):
    from .engine import topology_info, repair_reconstruction_intersections
    hits = (mm.findSelfCollidingTrianglesBS(mm.MeshPart(raw))
            if initial_collisions is None else initial_collisions)
    if not hits.any():
        return raw, dict(topology_info(raw, mm), self_intersecting_faces=0)
    region = hits | mm.findDegenerateFaces(mm.MeshPart(raw))
    mm.expand(raw.topology, region, 3)
    trial = su.decimate_endpoints(raw, mm, settings.quality_mm, region=region, scale=2.)
    trial = _solid_components(trial, mm, settings)
    hits = mm.findSelfCollidingTrianglesBS(mm.MeshPart(trial))
    audit['after_local_decimation'] = hits.count()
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
    # hits belongs to the exact retained snapshot, including when a cut
    # failed to improve it. Reuse this global test until the next edit.
    info = dict(topology_info(trial, mm), self_intersecting_faces=hits.count())
    if info['self_intersecting_faces']:
        edits = {'acceleration': report['acceleration'], 'warnings': []}
        trial, info = repair_reconstruction_intersections(
            trial, info, mm, settings, tracker, edits, lambda _: None, initial_collisions=hits, try_roundoff_repair=True,
            deadline=deadline, stage='Проверка стыков после объединения')
        audit['local_repair'] = edits['reconstruction_local_repair']
    return trial, info


def recover_union(source, operands, raw, mm, settings, tracker, report, deadline, audit, *,
                  checked=None, initial_collisions=None):
    """Recover a closed Boolean on a single operand or an assembled solid."""
    from .engine import valid
    check_deadline(deadline)
    q, accel = settings.quality_mm, report['acceleration']
    if checked is None:
        solid = _solid_components(raw, mm, settings)
        if solid is not raw:
            initial_collisions = None  # cloneRegion remaps face IDs
        raw = solid
        tracker.update(50, 'Восстановление стыков объединённых тел')
        result, after = _resolve_seams(raw, mm, settings, tracker, report, deadline, audit,
                                       initial_collisions=initial_collisions)
    else:
        result, after = raw, checked
    if not valid(after):
        raise ValueError('На стыках объединённых тел остались пересечения.')
    tracker.update(60, 'Проверка формы объединения')
    result, after = verify_and_fit(source, result, after, mm, q, accel, tracker, deadline, audit)
    if abs(raw.volume()-after['signed_volume_mm3']) > q*raw.area():
        raise ValueError('Правка стыков изменила объём.')
    if not check_occupancy(operands, result, mm, q, audit.setdefault('occupancy', {}), deadline):
        raise ValueError('Объединение изменило внутренний объём.')
    check_deadline(deadline)
    audit.update(accepted=True, after=after)
    return result, after


def _small_rims(closed, patch, q):
    """Every point of a small cap is within q of an original rim vertex."""
    from meshlib import mrmeshnumpy as mn
    if not 0 < patch.count() <= 2048:
        return False
    ids = np.fromiter(map(int, patch), dtype=np.int32, count=patch.count())
    tri = mn.getNumpyVerts(closed)[mn.getNumpyFaces(closed.topology)[ids]]
    return bool((np.linalg.norm(tri-np.roll(tri, 1, axis=1), axis=2) <= q).all())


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
        components = mm.MeshComponents.getNumComponents(mm.MeshPart(closed))
        if components > 1 and _small_rims(closed, patch, q):
            # STL import can drop a duplicate and leave a tiny slit in one
            # operand. Restore the ordinary per-body route, keeping the
            # untouched open input as the fidelity reference.
            from .engine import topology_info
            audit['small_rims'] = True
            result, checked = su.repair_assembly(
                closed, topology_info(closed, mm), mm, settings, tracker, report,
                lambda _: None, folder, source, supported_rims=True)
            if result is not None:
                audit.update(accepted=True, after=checked)
                return result, checked
            check_deadline(deadline)
        # A lone, non-intersecting shell needs no arrangement. Unsupported
        # exterior caps on it are rejected by the same distance checks below.
        if (components == 1 and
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
        # Allow a bounded window for local corrections on slower CPUs, but
        # only if the exact solver and seam repair completed within budget.
        check_deadline(deadline)
        deadline = min(start+settings.union_max_seconds, max(deadline, time.monotonic()+20.))
        tracker.update(60, 'Проверка формы и объёма по исходнику')
        if exposed is not None and len(exposed):
            audit['buried_cap_samples'] = _verify_caps(exposed, source, candidate, mm, q, accel, deadline)
        del raw
        candidate, after = verify_and_fit(source, candidate, after, mm, q, accel, tracker, deadline, audit)
        audit['after'] = after
        if abs(after['signed_volume_mm3']-volume) > slack:
            raise ValueError('Локальная правка изменила объём.')
        if exposed is not None and len(exposed) and ('local_fit' in audit or 'removed_fins' in audit):
            audit['buried_cap_samples'] = _verify_caps(exposed, source, candidate, mm, q, accel, deadline)
        del exposed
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
