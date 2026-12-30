"""Surface-first union of closed solids, including self-crossing operands."""
from pathlib import Path
import math
import os
import subprocess
import sys
import tempfile
import time

import numpy as np


def run_solver(cmd, root, deadline):
    flags = subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0
    with (root/'solver.log').open('w+b') as log:
        with subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, creationflags=flags) as process:
            try:
                if os.name == 'nt':
                    from .windows_job import own_solver
                    job = own_solver(process)
                try:
                    code = process.wait(timeout=max(.01, deadline-time.monotonic()))
                finally:
                    if os.name == 'nt':
                        job.Close()
            except BaseException:
                process.kill()
                process.wait()
                raise
        if code:
            log.seek(max(0, log.tell()-1024))
            raise RuntimeError(log.read().decode('utf-8', errors='replace').strip() or f'solver exit {code}')


def _exact(mesh, operation, mm, folder, deadline, exterior=None, *, interior_only_faces=None):
    result, _ = _arrangement(mesh, operation, mm, folder, deadline, interior_only_faces=interior_only_faces,
                             exterior=exterior)
    return result


def _arrangement(mesh, operation, mm, folder, deadline, *, interior_only_faces=None, trace_faces=None, exterior=None):
    from meshlib import mrmeshnumpy as mn
    # NumPy accessors expose slots; the solver must receive only valid indices.
    mesh = mm.Mesh(mesh)
    with tempfile.TemporaryDirectory(prefix='arrangement-', dir=folder) as temp:
        root = Path(temp)
        tracked = [(name, faces) for name, faces in [('interior_faces', interior_only_faces), ('trace_faces', trace_faces)]
                   if faces is not None and faces.any()]
        if tracked:
            if operation not in ('union', 'manifold'):
                raise ValueError('Проверка внутренних заплаток требует объёмного Boolean Union.')
            mapping = mm.FaceMap()
            mesh.pack(mapping)
            for name, faces in tracked:
                indices = np.fromiter((int(mapping[f]) for f in faces), dtype=np.int64, count=faces.count())
                np.save(root/(name+'.npy'), indices)
        else:
            mesh.pack()
        if operation == 'manifold':
            from .compute import component_ids
            part = mm.MeshPart(mesh)
            mapping, count = mm.MeshComponents.getAllComponentsMap(part)
            if (not 2 <= count <= 128 or not mesh.topology.isClosed() or not mesh.topology.checkValidity()
                    or mm.findSelfCollidingTriangles(part, outCollidingPairs=None, regionMap=mapping)):
                raise ValueError('invalid_solid_groups')
            np.save(root/'groups.npy', component_ids(mapping))
        v = mn.getNumpyVerts(mesh)
        f = mn.getNumpyFaces(mesh.topology)
        if operation == 'exterior' and not tracked:
            from .canonical import ordered_faces, ranks_for
            rank = ranks_for(v)[0]
            f = ordered_faces(f, rank)[0]
            order = rank.argsort(kind='stable')
            v, f = v[order], np.argsort(order)[f]
        np.save(root/'vertices.npy', v.astype(np.float64))
        np.save(root/'faces.npy', f.astype(np.int64))
        del mesh
        if time.monotonic() >= deadline:
            raise TimeoutError('Исчерпан бюджет времени поверхностного объединения.')
        helper = str(Path(__file__).resolve().parents[1]/'surface_solver.py')
        cmd = [sys.executable, helper, str(root), operation]
        run_solver(cmd, root, deadline)
        vertices = np.load(root/'points.npy', allow_pickle=False)
        triangles = np.load(root/'triangles.npy', allow_pickle=False)
        patch = None
        if trace_faces is not None and trace_faces.any():
            indices = np.load(root/'exposed.npy', allow_pickle=False)
            patch = vertices[triangles[indices]]
        result = mn.meshFromFacesVerts(triangles, vertices)
        if (exterior is not None and operation == 'exterior'
                and (not result.topology.isClosed() or mm.hasMultipleEdges(result.topology))):
            exterior.update(points=vertices, faces=triangles)
        return result, patch


def surface_fidelity(source, candidate, mm, quality, acceleration, *, capture=None):
    from .deviation import source_deviation
    from .reduction import one_way_distance_sq
    # A Boolean usually leaves most input triangles intact. Matched vertices
    # are already on the target. Project every other vertex, including seams.
    cache = dict(quality=quality, acceleration=acceleration if acceleration is not None else {}, endpoint_pass=True)
    reverse = math.sqrt(one_way_distance_sq(candidate, source, mm, cache=cache))
    nearest = None
    if (capture is not None and candidate.topology.numValidFaces() <= 250_000
            and candidate.topology.numValidFaces() == candidate.topology.faceSize()
            and source.topology.numValidVerts() <= 2_000_000):
        nearest = np.empty(source.topology.numValidVerts(), dtype=np.int32)
    measured = source_deviation(source, candidate, mm, quality, None, acceleration, nearest=nearest)
    if capture is not None:
        capture.update(measured, _nearest=nearest)
    return {'result_to_operands_mm': reverse, 'exterior_to_result_mm': measured['max_deviation_mm'],
            'exterior_over_tolerance': measured['vertices_over_quality'],
            'accepted': math.isfinite(reverse) and reverse <= quality and measured['vertices_over_quality'] == 0}


def _test_larger_step(source, candidate, check, mm, settings, report, deadline):
    """Recheck an already closed, collision-free candidate. Never raise the repair's q."""
    from .adaptive import retry, check_deadline
    if settings.strict_tolerance or not source.topology.isClosed():
        return
    errors = [check['result_to_operands_mm'], check['exterior_to_result_mm']]
    if not all(map(math.isfinite, errors)):
        return
    q = settings.quality_mm
    step = math.ceil(max(errors)*1000)/1000
    # The value actually used by Blender is float32.
    if float(np.float32(step)) < max(errors):
        step = round(step+.001, 3)
    previous = report.get('adaptive_repair', {}).get('tested_surface_mm', math.inf)
    limit = report.get('tolerance_advice', {}).get('detail_limit_mm')
    if not q < step <= min(.5, 2*q, limit if limit is not None else .5) or step >= previous:
        return
    with retry(report, 'test_surface_step', deadline) as (trial, stop):
        if trial is None:
            return
        trial['quality_mm'] = step
        try:
            evidence = surface_fidelity(source, candidate, mm, float(np.float32(step)), report['acceleration'])
            check_deadline(stop)
        except (TimeoutError, RuntimeError, ValueError, MemoryError) as exc:
            trial['reason'] = str(exc)
            return
        trial.update(accepted=evidence['accepted'], fidelity=evidence)
        if evidence['accepted']:
            report['adaptive_repair']['tested_surface_mm'] = step


def _stl_connectivity(mesh, filename, mm, expected, shell_sizes):
    from .engine import diagnostics, valid
    mm.saveMesh(mesh, filename)
    restored = mm.loadMesh(filename)
    info = diagnostics(restored, mm)
    matches = valid(info) and all(info[k] == expected[k] for k in ('vertices', 'triangles', 'components'))
    if matches and len(shell_sizes) > 1:
        matches = shell_sizes == sorted(r.count() for r in mm.MeshComponents.getAllComponents(mm.MeshPart(restored)))
    return matches, info


def contract_zero_edges(mesh, info, mm, audit):
    """Remove triangles whose edge endpoints are identical in STL coordinates."""
    from meshlib import mrmeshnumpy as mn
    from .compute import component_ids
    from .engine import diagnostics, same_closed_surface_topology, valid
    short = mm.findShortEdges(mm.MeshPart(mesh), 0.)
    if not short.any():
        return mesh, info
    try:
        groups = mm.MeshComponents.getUnionFindStructureVerts(mesh, short)
        roots = component_ids(groups.roots())
        coords = mn.getNumpyVerts(mesh)
        changed = np.flatnonzero(roots != np.arange(len(roots)))
        if (len(changed) and (roots[changed].min() < 0 or
                not np.array_equal(coords[changed], coords[roots[changed]]))):
            return mesh, info
        valid_faces = mesh.topology.getValidFaces()
        faces = mn.getNumpyFaces(mesh.topology)
        if len(faces) != valid_faces.count():
            faces = faces[np.fromiter(map(int, valid_faces), dtype=np.int32, count=valid_faces.count())]
        remapped = roots[faces]
        a, b, c = remapped.T
        keep = (a != b) & (a != c) & (b != c)
        candidate = mn.meshFromFacesVerts(remapped[keep], coords)
        candidate.pack()
        after = diagnostics(candidate, mm)
        if valid(after) and after['triangles'] == int(keep.sum()) and same_closed_surface_topology(info, after):
            audit['collapsed_zero_area_faces'] = int((~keep).sum())
            return candidate, after
    except (RuntimeError, ValueError, MemoryError) as exc:
        audit['zero_edge_contraction_error'] = str(exc)
    return mesh, info


def retriangulate_collinear_seams(mesh, info, mm, audit):
    """Split the adjacent triangle at the middle of an exactly collinear face. No vertex moves."""
    from .engine import diagnostics, valid
    possible = mm.findDegenerateFaces(mm.MeshPart(mesh))
    if not 0 < possible.count() <= 4096:
        return mesh, info
    candidate = mm.Mesh(mesh)
    topology = candidate.topology
    changed = 0
    for face in possible:
        vertices = list(topology.getTriVerts(face))
        a, b, c = xyz = np.array([list(candidate.points[v]) for v in vertices])
        if np.cross(b-a, c-a).any():
            continue
        lengths = np.linalg.norm(xyz-np.roll(xyz, -1, axis=0), axis=1)
        if lengths.min() == 0:
            continue
        i = int(lengths.argmax())
        edge = topology.findEdge(vertices[i], vertices[(i+1)%3])
        if not topology.right(edge).valid() or mm.canFlipEdge(topology, edge) == mm.FlipEdge.Cannot:
            continue
        opposite = topology.getLeftTriVerts(edge.sym())[2]
        if not np.cross(b-a, np.asarray(list(candidate.points[opposite]))-a).any():
            continue
        topology.flipEdge(edge)
        changed += 1
    if changed:
        candidate.invalidateCaches()
        after = diagnostics(candidate, mm)
        if valid(after) and all(info[k] == after[k] for k in ('vertices', 'triangles', 'components')):
            audit['retriangulated_collinear_faces'] = changed
            return candidate, after
    return mesh, info


def _contact_faces_preserved(before, after, faces, mm):
    for face in faces:
        old, new = before.dirDblArea(face), after.dirDblArea(face)
        # A triangle collapsed by float32 rounding has no original normal.
        # Its indexed winding is fixed; require it to open to nonzero area.
        if old.lengthSq() == 0:
            if new.lengthSq() == 0:
                return False
        elif mm.dot(old, new) <= 0:
            return False
    return True


def _separate_rounded_contacts(mesh, candidate, remaining, affected, mm):
    # Two coincident fans can round toward the same float even after relaxation.
    # Try adjacent floats on a single axis. Only the few remaining points move.
    groups = {}
    for vertex in remaining:
        groups.setdefault(tuple(candidate.points[vertex]), []).append(vertex)
    trial = mm.Mesh(candidate)
    deadline = time.monotonic()+3.
    for axis in range(3):
        for toward in (np.float32(-np.inf), np.float32(np.inf)):
            for reverse in (False, True):
                if time.monotonic() >= deadline:
                    raise ValueError('Исчерпан бюджет проверки точек касания STL.')
                for position, vertices in groups.items():
                    point = np.asarray(position, dtype=np.float32)
                    order = reversed(vertices) if reverse else vertices
                    for vertex in order:
                        trial.points[vertex] = mm.Vector3f(*point)
                        point[axis] = np.nextafter(point[axis], toward)
                trial.invalidateCaches()
                if (_contact_faces_preserved(mesh, trial, affected, mm)
                        and not mm.findSelfCollidingTriangles(mm.MeshPart(trial), outCollidingPairs=None)
                        and not mm.findCloseVertices(trial, 0.).count()):
                    return trial
    raise ValueError('Сохранились совпадающие координаты при записи в STL.')


def _fan_positions(site, local, vertices, mm, q):
    """Try each vertex's own fan first, then adjacent float32 coordinates."""
    from itertools import product
    point = np.asarray(site, dtype=np.float32)
    directions = []
    for v in vertices:
        neighbors = [list(local.destPnt(edge)) for edge in mm.orgRing(local.topology, v)]
        offset = np.mean(neighbors, axis=0)-point
        directions.append(offset/max(np.linalg.norm(offset), 1e-20))
    for fraction in (.00025, .002, .006):
        yield point + np.asarray(directions)*(fraction*q)
    for direction in sorted(product((0., -1., 1.), repeat=3), key=lambda d: sum(map(abs, d))):
        if not any(direction):
            continue
        delta = np.asarray(direction, dtype=np.float32)
        for fraction in (0., .0005, .002):
            positions = [point]
            for _ in vertices[1:]:
                v = positions[-1]
                positions.append(np.nextafter(v, v+delta) if not fraction else v+fraction*q*delta)
            yield positions


def _separate_local_fans(mesh, contacts, mm, q, deadline):
    """Solve each independent contact on a small copy. A proposal still needs
    the global collision, winding, distance and STL round-trip checks below.
    """
    groups = {}
    for v in contacts:
        groups.setdefault(tuple(mesh.points[v]), []).append(v)
    candidate = mm.Mesh(mesh)
    for site, vertices in groups.items():
        if not 2 <= len(vertices) <= 4:
            return None
        selected = mm.VertBitSet()
        for v in vertices:
            selected.autoResizeSet(v)
        region = mm.getIncidentFaces(mesh.topology, selected)
        mm.expand(mesh.topology, region, 1)
        visited = 0

        def add(face, ball):
            nonlocal visited
            visited += 1
            region.autoResizeSet(face)
            return mm.Processing.Continue if visited <= 2048 else mm.Processing.Stop

        mm.findBoxedTrisInBall(mm.MeshPart(mesh), mm.Ball3f(mm.Vector3f(*site), (.04*q)**2), add)
        if visited > 2048 or region.count() > 2048:
            return None
        mapping = mm.PartMapping()
        origins = mm.VertMapOrHashMap.createMap()
        mapping.tgt2srcVerts = origins
        local = candidate.cloneRegion(region, False, mapping)
        ids = {int(v): mm.VertId(i) for i, v in enumerate(origins.getMap())}
        if any(int(v) not in ids for v in vertices):
            return None
        local_ids = [ids[int(v)] for v in vertices]
        moved = mm.VertBitSet()
        for v in local_ids:
            moved.autoResizeSet(v)
        incident = mm.getIncidentFaces(local.topology, moved)
        trial = mm.Mesh(local)
        for positions in _fan_positions(site, local, local_ids, mm, q):
            if time.monotonic() >= deadline:
                return None
            for v, point in zip(local_ids, positions):
                trial.points[v] = mm.Vector3f(*point)
            if len({tuple(trial.points[v]) for v in local_ids}) != len(vertices):
                continue
            trial.invalidateCaches()
            if (_contact_faces_preserved(local, trial, incident, mm)
                    and not mm.findSelfCollidingTriangles(mm.MeshPart(trial), outCollidingPairs=None)):
                for v, index in zip(vertices, local_ids):
                    candidate.points[v] = trial.points[index]
                break
        else:
            return None
    candidate.invalidateCaches()
    if mm.findCloseVertices(candidate, 0.).any() or mm.findSelfCollidingTriangles(mm.MeshPart(candidate), outCollidingPairs=None):
        return None
    return candidate


def _relax_contacts(mesh, mm, contacts, settings, item, affected):
    # Pull each coincident vertex into its own incident fan. Roll back
    # only the moves whose faces collide; all other coordinates stay put.
    candidate = mm.Mesh(mesh)
    relax = mm.MeshRelaxParams()
    relax.region, relax.iterations, relax.force = contacts, 1, .25
    relax.limitNearInitial, relax.maxInitialDist = True, settings.quality_mm*.004
    mm.relax(candidate, relax)
    hits = mm.findSelfCollidingTrianglesBS(mm.MeshPart(candidate))
    if hits.count() > 64:
        raise ValueError('Разведение контактов создало пересечения.')
    if hits.count():
        for v in mm.getIncidentVerts(candidate.topology, hits) & contacts:
            candidate.points[v] = mesh.points[v]
        candidate.invalidateCaches()
    # Blender's STL importer welds every identical coordinate, even
    # when MeshLib has inferred the original vertex fans on reload.
    remaining = mm.findCloseVertices(candidate, 0.)
    item['float32_adjustments'] = remaining.count()
    if remaining.count() > 64:
        raise ValueError('Осталось слишком много совпадающих вершин.')
    if remaining.count():
        # Moving one fan too far can cross its neighbour at a thin seam.
        # Retry from the unchanged mesh, keeping adjacent sites in sync.
        trial = mm.Mesh(mesh)
        relax.maxInitialDist = settings.quality_mm*.001
        mm.relax(trial, relax)
        if (not mm.findCloseVertices(trial, 0.).any()
                and _contact_faces_preserved(mesh, trial, affected, mm)
                and not mm.findSelfCollidingTriangles(mm.MeshPart(trial), outCollidingPairs=None)):
            item['reduced_relaxation'] = True
            return trial
        moves = []
        for v in remaining:
            point = np.asarray(list(candidate.points[v]), dtype=np.float32)
            center = np.mean([list(candidate.destPnt(edge)) for edge in mm.orgRing(candidate.topology, v)], axis=0)
            toward = np.where(center > point, np.float32(np.inf),
                              np.where(center < point, np.float32(-np.inf), point))
            moves.append((v, mm.Vector3f(*np.nextafter(point, toward))))
        for v, point in moves:
            candidate.points[v] = point
        candidate.invalidateCaches()
        coincident = mm.findCloseVertices(candidate, 0.)
        if coincident.count():
            item['adjacent_float_vertices'] = coincident.count()
            candidate = _separate_rounded_contacts(mesh, candidate, coincident, affected, mm)
    if (hits.count() or remaining.count()) and mm.findSelfCollidingTrianglesBS(mm.MeshPart(candidate)).count():
        raise ValueError('Разведение контактов создало пересечения.')
    return candidate


def stabilize_stl_contacts(source, mesh, info, mm, settings, tracker, report, folder):
    """Keep indexed connectivity across STL export at zero-width Boolean contacts."""
    from .reduction import vertex_displacement_bound
    audit = report.get('surface_union', report)
    item = audit['stl_contacts'] = {'accepted': False}
    try:
        contacts = mm.findCloseVertices(mesh, 0.)
        count = item['coincident_vertices'] = contacts.count()
        if not count:
            item['reason'] = 'unique_coordinates'
            return mesh, info
        tracker.update(95, 'Проверка связности при записи STL')
        if count > 8192:
            raise ValueError('Область соприкосновения слишком велика для локальной правки.')
        shell_sizes = sorted(r.count() for r in mm.MeshComponents.getAllComponents(mm.MeshPart(mesh)))
        with tempfile.TemporaryDirectory(prefix='contacts-', dir=folder) as temp:
            path = Path(temp)/'contacts.stl'
            # Equal coordinates already prove Blender will weld distinct
            # indices. Keep the optional before/after diagnostic inexpensive.
            if info['triangles'] < 10000:
                item['initial_stl_matches_indexed'], item['before_stl'] = _stl_connectivity(
                    mesh, path, mm, info, shell_sizes)
            affected = mm.getIncidentFaces(mesh.topology, contacts)
            candidate = None
            if count <= 64 and info['triangles'] >= 10000:
                try:
                    candidate = _separate_local_fans(mesh, contacts, mm, settings.quality_mm, time.monotonic()+3.)
                except (RuntimeError, MemoryError, ValueError) as exc:
                    item['local_screen_error'] = str(exc)
                item['local_fans'] = candidate is not None
            if candidate is None:
                candidate = _relax_contacts(mesh, mm, contacts, settings, item, affected)
            proof = item['displacement'] = vertex_displacement_bound(mesh, candidate, settings.quality_mm*.01)
            if not proof['verified'] or not _contact_faces_preserved(mesh, candidate, affected, mm):
                raise ValueError('Не подтверждены смещение и ориентация граней.')
            stable, item['after_stl'] = _stl_connectivity(candidate, path, mm, info, shell_sizes)
            if not stable:
                raise ValueError('Связность при повторном чтении STL различается.')
            if audit.get('method') == 'verified_seams':
                from .surface_recovery import check_surface
                check = item['fidelity'] = {}
                check_surface(source, candidate, mm, settings.quality_mm, report['acceleration'], check)
            else:
                check = item['fidelity'] = surface_fidelity(source, candidate, mm, settings.quality_mm,
                                                           report['acceleration'])
            if not check['accepted']:
                raise ValueError('Наружная поверхность вышла за допуск.')
        item['accepted'] = True
        return candidate, dict(info, signed_volume_mm3=candidate.volume())
    except (OSError, ValueError, RuntimeError, MemoryError) as exc:
        item['reason'] = str(exc)
        if item.get('coincident_vertices'):
            item['warning'] = 'В местах касания связность при экспорте в STL может измениться. '+str(exc)
            report['warnings'].append(item['warning'])
        return mesh, info


def _clean(mesh, mm, settings, tracker, audit, folder, deadline, *, seam_repair=None):
    from .engine import diagnostics, repair_reconstruction_intersections, valid
    if not mesh.topology.isClosed() or not mesh.topology.checkValidity():
        raise ValueError('После объединения остались открытые или некорректные стыки.')
    regions = mm.MeshComponents.getAllComponents(mm.MeshPart(mesh))
    keep = mm.FaceBitSet()
    positive = [region for region in regions if mesh.volume(region) > 0]
    discard_small = settings.remove_small_shells and any(region.count() >= 50 for region in positive)
    for region in positive:
        if (not discard_small or region.count() >= 50 or
                (settings.limit_shell_size and mesh.computeBoundingBox(region).diagonal() > 2*settings.quality_mm)):
            keep |= region
    if not keep.count():
        raise ValueError('Нет сохраняемых замкнутых тел.')
    if keep.count() != mesh.topology.numValidFaces():
        mesh = mesh.cloneRegion(keep)
    if discard_small and settings.limit_shell_size and any(r.count() < 50 for r in positive):
        # Long, paper-thin Boolean fragments can be larger than the
        # diameter limit. Only discard them when the larger surface
        # already represents the sampled patch within half the tolerance.
        from .surface_recovery import _supported_core
        check = {}
        mesh = _supported_core(mesh, mm, settings, check, audit['acceleration'])
        if check.get('redundant_fragments'):
            audit.setdefault('supported_fragments', []).append(check)
    geometry = {}
    info = diagnostics(mesh, mm, geometry=geometry)
    collisions = info['self_intersecting_faces']
    reference = mesh
    if collisions > 64 and seam_repair is not None:
        # The short float-roundoff relaxation below only handles small contact
        # sets. Try the local edge and patch solver before eight global retries.
        resolved = seam_repair(mesh, geometry['collisions'])
        if resolved is not None:
            return resolved
    if 0 < collisions <= 256:
        edits = {'warnings': [], 'acceleration': audit['acceleration']}
        mesh, info = repair_reconstruction_intersections(mesh, info, mm, settings, tracker, edits, lambda _: None,
                                                       initial_collisions=geometry['collisions'],
                                                       try_roundoff_repair=True, deadline=deadline,
                                                       stage='Исправление пересечений после Boolean')
        audit.setdefault('rounding_repairs', []).append(edits['reconstruction_local_repair'])
        if 0 < info['self_intersecting_faces'] <= 64:
            from .boolean_seams import repair_boolean_residual
            mesh, info, extra = repair_boolean_residual(reference, mesh, info, mm, settings.quality_mm,
                                                       audit['acceleration'], folder, deadline)
            audit.setdefault('seam_repairs', []).append(extra)
    if not valid(info):
        if 0 < collisions <= 64 and seam_repair is not None:
            # Start from the Boolean, never compound unsuccessful relaxations.
            resolved = seam_repair(reference, geometry['collisions'])
            if resolved is not None:
                return resolved
        raise ValueError(f"После проверки осталось пересекающихся граней: {info['self_intersecting_faces']}.")
    if info['components'] > 1:
        # Inside tests are valid after the complete collision check. Disjoint solids survive.
        kept = []
        drop = mm.FaceBitSet()
        for region in sorted(mm.MeshComponents.getAllComponents(mm.MeshPart(mesh)),
                             key=mesh.volume, reverse=True):
            box = mesh.computeBoundingBox(region)
            if any(outer_box.contains(box) and mm.isNonIntersectingInside(
                    mm.MeshPart(mesh, region), mm.MeshPart(mesh, outer)) for outer, outer_box in kept):
                drop |= region
                continue
            kept.append((region, box))
        if drop.count():
            mesh = mesh.cloneRegion(mesh.topology.getValidFaces()-drop)
            info = diagnostics(mesh, mm)
            if not valid(info):
                raise ValueError('Проверка внешних оболочек не пройдена.')
    return mesh, info


def _clean_boolean(raw, reference, operands, mm, settings, tracker, report, step, folder, deadline):
    """Use the same verified local recovery on a solid, a union or an outer hull."""
    from .surface_recovery import recover_union

    def repair(candidate, hits):
        check = step['seams'] = {'accepted': False, 'initial_intersecting_faces': hits.count()}
        try:
            return recover_union(reference, operands, candidate, mm, settings, tracker, report, deadline, check,
                                 initial_collisions=hits)
        except (ValueError, RuntimeError, MemoryError) as exc:
            check['reason'] = str(exc)
            return None

    return _clean(raw, mm, settings, tracker, report['surface_union'], folder, deadline,
                  seam_repair=None if settings.strict_tolerance else repair)


def decimate_endpoints(part, mm, q, *, region=None, scale=1.):
    """Produce a trial only. Callers verify it against their own reference."""
    candidate = mm.Mesh(part)
    params = mm.DecimateSettings()
    if region is not None:
        params.region = region
    params.optimizeVertexPos = False
    params.maxError, params.tinyEdgeLength = .1*q*scale, .025*q*scale
    params.angleWeightedDistToPlane, params.stabilizer, params.maxAngleChange = True, 1e-6, -1
    mm.decimateMesh(candidate, params)
    candidate.pack()
    return candidate


def _condition_operand(part, mm, q, *, region=None, scale=1., limit=.5, audit=None):
    from .engine import same_closed_surface_topology, topology_info
    candidate = decimate_endpoints(part, mm, q, region=region, scale=scale)
    after = topology_info(candidate, mm)
    measured = math.sqrt(mm.findMaxDistanceSq(mm.MeshPart(part), mm.MeshPart(candidate)))
    compatible = (after['closed'] and after['topology_valid'] and
                  same_closed_surface_topology(topology_info(part, mm), after))
    if audit is not None:
        audit.update(triangles=after['triangles'], topology_preserved=compatible, scale=scale,
                     distance_mm=measured, limit_mm=limit*q)
    if compatible and math.isfinite(measured) and measured <= limit*q:
        return candidate, measured
    return part, None


def _retry_operand(original, part, mm, settings, tracker, report, operand, folder, deadline):
    """Try a different edge ordering on just the failed operand, starting from its original."""
    from .adaptive import check_deadline, retry
    from .engine import DENSE_MESH_FACES
    first = operand.get('conditioning')
    q = settings.quality_mm
    if (not first or not first['topology_preserved'] or first['triangles'] >= operand['triangles']
            or operand['triangles'] >= DENSE_MESH_FACES or not first['distance_mm'] <= q):
        return None
    with retry(report, 'condition_operand', deadline) as (trial, stop):
        if trial is None:
            return None
        trial['operand'] = len(report['surface_union']['operands'])-1
        tracker.update(34, 'Повторная подготовка повреждённой оболочки')
        try:
            # Increase the *internal* QEM scale when tiny edges survived. When
            # close to q, reduce it instead. Never compound the two decimations.
            scale = 1.5 if first['distance_mm'] <= .75*q else .75
            prepared, distance = _condition_operand(original, mm, q, scale=scale, limit=.75, audit=trial)
            if distance is None or trial['triangles'] >= operand['triangles']:
                trial['reason'] = 'conditioning_rejected'
                return None
            if trial['triangles'] == part.topology.numValidFaces() and distance == operand['conditioning_distance_mm']:
                trial['reason'] = 'unchanged_conditioning'
                return None
            check_deadline(stop)
            candidate = _exact(prepared, 'union', mm, folder, stop)
            check_deadline(stop)
            candidate, info = _clean_boolean(candidate, original, original, mm, settings, tracker, report,
                                               trial, folder, stop)
            check_deadline(stop)
            if trial.get('seams', {}).get('accepted'):
                operand['verified_seams'] = True
            trial['accepted'] = True
            operand['adaptive_conditioning'] = True
            return candidate, info
        except (ValueError, RuntimeError, OSError, MemoryError, subprocess.TimeoutExpired) as exc:
            trial['reason'] = str(exc)
            return None


def _repair_operand(part, mm, settings, tracker, report, operand, folder, deadline, multiple, *, restore=False):
    # Positive-winding union can produce sub-float slivers in a folded solid.
    # Its exterior facets are a second representation of this operand. Keep the
    # other operands untouched and verify the rebuilt assembly against the source.
    original = part
    if not settings.strict_tolerance and not restore:
        operand['conditioning'] = {}
        part, operand['conditioning_distance_mm'] = _condition_operand(part, mm, settings.quality_mm,
                                                                      audit=operand['conditioning'])
    operand.setdefault('attempts', [])
    first = operand.get('conditioning') if not restore else None
    if multiple and first and part is not original and first['triangles'] < operand['triangles']:
        # Endpoint collapses can already remove the folded patch. A closed,
        # oriented operand without crossings needs no separate exact union.
        from .engine import diagnostics, valid
        info = diagnostics(part, mm)
        if valid(info) and info['components'] == 1:
            operand['early_conditioning'] = True
            operand['attempts'].append({'operation': 'checked_conditioning', 'accepted': True})
            return part, info
    # A useful reduction narrowly failed the internal half-step test. Try
    # another preparation before paying for an unconditioned arrangement.
    early = first is not None and .5*settings.quality_mm < first['distance_mm'] <= .75*settings.quality_mm
    if early:
        recovered = _retry_operand(original, part, mm, settings, tracker, report, operand, folder, deadline)
        if recovered is not None:
            operand['early_conditioning'] = True
            operand['attempts'].append({'operation': 'reconditioned_union', 'accepted': True})
            return recovered
    for operation in (('union', 'exterior') if multiple else ('union',)):
        item = {'operation': operation}
        operand['attempts'].append(item)
        try:
            candidate = _exact(part, operation, mm, folder, deadline)
            candidate, info = _clean_boolean(candidate, original, original, mm, settings, tracker, report,
                                               item, folder, deadline)
        except (RuntimeError, ValueError) as exc:
            item.update(accepted=False, reason=str(exc))
            if operation == 'union' and not early and not restore:
                recovered = _retry_operand(original, part, mm, settings, tracker, report, operand, folder, deadline)
                if recovered is not None:
                    operand['attempts'].append({'operation': 'reconditioned_union', 'accepted': True})
                    return recovered
            if operation == 'union' and multiple:
                continue
            raise
        item['accepted'] = True
        if item.get('seams', {}).get('accepted'):
            operand['verified_seams'] = True
        return candidate, info


def _verified_overlap_volume(operand, after, original_volume, slack, audit):
    """Only for a verified positive-winding arrangement of the unchanged operand."""
    if (after['components'] != 1 or not operand.get('verified_seams') or
            operand.get('conditioning_distance_mm') is not None):
        return False
    for attempt in operand.get('attempts', []):
        seams = attempt.get('seams', {})
        if (attempt.get('operation') != 'union' or not attempt.get('accepted') or
                not seams.get('accepted') or not seams.get('surface', {}).get('accepted')):
            continue
        occupancy = seams.get('occupancy', {})
        if occupancy.get('overlap_samples', 0) < 64:
            continue
        lost = original_volume - after['signed_volume_mm3']
        estimate = occupancy['overlap_mm3']
        error = 3*occupancy['overlap_std_error_mm3']
        # Require significant double coverage and agreement with the
        # independently measured loss, capped by the normal volume budget.
        if not (0 < error < min(slack, estimate) and abs(lost-estimate) <= error):
            continue
        audit.update(volume_check='verified_winding_overlap', excess_volume_mm3=lost,
                     measured_overlap_mm3=estimate, overlap_limit_mm3=error)
        return True
    return False


def _verify_overlap(union, hull, raw_hull, mm, original_volume, slack, q, audit, *,
                    repaired_seams=False, acceleration=None, deadline=math.inf):
    """Cross-check two definitions of the solid before discounting multiply covered volume."""
    from .engine import same_closed_surface_topology, valid
    from .reduction import vertex_displacement_bound
    candidate, after = union
    exterior, reference = hull
    volume = reference['signed_volume_mm3']
    difference = abs(volume - after['signed_volume_mm3'])
    audit.update(accepted=False, input_volume_mm3=original_volume, union_volume_mm3=after['signed_volume_mm3'],
                 exterior_volume_mm3=volume, difference_mm3=difference, limit_mm3=slack)
    if (not valid(reference) or not valid(after) or reference['components'] != 1
            or not same_closed_surface_topology(reference, after)
            or max(volume, after['signed_volume_mm3']) >= original_volume - slack or difference > slack):
        return False
    # The cost of fixing float32 seams and the distance between the two
    # independent results must fit in the same tolerance budget.
    movement = 0.
    if raw_hull is not exterior:
        proof = audit['hull_cleanup'] = vertex_displacement_bound(raw_hull, exterior, .5*q)
        if (repaired_seams and proof.get('reason') == 'topology_changed'
                and raw_hull.topology.isClosed() and raw_hull.topology.checkValidity()):
            from .reduction import verify_retriangulation_bound
            proof = audit['hull_cleanup'] = verify_retriangulation_bound(
                raw_hull, exterior, .5*q, mm, acceleration, deadline)
        if not proof['verified']:
            return False
        movement = float(proof['upper_bound_mm'])
    distance = math.sqrt(mm.findMaxDistanceSq(mm.MeshPart(candidate), mm.MeshPart(exterior)))
    audit.update(distance_mm=distance, limit_mm=q, accepted=math.isfinite(distance) and distance + movement <= q)
    return audit['accepted']


def _join_sheets(mesh, source, regions, volumes, mm, settings, tracker, report, folder, deadline):
    """Join the two reconstructed layers on working copies, with a source check."""
    from .adaptive import check_deadline
    from .engine import same_closed_surface_topology, topology_info
    audit = report['surface_union']
    attempt = {'method': 'shared_sheets', 'accepted': False, 'operands': [], 'joins': []}
    audit['attempts'].append(attempt)
    q = settings.quality_mm
    layers = report['orientation']['shared_sheets']['layer_bodies']
    parts = []
    try:
        for i, region in enumerate(regions):
            check_deadline(deadline)
            tracker.update(33+6*i/len(regions), 'Подготовка тел с общей поверхностью')
            part = mesh.cloneRegion(region)
            item = {'triangles_before': region.count()}
            attempt['operands'].append(item)
            if not part.volume() > 0:
                raise ValueError('Оболочка не ограничивает объём.')
            if region.count() > 512 and settings.simplify_curved:
                part, _ = _condition_operand(part, mm, q, scale=3., audit=item)
            before = topology_info(part, mm)
            part, info = _clean(part, mm, settings, tracker, audit, folder, deadline)
            if not same_closed_surface_topology(before, info):
                raise ValueError('Изменилась топология отдельного тела.')
            parts.append(part)
        # Coincident sheets create zero-length Boolean edges in float32.
        # Shift only the participating solids, from the same origin on retry.
        slack = max(5e-5*sum(volumes), mesh.area()*q)
        for fraction in (.08, .15):
            check_deadline(deadline)
            join = {'offset_mm': fraction*q, 'accepted': False}
            attempt['joins'].append(join)
            try:
                tracker.update(40, 'Объединение тел с общей поверхностью')
                moved = parts.copy()
                for i in range(1, layers):
                    direction = mm.Vector3f(math.cos(i*2.4), math.sin(i*2.4), .75 if i % 2 else -.75)
                    moved[i] = mm.Mesh(parts[i])
                    moved[i].transform(mm.AffineXf3f.translation(direction*(fraction*q/1.25)))
                params = mm.UniteManyMeshesParams()
                params.mergeOnFail = params.forceCut = params.useRandomShifts = False
                params.progressCb = lambda _: time.monotonic() < deadline
                raw = mm.uniteManyMeshes(mm.std_vector_Mesh_const_ptr(moved), params)
                check_deadline(deadline)
                # Collapse zero-length edges and tiny slivers before local
                # intersection repair. Keep genus and component count.
                seam = None
                if not settings.simplify_curved:
                    seam = mm.findDegenerateFaces(mm.MeshPart(raw)) | mm.findSelfCollidingTrianglesBS(mm.MeshPart(raw))
                candidate, distance = _condition_operand(raw, mm, q, scale=.5, region=seam)
                join['seam_distance_mm'] = distance
                candidate, info = _clean(candidate, mm, settings, tracker, audit, folder, deadline)
                if not max(volumes)-slack <= info['signed_volume_mm3'] <= sum(volumes)+slack:
                    raise ValueError('Объём объединения вышел за границы объёмов операндов.')
                check_deadline(deadline)
                fidelity = surface_fidelity(source, candidate, mm, q, audit['acceleration'])
                join['fidelity'] = fidelity
                if not fidelity['accepted']:
                    raise ValueError('Наружная поверхность не прошла проверку допуска.')
                join['accepted'] = attempt['accepted'] = True
                return candidate, info
            except (RuntimeError, ValueError) as exc:
                join['reason'] = str(exc)
    except (RuntimeError, ValueError, OSError, MemoryError, subprocess.TimeoutExpired) as exc:
        attempt['reason'] = str(exc)
    return None, None


def _review_candidate(references, source, candidate, info, attempt, check, mm, q, folder, deadline, acceleration):
    """Never keep a partial operand, a hidden missing shell or a non-exportable hull."""
    from .surface_recovery import check_occupancy, check_surface
    from .transfer import indexable
    if (not indexable(candidate, mm) or mm.findCloseVertices(candidate, 0.).any()
            or time.monotonic() >= deadline):
        return
    hull = attempt.get('contact_hull')
    if hull is not None:
        surface = hull['surface']
    else:
        surface = attempt.setdefault('review_surface', {})
        check_surface(source, candidate, mm, q, acceleration, surface, deadline)
        if not check_occupancy(source, candidate, mm, q, attempt.setdefault('occupancy', {}), deadline):
            return
        sizes = sorted(r.count() for r in mm.MeshComponents.getAllComponents(mm.MeshPart(candidate)))
        with tempfile.TemporaryDirectory(prefix='review-', dir=folder) as tmp:
            stable, attempt['stl'] = _stl_connectivity(candidate, Path(tmp)/'check.stl', mm, info, sizes)
            if not stable:
                return
    peak = max(surface['max_mm'], check['result_to_operands_mm'], check['exterior_to_result_mm'])
    if not math.isfinite(peak) or peak <= q:
        return
    prior = references.get('review')
    if not prior or peak < prior[2]['max_mm']:
        references['review'] = candidate, info, dict(surface, max_mm=peak, level='OVER', accepted=False,
                                                     bound_valid=False, method=attempt['method'], attempt_index=attempt.get('index'))


def repair_assembly(mesh, info, mm, settings, tracker, report, emit, folder, source=None, references=None, *, supported_rims=False, _group=False):
    from .engine import DENSE_MESH_FACES, Progress, clean_json, valid
    started = time.monotonic()
    # Allow a large arrangement to finish verifying an already constructed
    # solid. A second full arrangement still shares the same job deadline.
    single_budget = 120. if info['triangles'] >= 250000 else 60.
    seconds = min(settings.union_max_seconds, single_budget) if info['components'] == 1 else settings.union_max_seconds
    deadline = started + seconds
    item = report['surface_union'] = {'accepted': False, 'components': info['components'], 'attempts': [],
                                      'operands': [], 'time_budget_seconds': seconds, 'acceleration': report['acceleration']}
    ordered = None
    n = info['components']
    if (n > 1 and not _group and not supported_rims and settings.union_max_seconds > 0
            and report.get('orientation', {}).get('method') != 'shared_sheets'):
        from .assembly import inventory, isolated
        from meshlib import mrmeshnumpy as mn
        if mesh.topology.faceSize() != mesh.topology.numValidFaces():
            mesh = mm.Mesh(mesh)
            mesh.pack()
        labels, blocks, _ = inventory(mesh, mm, settings.quality_mm)
        item['graph'] = dict(expansion_mm=2*settings.quality_mm, groups=len(blocks),
                             largest=max(map(len, blocks)), sizes=list(map(len, blocks[:128])))
        if len(blocks) > 1:
            tracker.update(32, 'Ремонт независимых групп')
            try:
                combined = isolated(mesh, labels, blocks, mm, settings, folder, deadline, item)
            except (ValueError, RuntimeError, MemoryError, OSError) as exc:
                item['group_fallback'] = str(exc)
                combined = None
            if combined is not None:
                item.update(accepted=True, method='independent_groups', elapsed_seconds=time.monotonic()-started)
                for sub in item['group_results']:
                    if sub.get('method') == 'verified_seams':
                        item['method'] = 'verified_seams'
                    item['operands'].extend(sub.get('operands', []))
                    if sub.get('method') == 'preserved':
                        item['operands'].extend(dict(self_intersecting_faces=0, has_self_intersection=False)
                                                for _ in range(min(128, sub['size'])))
                report['algorithm'] = 'surface_solid_union'
                tracker.checkpoint({'surface_union': clean_json(item)})
                return combined
        if n*((info['triangles']+7)//8) <= 128*1024**2:
            ordered = [mn.faceBitSetFromBools(labels == i) for i in range(n)]
    # MeshLib represents each region with a face bitset. Bound their combined storage.
    if info['components'] * ((info['triangles']+7)//8) > 128*1024**2 or settings.union_max_seconds <= 0:
        item['reason'] = 'assembly_work_budget'
        return None, None
    tracker.update(32, 'Проверка отдельных тел')
    single = info['components'] == 1
    if (single and not settings.strict_tolerance and not supported_rims and
            256 < (info.get('self_intersecting_faces') or 0) <= 50000 and info['triangles'] < DENSE_MESH_FACES):
        from .surface_recovery import repair_fine_contacts
        contacts = item['fine_contacts'] = {'accepted': False}
        try:
            hits = mm.findSelfCollidingTrianglesBS(mm.MeshPart(mesh))
            fine = repair_fine_contacts(mesh, hits, mm, settings, tracker, report, deadline, contacts)
            if fine is not None:
                item.update(accepted=True, method='verified_seams', elapsed_seconds=time.monotonic()-started)
                report['algorithm'] = 'surface_solid_union'
                tracker.checkpoint({'surface_union': clean_json(item)})
                return fine
        except (ValueError, RuntimeError, MemoryError, TimeoutError) as exc:
            contacts['reason'] = str(exc)
    regions = [mesh.topology.getValidFaces()] if single else ordered or mm.MeshComponents.getAllComponents(mm.MeshPart(mesh))
    volumes = [abs(mesh.volume(region)) for region in regions]
    if source is not None and report.get('orientation', {}).get('method') == 'shared_sheets':
        result, checked = _join_sheets(mesh, source, regions, volumes, mm, settings, tracker, report, folder, deadline)
        if result is not None:
            item.update(accepted=True, method='shared_sheets', elapsed_seconds=time.monotonic()-started)
            report['algorithm'] = 'surface_solid_union'
            tracker.checkpoint({'surface_union': clean_json(item)})
            return result, checked
    parts = []
    overlap = None
    routes = ('repair_operands', 'restore_operands', 'exterior_arrangement')
    # One arrangement processes every fold and contact at once. Avoid a
    # sequence of exact subprocesses on a highly entangled contact graph.
    split = report.get('union_attempt', {})
    if (not single and not supported_rims and not settings.strict_tolerance and
            split.get('pairs_inside_shell', 0) and split.get('pairs_between_shells', 0) and
            report.get('orientation', {}).get('method') != 'shared_sheets'):
        colliding = mm.findSelfCollidingTrianglesBS(mm.MeshPart(mesh), regionMap=
                                                    mm.MeshComponents.getAllComponentsMap(mm.MeshPart(mesh))[0])
        damaged_count = sum((colliding & region).any() for region in regions)
        item['damaged_operands'] = damaged_count
        if damaged_count >= 3:
            routes = ('exterior_arrangement', 'repair_operands', 'restore_operands')
            item['schedule'] = 'joint_arrangement'
    failed = []
    # A failed contact adjustment must leave the original route available
    # with exactly the same deadline. Never retry an unchanged arrangement.
    routes = list(routes)
    for route in routes:
        if route == 'restore_operands':
            restore = [i for i, op in enumerate(item['operands']) if op.get('early_conditioning')]
            if failed or not restore or len(parts) != len(regions):
                continue
        if route == 'exterior_arrangement':
            if supported_rims:
                break  # The caller tracks exposed cap faces in the full arrangement.
            parts.clear()
        after = None
        attempt = {'method': route, 'accepted': False, 'index': len(item['attempts'])}
        item['attempts'].append(attempt)
        try:
            if time.monotonic() >= deadline:
                raise TimeoutError('Исчерпан бюджет времени поверхностного объединения.')
            if route == 'repair_operands':
                for index, region in enumerate(regions):
                    if time.monotonic() >= deadline:
                        raise TimeoutError('Исчерпан бюджет времени поверхностного ремонта.')
                    part = mesh.cloneRegion(region)
                    if not part.topology.isClosed() or part.volume() == 0:
                        raise ValueError('Оболочка не ограничивает объём.')
                    if part.volume() < 0:
                        part.topology.flipOrientation()
                    triangles = region.count()
                    count = info.get('self_intersecting_faces') if single else None
                    if count is not None:
                        damaged = count > 0
                    elif single and info.get('has_self_intersection') is not None:
                        damaged = info['has_self_intersection']
                    elif triangles >= DENSE_MESH_FACES:
                        damaged = mm.findSelfCollidingTriangles(mm.MeshPart(part), outCollidingPairs=None)
                    else:
                        count = mm.findSelfCollidingTrianglesBS(mm.MeshPart(part)).count()
                        damaged = count > 0
                    operand = {'triangles': triangles, 'self_intersecting_faces': count if damaged else 0,
                               'has_self_intersection': damaged, 'collision_check': 'first_hit' if count is None else 'counted'}
                    item['operands'].append(operand)
                    if damaged:
                        # Inner repairs have their own 0..100 progress. Do not
                        # advance the entire job past the subsequent union.
                        def progress(event, index=index):
                            fraction = (index + event['percent']/100)/len(regions)
                            tracker.update(33 + 7*fraction, f"Тело {index+1}/{len(regions)}. {event['stage']}")

                        local = Progress(progress)
                        local.update(0, 'Исправление повреждённой оболочки')
                        if failed:
                            operand['deferred_to_group'] = True
                            parts.append(None)
                            continue
                        try:
                            part, checked = _repair_operand(part, mm, settings, local, report, operand, folder,
                                                            deadline, not single)
                        except (RuntimeError, ValueError, OSError) as exc:
                            operand.update(failed=True, reason=str(exc))
                            failed.append(index)
                            parts.append(None)
                            continue
                        if single:
                            after = checked
                    parts.append(part)
                if failed:
                    attempt['failed_operands'] = failed
                    attempt['retained_operands'] = sum(part is not None for part in parts)
                    raise ValueError(item['operands'][failed[0]]['reason'])
            elif route == 'restore_operands':
                # The accelerated operand was sound in isolation but the combined
                # result failed. Keep all other solids and restore the old path.
                for i in restore:
                    operand = item['operands'][i]
                    operand.pop('verified_seams', None)
                    part = mesh.cloneRegion(regions[i])
                    if part.volume() < 0:
                        part.topology.flipOrientation()
                    parts[i], checked = _repair_operand(part, mm, settings, tracker, report, operand, folder,
                                                         deadline, not single, restore=True)
                    operand.update(adaptive_conditioning=False, restored_original=True)
                    if single:
                        after = checked
            if route != 'exterior_arrangement':
                if len(parts) == 1:
                    candidate = parts[0]
                else:
                    tracker.update(40, 'Булево объединение исправленных тел')
                    params = mm.UniteManyMeshesParams()
                    params.mergeOnFail = params.forceCut = params.useRandomShifts = False
                    params.progressCb = lambda _: time.monotonic() < deadline
                    if len(parts) >= 3:
                        joined = mm.Mesh()
                        for part in parts:
                            joined.addMesh(part)
                        try:
                            candidate = _exact(joined, 'manifold', mm, folder, deadline)
                            attempt['boolean'] = 'manifold_tree'
                        except (ValueError, RuntimeError, OSError) as exc:
                            attempt['manifold_fallback'] = str(exc)
                            candidate = mm.uniteManyMeshes(mm.std_vector_Mesh_const_ptr(parts), params)
                    else:
                        candidate = mm.uniteManyMeshes(mm.std_vector_Mesh_const_ptr(parts), params)
            else:
                tracker.update(40, 'Построение точной наружной поверхности')
                exterior = {}
                operands = mesh
                if (references and 'crossings' in references and not settings.strict_tolerance
                        and not settings.preserve_cavities and not supported_rims and not single):
                    from .folds import join_contacts
                    crossings = references.pop('crossings')
                    operands = join_contacts(mesh, crossings, mm, settings.quality_mm,
                                             attempt.setdefault('contact_planes', {}))
                    if operands is not mesh:
                        routes.append('exterior_arrangement')
                candidate = _exact(operands, 'exterior', mm, folder, deadline, exterior)
                del operands
                if (exterior and not settings.strict_tolerance and overlap is None
                        and report.get('orientation', {}).get('method') != 'shared_sheets'):
                    from .contact_hull import recover
                    tracker.update(42, 'Разделение пересекающихся стенок')
                    candidate, after, exterior_mesh = recover(
                        mesh, mm, settings, item['acceleration'], folder, deadline,
                        attempt.setdefault('contact_hull', {}), **exterior)
                del exterior
            raw_hull = candidate if route == 'exterior_arrangement' and overlap is not None else None
            compare_source = supported_rims or report.get('orientation', {}).get('method') == 'shared_sheets'
            original = source if source is not None and compare_source else mesh
            verified_parts = route != 'exterior_arrangement' and any(op.get('verified_seams') for op in item['operands'])
            if after is None:
                candidate, after = _clean_boolean(candidate, original, mesh, mm, settings, tracker, report,
                                                   attempt, folder, deadline)
            repaired_seams = attempt.get('seams', {}).get('accepted', False)
            if (supported_rims or (verified_parts and not single)) and not repaired_seams:
                from .surface_recovery import recover_union
                if 'seams' in attempt:
                    attempt['rejected_seams'] = attempt.pop('seams')
                candidate, after = recover_union(original, mesh, candidate, mm, settings, tracker,
                                                  report, deadline, attempt.setdefault('seams', {}), checked=after)
                repaired_seams = True
            verified_overlap = False
            # Signed volume can double-count a folded operand. Use its actual
            # solid volume only after its shape and occupancy have both passed.
            bounds = volumes
            if verified_parts and not single:
                bounds = [part.volume() if op.get('verified_seams') else vol
                          for part, op, vol in zip(parts, item['operands'], volumes)]
            slack = max(5e-5*sum(bounds), mesh.area()*settings.quality_mm)
            if (single and route == 'repair_operands' and not settings.strict_tolerance
                    and valid(after) and after['signed_volume_mm3'] < volumes[0]-slack):
                verified_overlap = _verified_overlap_volume(item['operands'][0], after, volumes[0], slack, attempt)
            if raw_hull is not None and after['signed_volume_mm3'] < volumes[0]-slack:
                # Signed volume counts a self-overlap twice. Cross-check the
                # positive-winding union against the normal outer hull fallback.
                from .adaptive import check_deadline, retry
                with retry(report, 'verify_overlap_volume', deadline) as (trial, stop):
                    if trial is not None:
                        verified_overlap = _verify_overlap(
                            overlap, (candidate, after), raw_hull, mm, volumes[0], slack, settings.quality_mm,
                            trial, repaired_seams=repaired_seams, acceleration=item['acceleration'], deadline=stop)
                        check_deadline(stop)
                        if verified_overlap:
                            candidate, after = overlap
                            # The hull's audit belongs to the second solution.
                            repaired_seams = False
                            verified_parts = item['operands'][0].get('verified_seams', False)
            if not verified_overlap and not max(bounds)-slack <= after['signed_volume_mm3'] <= sum(bounds)+slack:
                if (single and route != 'exterior_arrangement'
                        and item['operands'][0]['has_self_intersection'] and valid(after)
                        and after['components'] == 1 and after['signed_volume_mm3'] < volumes[0]-slack):
                    overlap = candidate, after
                raise ValueError('Объём объединения вышел за границы объёмов операндов.')
            check = attempt['fidelity'] = (attempt['seams']['surface']['vertices'] if repaired_seams else
                                            surface_fidelity(original, candidate, mm, settings.quality_mm, item['acceleration']))
            # Keep the ordinary fast acceptance path. For an isolated miss
            # reuse the closed candidate instead of redoing a whole assembly.
            if (not check['accepted'] and valid(after) and not settings.strict_tolerance
                    and not compare_source and not verified_overlap and 'contact_hull' not in attempt
                    and max(check['result_to_operands_mm'], check['exterior_to_result_mm']) <= 2*settings.quality_mm
                    and check['exterior_over_tolerance'] <= 64
                    and not (route == 'repair_operands' and any(op.get('early_conditioning') for op in item['operands']))):
                from .surface_recovery import recover_union
                seam = attempt['seams'] = {'before': check}
                try:
                    fitted, fitted_info = recover_union(original, mesh, candidate, mm, settings, tracker,
                                                         report, deadline, seam, checked=after)
                    if not max(bounds)-slack <= fitted_info['signed_volume_mm3'] <= sum(bounds)+slack:
                        raise ValueError('Правка стыков изменила объём сборки.')
                except (RuntimeError, ValueError, MemoryError, TimeoutError) as exc:
                    seam.update(accepted=False, reason=str(exc))
                else:
                    candidate, after = fitted, fitted_info
                    check = attempt['fidelity'] = seam['surface']['vertices']
                    repaired_seams = True
            hull = attempt.get('contact_hull', {}).get('surface', {})
            if not check['accepted'] or not valid(after) or hull.get('level') == 'OVER':
                if (references is not None and valid(after) and not compare_source and not settings.strict_tolerance
                        and not settings.preserve_cavities and not settings.request_voxel_fallback):
                    _review_candidate(references, mesh, candidate, after, attempt, check, mm,
                                      settings.quality_mm, folder, deadline, item['acceleration'])
                if valid(after) and source is not None:
                    _test_larger_step(source, candidate, check, mm, settings, report, deadline)
                raise ValueError('Наружная поверхность не прошла проверку допуска.')
            adaptive = route != 'exterior_arrangement' and any(op.get('adaptive_conditioning') for op in item['operands'])
            if (adaptive or verified_overlap) and source is not None:
                from .adaptive import measure_exterior
                measured = measure_exterior(source, candidate, mm, settings.quality_mm, report, 'before_reduction')
                if measured is None:
                    raise ValueError('Суммарное отклонение от исходника превысило допуск.')
                item['source_deviation'] = measured
            item.update(accepted=True, method=route, elapsed_seconds=time.monotonic()-started)
            if 'contact_hull' in attempt:
                item['method'] = 'contact_hull'
                if references is not None:
                    references['exterior'] = exterior_mesh
            if repaired_seams or verified_parts:
                item['method'] = 'verified_seams'
            if adaptive:
                item['adaptive_conditioning'] = True
            if verified_overlap and not verified_parts:
                item['method'] = 'union_verified_by_exterior'
            attempt['accepted'] = True
            report['algorithm'] = 'surface_solid_union'
            tracker.checkpoint({'surface_union': clean_json(item)})
            emit(f"Поверхностное объединение завершено за {item['elapsed_seconds']:.1f} с.")
            return candidate, after
        except (RuntimeError, ValueError, OSError, MemoryError, subprocess.TimeoutExpired) as exc:
            attempt['reason'] = str(exc)
            emit(f'Поверхностное объединение ({route}): {exc}')
            tracker.checkpoint({'surface_union': clean_json(item)})
    item['elapsed_seconds'] = time.monotonic()-started
    return None, None
