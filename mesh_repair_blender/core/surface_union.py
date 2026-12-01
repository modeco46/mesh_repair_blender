"""Surface-first union of closed solids, including self-crossing operands."""
from pathlib import Path
import math
import os
import subprocess
import sys
import tempfile
import time

import numpy as np


def _exact(mesh, operation, mm, folder, deadline):
    from meshlib import mrmeshnumpy as mn
    # NumPy accessors expose slots; the solver must receive only valid indices.
    mesh = mm.Mesh(mesh)
    mesh.pack()
    with tempfile.TemporaryDirectory(prefix='arrangement-', dir=folder) as temp:
        root = Path(temp)
        np.save(root/'vertices.npy', mn.getNumpyVerts(mesh).astype(np.float64))
        np.save(root/'faces.npy', mn.getNumpyFaces(mesh.topology).astype(np.int64))
        del mesh
        if time.monotonic() >= deadline:
            raise TimeoutError('Исчерпан бюджет времени поверхностного объединения.')
        helper = str(Path(__file__).resolve().parents[1]/'surface_solver.py')
        cmd = [sys.executable, helper, str(root), operation]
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
        return mn.meshFromFacesVerts(np.load(root/'triangles.npy', allow_pickle=False),
                                     np.load(root/'points.npy', allow_pickle=False))


def surface_fidelity(source, candidate, mm, quality, acceleration):
    from .deviation import source_deviation
    reverse = math.sqrt(mm.findMaxDistanceSqOneWay(mm.MeshPart(source), mm.MeshPart(candidate)))
    measured = source_deviation(source, candidate, mm, quality, None, acceleration)
    return {'result_to_operands_mm': reverse, 'exterior_to_result_mm': measured['max_deviation_mm'],
            'exterior_over_tolerance': measured['vertices_over_quality'],
            'accepted': math.isfinite(reverse) and reverse <= quality and measured['vertices_over_quality'] == 0}


def _stl_connectivity(mesh, filename, mm, expected, shell_sizes):
    from .engine import diagnostics, valid
    mm.saveMesh(mesh, filename)
    restored = mm.loadMesh(filename)
    info = diagnostics(restored, mm)
    matches = valid(info) and all(info[k] == expected[k] for k in ('vertices', 'triangles', 'components'))
    if matches and len(shell_sizes) > 1:
        matches = shell_sizes == sorted(r.count() for r in mm.MeshComponents.getAllComponents(mm.MeshPart(restored)))
    return matches, info


def stabilize_stl_contacts(source, mesh, info, mm, settings, tracker, report, folder):
    """Keep indexed connectivity across STL export at zero-width Boolean contacts."""
    from .reduction import vertex_displacement_bound
    item = report['surface_union']['stl_contacts'] = {'accepted': False}
    try:
        contacts = mm.findCloseVertices(mesh, 0.)
        count = item['coincident_vertices'] = contacts.count()
        if not count:
            item['reason'] = 'unique_coordinates'
            return mesh, info
        tracker.update(95, 'Проверка связности Boolean при записи STL')
        shell_sizes = sorted(r.count() for r in mm.MeshComponents.getAllComponents(mm.MeshPart(mesh)))
        with tempfile.TemporaryDirectory(prefix='contacts-', dir=folder) as temp:
            path = Path(temp)/'contacts.stl'
            item['initial_stl_matches_indexed'], item['before_stl'] = _stl_connectivity(mesh, path, mm, info, shell_sizes)
            if count > 8192:
                raise ValueError('Область соприкосновения слишком велика для локальной правки.')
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
                if mm.findCloseVertices(candidate, 0.).count():
                    raise ValueError('Сохранились совпадающие координаты при записи в STL.')
            if (hits.count() or remaining.count()) and mm.findSelfCollidingTrianglesBS(mm.MeshPart(candidate)).count():
                raise ValueError('Разведение контактов создало пересечения.')
            proof = item['displacement'] = vertex_displacement_bound(mesh, candidate, settings.quality_mm*.01)
            if not proof['verified'] or any(mm.dot(mesh.dirDblArea(f), candidate.dirDblArea(f)) <= 0
                    for f in mm.getIncidentFaces(mesh.topology, contacts)):
                raise ValueError('Не подтверждены смещение и ориентация граней.')
            stable, item['after_stl'] = _stl_connectivity(candidate, path, mm, info, shell_sizes)
            if not stable:
                raise ValueError('Связность при повторном чтении STL различается.')
            check = item['fidelity'] = surface_fidelity(source, candidate, mm, settings.quality_mm, report['acceleration'])
            if not check['accepted']:
                raise ValueError('Наружная поверхность вышла за допуск.')
        item['accepted'] = True
        return candidate, dict(info, signed_volume_mm3=candidate.volume())
    except (OSError, ValueError, RuntimeError, MemoryError) as exc:
        item['reason'] = str(exc)
        if 'before_stl' in item:
            report['warnings'].append('В местах касания связность при экспорте в STL может измениться. '+str(exc))
        return mesh, info


def _clean(mesh, mm, settings, tracker, audit):
    from .engine import diagnostics, repair_reconstruction_intersections, valid
    if not mesh.topology.isClosed() or not mesh.topology.checkValidity():
        raise ValueError('Поверхность разомкнулась при переводе в координаты Blender.')
    regions = mm.MeshComponents.getAllComponents(mm.MeshPart(mesh))
    keep = mm.FaceBitSet()
    positive = [region for region in regions if mesh.volume(region) > 0]
    discard_small = settings.remove_small_shells and any(region.count() >= 50 for region in positive)
    for region in positive:
        if not discard_small or region.count() >= 50:
            keep |= region
    if not keep.count():
        raise ValueError('Нет сохраняемых замкнутых тел.')
    if keep.count() != mesh.topology.numValidFaces():
        mesh = mesh.cloneRegion(keep)
    info = diagnostics(mesh, mm)
    if 0 < info['self_intersecting_faces'] <= 256:
        edits = {'warnings': [], 'acceleration': audit['acceleration']}
        mesh, info = repair_reconstruction_intersections(mesh, info, mm, settings, tracker, edits, lambda _: None,
                                                       stage='Исправление пересечений после Boolean')
        audit.setdefault('rounding_repairs', []).append(edits['reconstruction_local_repair'])
    if not valid(info):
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


def _condition_operand(part, mm, q):
    from .engine import same_closed_surface_topology, topology_info
    candidate = mm.Mesh(part)
    params = mm.DecimateSettings()
    params.optimizeVertexPos = False
    params.maxError, params.tinyEdgeLength = .1*q, .025*q
    params.angleWeightedDistToPlane, params.stabilizer, params.maxAngleChange = True, 1e-6, -1
    mm.decimateMesh(candidate, params)
    candidate.pack()
    after = topology_info(candidate, mm)
    measured = math.sqrt(mm.findMaxDistanceSq(mm.MeshPart(part), mm.MeshPart(candidate)))
    if (after['closed'] and after['topology_valid'] and math.isfinite(measured) and measured <= .5*q and
            same_closed_surface_topology(topology_info(part, mm), after)):
        return candidate, measured
    return part, None


def repair_assembly(mesh, info, mm, settings, tracker, report, emit, folder):
    from .engine import clean_json, valid
    started = time.monotonic()
    deadline = started + settings.union_max_seconds
    item = report['surface_union'] = {'accepted': False, 'components': info['components'], 'attempts': [],
                                      'operands': [], 'acceleration': report['acceleration']}
    # MeshLib represents each region with a face bitset. Bound their combined storage.
    if info['components'] * ((info['triangles']+7)//8) > 128*1024**2 or settings.union_max_seconds <= 0:
        item['reason'] = 'assembly_work_budget'
        return None, None
    tracker.update(32, 'Проверка отдельных тел')
    regions = mm.MeshComponents.getAllComponents(mm.MeshPart(mesh))
    volumes = [abs(mesh.volume(region)) for region in regions]
    for route in ('repair_operands', 'exterior_arrangement'):
        parts = []
        attempt = {'method': route, 'accepted': False}
        item['attempts'].append(attempt)
        try:
            if time.monotonic() >= deadline:
                raise TimeoutError('Исчерпан бюджет времени поверхностного объединения.')
            if route == 'repair_operands':
                for region in regions:
                    part = mesh.cloneRegion(region)
                    if not part.topology.isClosed() or part.volume() == 0:
                        raise ValueError('Оболочка не ограничивает объём.')
                    if part.volume() < 0:
                        part.topology.flipOrientation()
                    damage = mm.findSelfCollidingTrianglesBS(mm.MeshPart(part)).count()
                    operand = {'triangles': region.count(), 'self_intersecting_faces': damage}
                    item['operands'].append(operand)
                    if damage:
                        tracker.update(34, 'Исправление повреждённой оболочки')
                        if not settings.strict_tolerance:
                            part, operand['conditioning_distance_mm'] = _condition_operand(part, mm, settings.quality_mm)
                        part = _exact(part, 'union', mm, folder, deadline)
                        part, _ = _clean(part, mm, settings, tracker, item)
                    parts.append(part)
                tracker.update(40, 'Булево объединение исправленных тел')
                params = mm.UniteManyMeshesParams()
                params.mergeOnFail = params.forceCut = params.useRandomShifts = False
                params.progressCb = lambda _: time.monotonic() < deadline
                candidate = mm.uniteManyMeshes(mm.std_vector_Mesh_const_ptr(parts), params)
            else:
                tracker.update(40, 'Построение точной наружной поверхности')
                candidate = _exact(mesh, 'exterior', mm, folder, deadline)
            candidate, after = _clean(candidate, mm, settings, tracker, item)
            slack = max(5e-5*sum(volumes), mesh.area()*settings.quality_mm)
            if not max(volumes)-slack <= after['signed_volume_mm3'] <= sum(volumes)+slack:
                raise ValueError('Объём объединения вышел за границы объёмов операндов.')
            check = attempt['fidelity'] = surface_fidelity(mesh, candidate, mm, settings.quality_mm, item['acceleration'])
            if not check['accepted'] or not valid(after):
                raise ValueError('Наружная поверхность не прошла проверку допуска.')
            item.update(accepted=True, method=route, elapsed_seconds=time.monotonic()-started)
            attempt['accepted'] = True
            report['algorithm'] = 'surface_solid_union'
            tracker.checkpoint({'surface_union': clean_json(item)})
            emit(f"Поверхностное объединение завершено за {item['elapsed_seconds']:.1f} с.")
            return candidate, after
        except (RuntimeError, ValueError, OSError, MemoryError, subprocess.TimeoutExpired) as exc:
            attempt['reason'] = str(exc)
            emit(f'Поверхностное объединение ({route}): {exc}')
            tracker.checkpoint({'surface_union': clean_json(item)})
        finally:
            parts.clear()
    item['elapsed_seconds'] = time.monotonic()-started
    return None, None
