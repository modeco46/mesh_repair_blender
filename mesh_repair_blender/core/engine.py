"""One-click repair. MeshLib owns the native, multithreaded geometry work."""
from dataclasses import asdict, dataclass, replace
from pathlib import Path
import json
import math
import os
import tempfile
import time
import numpy as np
from .compute import capabilities, component_ids, cuda_module
from .transfer import indexable
from . import audit as job_audit


DENSE_WINDING_VOXEL_LIMIT = 64_000_000
TIMING_PROBE_MIN_CELLS = 30_000_000
DENSE_MESH_FACES = 1_000_000
MAX_SIMPLIFICATION_VOLUME_CHANGE = .02
OUTPUT_FACE_BUDGET = 5_000_000
CLOSED_VDB_TRIAL_SECONDS = 45.


@dataclass(frozen=True)
class Settings:
    quality_mm: float = 0.02
    collapse_coplanar: bool = False
    coplanar_angle_deg: float = 1.0
    simplify_curved: bool = False
    strict_tolerance: bool = False
    weld_close_vertices: bool = False
    restore_sharp_edges: bool = True
    local_fix_max_faces: int = 200
    local_fix_fraction: float = .001
    remove_small_shells: bool = False
    disable_cuda: bool = False
    temp_directory: str = ''
    sharpening_fallback_max_seconds: float = 120.0
    union_max_seconds: float = 240.0
    voxel_warn_seconds: float = 600.0
    voxel_max_cells: float = 6e9  # Base budget for the voxel preflight.
    # Full-field retries are opt-in: CUDA kernels may not call back for minutes.
    accurate_winding_max_seconds: float = 0.0
    # A one-run request from the costly-fallback button, also available to CLI callers.
    request_voxel_fallback: bool = False
    voxel_policy: str = 'auto'  # standalone callers retain their established grid budgets
    voxelize_capped_relief: bool = False   # Rebuild the verified back on the freshly exported selection for this retry.
    production_resolution_mm: float = .01   # Used only for Check and the voxel cost estimate.
    extend_relief_base: bool = True
    request_plane: bool = False  # one explicit operation, never inherited from a previous job
    plane_already_offered: bool = False  # keep the ordinary Repair button available after the prompt
    preserve_cavities: bool = False
    local_voxel_patch: bool = False
    # Older standalone callers explicitly requested the face-count filter.
    # Blender enables the physical size bound by default.
    limit_shell_size: bool = False
    purpose: str = 'print'
    simplify_factor: float = 1.

    def validate(self):
        if self.purpose not in ('print', 'detail', 'relief') or not .25 <= self.simplify_factor <= 1.:
            raise ValueError('Проверьте назначение и степень упрощения.')
        if self.request_plane and (self.strict_tolerance or self.request_voxel_fallback):
            raise ValueError('Закрытие плоскостью несовместимо со строгой проверкой и воксельным ремонтом.')
        if self.voxel_policy not in ('auto', 'off', 'manual'):
            raise ValueError('Неизвестный режим воксельного ремонта.')
        if not math.isfinite(self.production_resolution_mm) or self.production_resolution_mm < 0:
            raise ValueError('Разрешение производства должно быть конечным и неотрицательным.')
        if not math.isfinite(self.quality_mm) or not float(np.float32(.0002)) <= self.quality_mm <= .5:
            raise ValueError("Качество должно быть от 0,0002 до 0,5 мм.")
        if not math.isfinite(self.coplanar_angle_deg) or not 0 <= self.coplanar_angle_deg <= 45:
            raise ValueError("Угол копланарности должен быть от 0 до 45 градусов.")
        if self.local_fix_max_faces < 0 or not math.isfinite(self.local_fix_fraction) or not 0 <= self.local_fix_fraction <= 1:
            raise ValueError('Некорректный порог локального ремонта.')
        if not math.isfinite(self.sharpening_fallback_max_seconds) or self.sharpening_fallback_max_seconds < 0:
            raise ValueError('Некорректный предел времени повтора без Sharpening.')
        if not math.isfinite(self.union_max_seconds) or self.union_max_seconds < 0:
            raise ValueError('Некорректный предел времени объединения оболочек.')
        if not math.isfinite(self.voxel_warn_seconds) or self.voxel_warn_seconds < 0:
            raise ValueError('Некорректный порог предупреждения о времени вокселизации.')
        if not math.isfinite(self.voxel_max_cells) or self.voxel_max_cells <= 0:
            raise ValueError('Некорректный порог предупреждения о размере воксельной сетки.')
        if not math.isfinite(self.accurate_winding_max_seconds) or self.accurate_winding_max_seconds < 0:
            raise ValueError('Некорректный предел времени уточнения winding.')


class SurfaceUnavailable(RuntimeError):
    """The optional Check trial exhausted surface routes. Never start voxels in Check."""


class RepairRetryRequired(RuntimeError):
    def __init__(self, report, message):
        self.report = report
        super().__init__(message)


class SharpeningRetryRequired(RepairRetryRequired):
    """A costly retry needs one user click; retain the diagnostic report."""
    status = 'retry_without_sharpening'

    def __init__(self, report):
        seconds = report['sharpening']['fallback']['estimated_seconds']
        super().__init__(report, f'Полный результат Sharpening невалиден. Оценка повтора: {seconds:.0f} с. '
                         'Нажмите «Повторить без Sharpening».')


class VoxelFallbackRequired(RepairRetryRequired):
    status = 'voxel_fallback_available'


class PlaneClosureAvailable(RepairRetryRequired):
    status = 'plane_closure_available'


class Progress:
    """Monotonic stage-weighted progress, driven by actual SDK callbacks."""
    def __init__(self, emit, log=None, timings=None, device=None, checkpoint=None):
        self.emit = emit
        self.percent = 0
        self.last_time = 0
        self.stage = ""
        self.stage_started = time.monotonic()
        self.log, self.timings, self.device = log, timings, device
        self.checkpoint = checkpoint or (lambda fields: None)

    def update(self, percent, stage):
        percent = max(self.percent, min(100, int(percent)))
        now = time.monotonic()
        if stage != self.stage:
            if self.stage and self.timings is not None:
                item = {'name': self.stage, 'elapsed_seconds': now-self.stage_started,
                        'compute_device': self.device(self.stage) if self.device else 'cpu_native_parallel'}
                self.timings.append(item)
                if self.log:
                    self.log(f"{item['name']}: {item['elapsed_seconds']:.2f} с; compute_device={item['compute_device']}.")
            self.stage_started = now
        if stage != self.stage or percent == 100 or (percent > self.percent and now - self.last_time >= .1):
            self.percent, self.stage, self.last_time = percent, stage, now
            self.emit({"percent": percent, "stage": stage})
        return True

    def callback(self, start, end, stage):
        self.update(start, stage)
        return lambda value: self.update(start + (end - start) * max(0, min(1, value)), stage)


def atomic_json(path, data, temp_dir=None):
    path = Path(path)
    fd, tmp = tempfile.mkstemp(prefix=".meshrepair-", suffix=".json", dir=temp_dir or path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(clean_json(data), f, ensure_ascii=False, indent=2, allow_nan=False)
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)


def output_path(source):
    source = Path(source)
    for number in range(10000):
        suffix = "" if number == 0 else f"_{number}"
        path = source.with_name(source.stem + "_repaired" + suffix + ".stl")
        if not path.exists() and not Path(str(path) + ".json").exists():
            return path
    raise ValueError("В папке слишком много результатов с одинаковым именем.")


def topology_info(mesh, mm):
    """Cheap routing counters; deliberately no self-collision search."""
    return {
        "vertices": mesh.topology.numValidVerts(),
        "triangles": mesh.topology.numValidFaces(),
        "closed": mesh.topology.isClosed(),
        "topology_valid": mesh.topology.checkValidity(),
        "boundary_loops": mesh.topology.findNumHoles(),
        "components": mm.MeshComponents.getNumComponents(mm.MeshPart(mesh)),
        "signed_volume_mm3": mesh.volume(),
    }


def diagnostics(mesh, mm, callback=None, *, geometry=None):
    part = mm.MeshPart(mesh)
    collisions = mm.findSelfCollidingTrianglesBS(part, callback) if callback else mm.findSelfCollidingTrianglesBS(part)
    if geometry is not None:
        geometry["collisions"] = collisions
    return dict(topology_info(mesh, mm), self_intersecting_faces=collisions.count())


def valid(info):
    return (info["triangles"] > 0 and info["closed"] and info["topology_valid"]
            and info["self_intersecting_faces"] == 0
            and math.isfinite(info["signed_volume_mm3"]) and info["signed_volume_mm3"] > 0)


def same_closed_surface_topology(before, after):
    # All faces are triangles. On a closed manifold E=3F/2, so equal
    # 2V-F means equal Euler characteristic (and total genus at fixed shell count).
    return (before['components'] == after['components'] and
            2 * before['vertices'] - before['triangles'] == 2 * after['vertices'] - after['triangles'])


def union_small(mesh, mm, tracker, deadline=None):
    """Small component sets only; larger sets go to sparse reconstruction, never fail by count.

    Explicit deadlines are checked between complete Boolean operations."""
    regions = mm.MeshComponents.getAllComponents(mm.MeshPart(mesh))
    result = None
    for index, region in enumerate(regions):
        if deadline is not None and time.monotonic() >= deadline:
            raise RuntimeError('Превышен лимит времени объединения оболочек.')
        part = mesh.cloneRegion(region)
        if not part.topology.isClosed():
            raise RuntimeError("Открытая оболочка требует объёмного восстановления.")
        volume = part.volume()
        if not math.isfinite(volume) or volume == 0:
            raise RuntimeError('Оболочка нулевого или неопределённого объёма не может участвовать в Union.')
        if volume < 0:
            part.topology.flipOrientation()
        # The caller's post-hole diagnostic already excluded intersections in
        # every operand. Rechecking each component repeats that complete search.
        if result is None:
            result = part
        else:
            if not result.computeBoundingBox().intersects(part.computeBoundingBox()):
                result.addMesh(part)
                continue
            volumes = result.volume(), abs(volume)
            params = mm.BooleanParameters()
            progress_callback = tracker.callback(20 + 20 * index / len(regions),
                                                 20 + 20 * (index + 1) / len(regions), "Объединение поверхностей")
            params.cb = progress_callback
            operation = mm.boolean(result, part, mm.BooleanOperation.Union, params)
            if not operation.valid():
                raise RuntimeError(operation.errorString)
            result = operation.mesh
            # A solid union contains both operands and cannot exceed their
            # sum. Allow numerical error from MeshLib's Boolean coordinates.
            combined = result.volume()
            slack = 5e-5 * sum(volumes)
            if not max(volumes)-slack <= combined <= sum(volumes)+slack:
                raise RuntimeError('Объём Union не согласуется с объёмами исходных тел.')
    return result


def shell_intersection_split(mesh, mm, contacts=None):
    """Colliding triangle pairs inside one shell versus between different shells."""
    pairs = mm.findSelfCollidingTriangles(mm.MeshPart(mesh))
    if not len(pairs):
        return 0, 0
    mapping, _ = mm.MeshComponents.getAllComponentsMap(mm.MeshPart(mesh))
    labels = component_ids(mapping)
    first = np.fromiter((int(pair.aFace) for pair in pairs), dtype=np.int64, count=len(pairs))
    second = np.fromiter((int(pair.bFace) for pair in pairs), dtype=np.int64, count=len(pairs))
    within = labels[first] == labels[second]
    same = int(np.count_nonzero(within))
    if (contacts is not None and same and 0 < len(pairs)-same <= 250_000
            and mesh.topology.faceSize() == mesh.topology.numValidFaces()):
        contacts['crossings'] = np.column_stack((first[~within], second[~within]))
    return same, len(pairs) - same


def union_between_shells(mesh, info, mm, settings, tracker, report, emit, contacts=None):
    """Closed shells that only cross each other (bail, prongs, stones) are merged exactly by a boolean union.

    Voxelising the whole model for this case is slow, inflates the triangle count and leaves internal cavities."""
    item = report['union_attempt'] = {'attempted': False, 'accepted': False,
                                      'self_intersecting_faces': info['self_intersecting_faces']}
    if info['self_intersecting_faces'] > 500_000:
        item['reason'] = 'too_many_intersections'
        return None, None
    started = time.monotonic()
    inside, between = shell_intersection_split(mesh, mm, contacts)
    item.update(pairs_inside_shell=inside, pairs_between_shells=between, split_seconds=time.monotonic()-started)
    if inside or not between:
        item['reason'] = 'intersections_inside_shell' if inside else 'no_pairs'
        emit(f'Пересечения внутри одной оболочки ({inside}); булево объединение оболочек не применяется.' if inside
             else 'Пары пересекающихся граней не найдены; булево объединение не применяется.')
        return None, None
    item['attempted'] = True
    emit(f"Пересечения только между оболочками ({between:,} пар, оболочек {info['components']}): булево объединение без вокселей.")
    started = time.monotonic()
    try:
        if settings.union_max_seconds <= 0:
            raise RuntimeError('Объединение отключено.')
        repaired = union_small(mesh, mm, tracker)
        after = diagnostics(repaired, mm)
    except (RuntimeError, MemoryError) as exc:
        item.update(reason='union_failed', error=str(exc), elapsed_seconds=time.monotonic()-started)
        emit(f'Прямое булево объединение оболочек отклонено ({exc}).')
        return None, None
    item['elapsed_seconds'] = time.monotonic()-started
    if not valid(after):
        item.update(reason='union_invalid', after=after)
        emit('Результат прямого объединения не прошёл проверку.')
        return None, None
    item.update(accepted=True, after=after)
    report['algorithm'] = 'solid_union'
    return repaired, after


def drop_cavities(mesh, after, mm, report, emit, quality_mm):
    """Internal voids and zero-thickness shells are removed after voxel reconstruction.

    They appear where self-intersecting or doubled internal surfaces give a zero winding number. Their signed
    volume is negative (void) or numerically zero (flat sheet thinner than a voxel). They make decimation change
    the shell count and an STL round trip split coincident layers into holes. Cavities inside the part are not
    preserved by design; at least one shell with real positive volume must remain."""
    if after['components'] < 2:
        return mesh, after, None
    regions = mm.MeshComponents.getAllComponents(mm.MeshPart(mesh))
    volumes = [(region, float(mesh.volume(region))) for region in regions]
    negligible = 1e-3*quality_mm**3
    voids = [(region, volume) for region, volume in volumes if volume <= negligible]
    if not voids or len(voids) == len(volumes):
        return mesh, after, None
    drop = mm.FaceBitSet()
    for region, _ in voids:
        drop |= region
    cleaned = mesh.cloneRegion(mesh.topology.getValidFaces()-drop)
    report['removed_cavities'] = [{'triangles': region.count(), 'volume_mm3': volume} for region, volume in voids]
    emit(f"Удалено внутренних полостей и пластин нулевой толщины: {len(voids)} (граней {drop.count():,}).")
    return cleaned, dict(topology_info(cleaned, mm), self_intersecting_faces=0), mesh


def clean_reconstruction_artifacts(mesh, info, mm, settings, report, emit):
    """Apply the existing cavity/small-shell policy before repairing collisions.

    Otherwise a tiny interior fragment scheduled for deletion can block a valid
    outer surface or force a full-grid retry. Re-diagnose the remaining mesh;
    deleting components never implies that its intersections disappeared.
    """
    if not info['closed'] or not info['topology_valid'] or info['components'] < 2:
        return mesh, info
    started = time.monotonic()
    regions = mm.MeshComponents.getAllComponents(mm.MeshPart(mesh))
    drop = mm.FaceBitSet()
    removed = []
    negligible = 1e-3*settings.quality_mm**3
    for region in regions:
        count, volume = region.count(), float(mesh.volume(region))
        cavity = volume <= negligible
        debris = (settings.remove_small_shells and count < 50 and
                  (not settings.limit_shell_size or mesh.computeBoundingBox(region).diagonal() <= 2*settings.quality_mm))
        if cavity or debris:
            drop |= region
            box = mesh.computeBoundingBox(region)
            removed.append({'triangles': count, 'volume_mm3': volume,
                            'center_mm': list(box.center()), 'bbox_min_mm': list(box.min),
                            'bbox_max_mm': list(box.max),
                            'reason': 'cavity_or_zero_thickness' if cavity else 'small_shell'})
    item = report['reconstruction_artifacts'] = {'before': info, 'accepted': False, 'removed': []}
    if 0 < drop.count() < info['triangles']:
        candidate = mesh.cloneRegion(mesh.topology.getValidFaces()-drop)
        after = diagnostics(candidate, mm) if 'self_intersecting_faces' in info else topology_info(candidate, mm)
        if after['closed'] and after['topology_valid'] and after['triangles']:
            item.update(accepted=True, removed=removed, after=after)
            emit(f"Воксельные полости/мелкие оболочки: удалено {len(removed)}.")
            mesh, info = candidate, after
    item['elapsed_seconds'] = time.monotonic()-started
    return mesh, info


def level_set_distances(mesh, candidate, mm, q, translation=None, *, allow_local=False, acceleration=None):
    # "rigidB2A" maps the tested vertices into the target surface's coordinates.
    part, surface = mm.MeshPart(mesh), mm.MeshPart(candidate)
    to_world = mm.AffineXf3f.translation(translation) if translation is not None else None
    to_local = mm.AffineXf3f.translation(-translation) if translation is not None else None
    cap_sq = (2*q)**2
    into_source = math.sqrt(mm.findMaxDistanceSqOneWay(part, surface, to_local, cap_sq))
    into_result = math.sqrt(mm.findMaxDistanceSqOneWay(surface, part, to_world, cap_sq))
    info = {'result_to_source_mm': into_source, 'source_to_result_mm': into_result, 'measurement_cap_mm': 2*q,
            'tolerance_mm': q, 'distance_method': 'bidirectional_vertices_to_surface',
            'within_step': all(math.isfinite(d) and d <= q for d in (into_source, into_result))}
    info['max_deviation_mm'] = max(into_source, into_result)
    info['accepted'] = info['within_step']
    if allow_local and not info['accepted'] and all(map(math.isfinite, (into_source, into_result))):
        from .local_tolerance import accept_measured
        info['accepted'] = accept_measured(mesh, candidate, mm, q, info, acceleration, translation)
    return info


def try_closed_level_set(mesh, mm, settings, tracker, report, emit, translation):
    """Voxelize a closed body in OpenVDB's surface band, then check it in output coordinates."""
    q = settings.quality_mm
    params = mm.OffsetParameters()
    params.voxelSize, params.signDetectionMode = q, mm.SignDetectionMode.OpenVDB
    update = tracker.callback(42, 62, 'Воксельный ремеш OpenVDB')
    params.callBack = update
    closing = .35*q
    item = {'backend': 'openvdb_closed_level_set', 'compute_device': 'cpu_native_parallel', 'closing_offset_mm': closing,
            'probe': False, 'timing': False, 'sharpening': False, 'voxel_size_mm': q, 'accepted': False,
            'budget_cells': settings.voxel_max_cells}
    report['voxel_passes'].append(item)
    tracker.checkpoint({'voxel_pass': dict(item)})
    started = time.monotonic()
    try:
        estimate = report.get('voxel_estimate', {})
        if estimate.get('cells', 0) > DENSE_WINDING_VOXEL_LIMIT or estimate.get('triangles', 0) > 1_000_000:
            from .voxel_estimate import closed_level_set_probe
            item['local_probe'] = closed_level_set_probe(mesh, mm, q, closing)
            if not item['local_probe']['accepted']:
                item['reason'] = 'local_level_set_probe_rejected'
                return None
        # A zero isosurface at a grazing self-contact can create hundreds of
        # tiny tunnels. Dilate/erode symmetrically within one voxel, then check
        # connectivity, handle count and both measured surface distances.
        candidate = mm.doubleOffsetMesh(mm.MeshPart(mesh), closing, -closing, params)
        if translation is not None:
            candidate.transform(mm.AffineXf3f.translation(translation))
        tracker.update(63, 'Проверка поверхности OpenVDB')
        # Most expensive on a dense surface: constructing the collision tree.
        # Reject open/multibody candidates or changed handles before building it.
        after = item['candidate'] = dict(topology_info(candidate, mm), self_intersecting_faces=None)
        if not after['closed'] or not after['topology_valid'] or after['components'] != 1:
            item['reason'] = 'invalid_level_set_surface'
            return None
        original = {'vertices': mesh.topology.numValidVerts(), 'triangles': mesh.topology.numValidFaces(),
                    'components': 1}
        if not same_closed_surface_topology(original, after):
            item['reason'] = 'level_set_genus_changed'
            return None
        after['self_intersecting_faces'] = mm.findSelfCollidingTrianglesBS(mm.MeshPart(candidate)).count()
        if not valid(after):
            item['reason'] = 'invalid_level_set_surface'
            return None
        # A valid solid alone does not prove that VDB kept a thin detail or a
        # folded sheet. Measure every vertex in both directions at the same q.
        # Cap only clearly failing distances so the native queries can exit early.
        distance = level_set_distances(mesh, candidate, mm, q, translation, allow_local=not settings.strict_tolerance,
                                       acceleration=report.get('acceleration'))
        item.update(distance)
        if not distance['accepted']:
            item['reason'] = 'level_set_distance_exceeds_step'
            return None
        item['accepted'] = True
        report.update(algorithm='closed_openvdb_level_set', reconstruction_validation=after)
        report['voxel_estimate'].update(storage='openvdb_surface_band', method='bbox_and_surface_area',
                                        probe_skipped='closed_level_set')
        return candidate
    except (RuntimeError, MemoryError) as exc:
        item.update(reason='level_set_failed',
                    detail=str(exc))
        return None
    finally:
        item['elapsed_seconds'] = time.monotonic()-started
        emit(f"Ремеш OpenVDB: {item['elapsed_seconds']:.2f} с; " + ('принят.' if item['accepted']
             else f"отклонён [{item.get('reason')}], переход к winding с тем же шагом."))


def _grid_dimensions(extent, step):
    return [max(1, math.ceil(float(value)/step)+2) for value in extent]


def _surface_rejection(report):
    recovery = report.get('surface_recovery', {})
    if recovery.get('reason'):
        return ' '.join(recovery['reason'].split())[:160]
    if report.get('relief_backing', {}).get('reason'):
        return 'Основание рельефа не принято. ' + ' '.join(report['relief_backing']['reason'].split())[-160:]
    local = report.get('local_repair', {})
    if local.get('attempted'):
        if local.get('reason') == 'local_fix_exceeds_tolerance':
            return 'Локальная правка превысила допуск.'
        residual = local.get('after', {}).get('self_intersecting_faces')
        if residual:
            return f'Локальная правка оставила пересекающиеся грани ({residual}).'
    attempts = report.get('surface_union', {}).get('attempts', [])
    if attempts and attempts[-1].get('reason'):
        if 'timed out' in attempts[-1]['reason'] or attempts[-1]['reason'].startswith('Command '):
            return 'Точный решатель не завершил построение поверхности.'
        return ' '.join(attempts[-1]['reason'].split())[:160]
    holes = report.get('hole_filling', {}).get('holes_after', 0)
    return f'Остались открытые контуры ({holes}).' if holes else 'Быстрый ремонт не прошёл проверку.'


def sparse_repair(mesh, mm, settings, tracker, report, emit, translation=None):
    """Validate the full result and reuse winding data for a bounded retry."""
    from .orientation import orient_closed_components
    report.update(algorithm='sparse_openvdb_winding', voxel_size_mm=settings.quality_mm)
    report['sparse_closed_orientation_corrections'] = orient_closed_components(mesh, mm)
    sharp = report['sharpening'] = {'requested': settings.restore_sharp_edges, 'accepted': False}
    report['compute_device'] = 'cpu_native_parallel'
    estimate = max(1, int(mesh.area()/settings.quality_mm**2))
    bbox = mesh.computeBoundingBox()
    extent = bbox.max - bbox.min

    def grid_for(step):
        return _grid_dimensions(extent, step)

    grid = grid_for(settings.quality_mm)
    if max(grid) >= 2**31 or math.prod(grid) >= 2**63:
        raise RuntimeError('Размеры воксельной сетки выходят за диапазон индексов MeshLib. '
                           'Проверьте масштаб модели и допуск в миллиметрах.')
    cells = math.prod(grid)
    report['voxel_estimate'] = {'triangles': estimate, 'method': 'bbox_cells_timed_probe',
                              'grid': grid, 'cells': cells, 'estimated_seconds': None,
                              'storage': 'streamed_layers' if cells > DENSE_WINDING_VOXEL_LIMIT else 'openvdb',
                              'estimate_scope': 'voxel_reconstruction_only'}
    estimated_seconds = cells*1.3e-6   # conservative CPU figure until the timed probe calibrates it
    emit(f'Воксельная сетка {grid[0]}×{grid[1]}×{grid[2]} ≈ {cells/1e6:,.0f} млн ячеек; '
         f'поверхность ≈ {estimate:,} треугольников (площадь / шаг²).')
    if cells > settings.voxel_max_cells:
        message = (f'Объём ограничивающего параллелепипеда: {cells/1e9:.1f} млрд ячеек. '
                   'Плотная итоговая поверхность требует оперативной памяти.')
        report['warnings'].append(message)
        emit(message)
    report['voxel_passes'] = []
    closed = mesh.topology.isClosed()
    estimated_faces = 2*estimate
    input_faces = mesh.topology.numValidFaces()
    costly_closed = closed and (cells > settings.voxel_max_cells or estimated_faces > OUTPUT_FACE_BUDGET)
    from .voxel_estimate import duration_text, preflight_duration, wide_open_rim
    wide_open = not closed and wide_open_rim(mesh, mm, settings.quality_mm)
    # A small open model with a very fine step can expand by more than four
    # full 1-to-4 subdivisions, even if its bounding box fits the cell budget.
    high_expansion = estimated_faces > OUTPUT_FACE_BUDGET and estimated_faces > 256*input_faces
    extreme_open = not closed and (cells > 10*settings.voxel_max_cells or
                                   estimated_faces > 20*OUTPUT_FACE_BUDGET or high_expansion)
    # Closing a large back can succeed even when a fold elsewhere on the same
    # solid cannot be repaired within q. Keep that last-resort decision visible.
    capped_back = closed and report.get('rim_capping', {}).get('wide_relief_back', False)
    if settings.voxel_policy == 'manual' or costly_closed or extreme_open or wide_open or capped_back:
        budget = report['voxel_preflight'] = {'grid_cells': cells, 'estimated_surface_faces': estimated_faces,
                                               'input_triangles': input_faces,
                                               'wide_open_rim': wide_open,
                                               'capped_relief': capped_back,
                                               'explicit_fallback': settings.request_voxel_fallback}
        if not settings.request_voxel_fallback:
            budget['surface_reason'] = _surface_rejection(report)
            timing = preflight_duration(mesh, mm, settings.quality_mm, cells, estimated_faces, closed,
                                        None if closed or settings.disable_cuda else cuda_module(),
                                        measured_only=settings.voxel_policy == 'manual')
            budget['timing'] = timing
            report['voxel_estimate'].update(estimated_seconds=timing['estimated_seconds'], method=timing['method'])
            message = duration_text(timing['estimated_seconds'])
            report.update(status='voxel_fallback_available', algorithm='surface_routes_exhausted')
        if wide_open:
            report['warnings'].append('У сетки остался большой открытый контур. Воксельный ремонт может построить на его месте мембрану.')
        tracker.checkpoint({'voxel_estimate': report['voxel_estimate'], 'voxel_preflight': budget})
        if not settings.request_voxel_fallback:
            emit(message)
            raise VoxelFallbackRequired(report, message)
    large_source = (mesh.topology.numValidFaces() >= DENSE_MESH_FACES or 'dense_routing' in report)
    # Two triangles per voxel-sized surface square already make a dense
    # isosurface even when the damaged input itself has only tens of thousands.
    dense_surface = large_source or 2*estimate >= DENSE_MESH_FACES
    # These rims crossed another wall when smoothed. The winding sign can
    # distinguish the resulting folded surface after the fixed-rim cap closes it.
    folded_rims = closed and any(h.get('method') in {'fixed_rim_triangulation', 'fixed_rim_retry'}
                                 for h in report.get('hole_filling', {}).get('details', []))
    giant_closed = costly_closed and not folded_rims and not settings.restore_sharp_edges
    # For an explicitly requested giant grid, run just the calibrated winding
    # route: a coarse VDB genus match cannot predict fine-resolution drift.
    if (dense_surface and not costly_closed and not folded_rims and not settings.restore_sharp_edges and closed and
            mm.MeshComponents.getNumComponents(mm.MeshPart(mesh)) == 1):
        checked = report.get('after_hole_filling', {})
        crossing = checked.get('has_self_intersection')
        if crossing is None:
            count = checked.get('self_intersecting_faces')
            crossing = count > 0 if count is not None else mm.findSelfCollidingTriangles(
                mm.MeshPart(mesh), outCollidingPairs=None)
        if crossing:
            direct = try_closed_level_set(mesh, mm, settings, tracker, report, emit, translation)
            if direct is not None:
                return direct
    winding = None
    cpu_winding = None
    cuda = None if settings.disable_cuda else cuda_module()

    band_plan = None
    prepared = report.get('after_hole_filling', {})
    if (not closed and not settings.restore_sharp_edges and cells >= TIMING_PROBE_MIN_CELLS
            and cells > DENSE_WINDING_VOXEL_LIMIT
            and 1 <= prepared.get('components', 0) <= 256 and prepared.get('topology_valid')):
        from .winding import hole_field_boxes
        try:
            band_plan = hole_field_boxes(mesh, mm, settings.quality_mm)
        except (RuntimeError, MemoryError) as exc:
            report['boundary_band'] = {'probe_matched': False, 'fallback_reason': str(exc)}
    band_boxes = None
    use_scan = False
    if band_plan is not None:
        band_boxes, band_info = band_plan
        report['boundary_band'] = band_info
        band_info['probe_matched'] = False

    closed_gpu = False

    def reconstruct(sharpen, step, probe=False, stage=None, span=None, winding_beta=2.0, deadline=None,
                    boxes=None, reference_probe=False, scan=False, probe_signs=None):
        nonlocal winding, cuda, cpu_winding, closed_gpu
        params = mm.GeneralOffsetParameters() if sharpen else mm.OffsetParameters()
        params.voxelSize = step
        params.signDetectionMode = mm.SignDetectionMode.HoleWindingRule
        params.windingNumberBeta = winding_beta
        stage = stage or ('Проба острых рёбер (шаг ×4)' if probe else 'Восстановление поверхности')
        start, end = span or ((32, 41) if probe else (42, 65))
        grid_cells = math.prod(grid_for(step))
        timing = stage.startswith('Оценка времени')
        # Calibrate the backend selected for the full grid. Otherwise a small
        # dense OpenVDB probe can predict hours for a much faster streamed run.
        streaming = (grid_cells > DENSE_WINDING_VOXEL_LIMIT or
                     (timing and cells > DENSE_WINDING_VOXEL_LIMIT))
        # The native CPU FunctionVolume can evaluate the sign only in a thin
        # surface band of a closed mesh. The CUDA full-field call visits the box.
        narrow_band = streaming and not sharpen and closed
        if (not narrow_band or closed_gpu) and cuda is not None and winding is None:
            try:
                winding = cuda.FastWindingNumber(mesh)
            except (RuntimeError, MemoryError) as exc:
                report['warnings'].append(f'CUDA недоступна, используется CPU: {exc}')
                cuda = None
        params.fwn = None if narrow_band and not closed_gpu else winding
        params.memoryEfficient = True
        params.closeHolesInHoleWindingNumber = not narrow_band
        callback = tracker.callback(start, end, stage+(' (по слоям)' if streaming else ''))
        params.callBack = callback
        if sharpen:
            params.mode = mm.GeneralOffsetParametersMode.Sharpening
        operation = mm.generalOffsetMesh if sharpen else mm.mcOffsetMesh if streaming else mm.offsetMesh
        backend = 'sharpening' if sharpen else 'marching_cubes_by_parts' if streaming else 'smooth_openvdb'
        slabbed = (params.fwn is not None and (streaming or sharpen)) or boxes is not None or reference_probe
        device = ('cuda_winding_with_cpu_marching_cubes' if slabbed else 'cuda_winding_with_cpu_openvdb') if params.fwn is not None else 'cpu_native_parallel'
        if scan and params.fwn is not None:
            device = 'cpu_oriented_scan_with_cuda'
        report['compute_device'] = device
        item = {'probe': probe, 'sharpening': sharpen, 'voxel_size_mm': step, 'compute_device': device,
                'timing': timing, 'backend': backend, 'streaming': streaming,
                'grid_cells': grid_cells, 'cpu_closed_surface_band': narrow_band and params.fwn is None, 'winding_beta': winding_beta}
        if scan:
            item['field_evaluation'] = 'oriented_scan_with_full_hole_boxes'
        elif boxes is not None:
            item['field_evaluation'] = 'surface_band_with_full_hole_boxes'
        elif narrow_band and params.fwn is not None:
            item['field_evaluation'] = 'closed_cuda_surface_band'
        elif slabbed:
            item['field_evaluation'] = 'bounded_cuda_slabs' if winding is not None else 'full_cpu_field'
        elif narrow_band:
            item['field_evaluation'] = 'closed_cpu_surface_band'
        report['voxel_passes'].append(item)
        tracker.checkpoint({'voxel_estimate': report['voxel_estimate'], 'voxel_pass': dict(item)})
        started = time.monotonic()
        emit(f'{stage}: шаг {step:g} мм; backend={backend}; compute_device={device}.')
        try:
            try:
                if slabbed:
                    from .winding import winding_slabs

                    def completed(block):
                        if not probe and block.get('completed_blocks', 0) >= 8:
                            layers = block['completed_layers']
                            elapsed = time.monotonic()-started
                            if layers and layers < block['total_layers']:
                                block['estimated_remaining_layer_seconds'] = elapsed*(block['total_layers']-layers)/layers
                        item['slabs'] = block
                        tracker.checkpoint({'voxel_pass': dict(item)})
                        callback(.90*block['completed_layers']/block['total_layers'])

                    if winding is None and cpu_winding is None:
                        cpu_winding = mm.FastWindingNumber(mesh)
                    kernel = winding if winding is not None else cpu_winding
                    if scan:
                        from .scan_field import scan_surface
                        return scan_surface(mesh, mm, kernel, params, boxes, completed, report['acceleration'],
                                            probe_signs=probe_signs)
                    options = {'boundary_boxes': boxes} if boxes is not None else {}
                    if probe_signs is not None:
                        options['probe_signs'] = probe_signs
                    if winding is not None and not probe and not sharpen and boxes is None and streaming:
                        options['prefetch'] = True
                    surface = winding_slabs(mesh, mm, kernel, params, completed,
                                            sharpen=sharpen, deadline=deadline, **options)
                    if narrow_band and not surface.topology.isClosed():
                        del surface
                        raise RuntimeError('Узкая полоса CUDA оставила открытые контуры.')
                    return surface
                result = operation(mm.MeshPart(mesh), 0, params)
                if narrow_band and not result.topology.isClosed():
                    item['closed_surface_band_fallback'] = True
                    params.closeHolesInHoleWindingNumber = True
                    del result
                    item['field_evaluation'] = 'full_cpu_field'
                    tracker.checkpoint({'voxel_pass': dict(item)})
                    emit('Узкая область расчёта оставила отверстия; повтор с полным полем и тем же шагом.')
                    result = operation(mm.MeshPart(mesh), 0, params)
                return result
            except (RuntimeError, MemoryError) as exc:
                from .scan_field import ScanUnavailable
                if isinstance(exc, ScanUnavailable):
                    raise
                if deadline is not None and time.monotonic() >= deadline:
                    raise TimeoutError('Уточнение winding остановлено по лимиту времени. '
                                       'Подробности неудачного ремонта сохранены в JSON-отчёте.') from exc
                if params.fwn is None:
                    raise
                report['warnings'].append(f'Ошибка CUDA; повтор на CPU с тем же шагом: {exc}')
                closed_gpu = False
                cuda = winding = params.fwn = None
                report['compute_device'] = item['fallback_device'] = 'cpu_native_parallel'
                item.update(cuda_error=str(exc), field_evaluation='full_cpu_field')
                tracker.checkpoint({'voxel_pass': dict(item)})
                emit('Повтор после ошибки CUDA: compute_device=cpu_native_parallel.')
                if boxes is not None:
                    raise
                if reference_probe:
                    # A native one-shot retry would leave the probe sign array
                    # unwritten. Recompute the complete probe on CPU instead.
                    cpu_winding = mm.FastWindingNumber(mesh)
                    return winding_slabs(mesh, mm, cpu_winding, params, completed, probe_signs=probe_signs)
                result = operation(mm.MeshPart(mesh), 0, params)
                if narrow_band:
                    item['field_evaluation'] = 'closed_cpu_surface_band'
                    if not result.topology.isClosed():
                        del result
                        params.closeHolesInHoleWindingNumber = True
                        item['field_evaluation'] = 'full_cpu_field'
                        result = operation(mm.MeshPart(mesh), 0, params)
                return result
        finally:
            item['elapsed_seconds'] = time.monotonic()-started
            emit(f"{stage}: {item['elapsed_seconds']:.2f} с; compute_device={report['compute_device']}.")

    # A timing-only coarse pass still rebuilds structures for every input
    # triangle. It cannot change the ordinary (non-sharpening) result.
    skip_probe = (large_source or folded_rims) and not settings.restore_sharp_edges and band_plan is None
    def calibrate():
        nonlocal band_boxes, use_scan, estimated_seconds
        # Bound the probe itself for very fine grids. Total cells estimate work,
        # not peak memory of the layer-wise CPU/CUDA implementation.
        probe_budget = 1_000_000 if band_plan is not None else 4_000_000
        probe_factor = max(4, math.ceil((cells/probe_budget)**(1/3)))
        probe_step = settings.quality_mm*probe_factor
        probe_grid = grid_for(probe_step)
        probe_cells = float(probe_grid[0])*probe_grid[1]*probe_grid[2]
        full_signs = None
        if band_plan is not None:
            band_info['probe_step_mm'] = probe_step
            probe_grid_spec = mm.calcOriginAndDimensions(mesh.computeBoundingBox(), probe_step)
            full_signs = np.empty(tuple(reversed(list(probe_grid_spec.dimensions))), dtype=bool)
        started_probe = time.monotonic()
        probe_stage = f'Оценка времени (шаг ×{probe_factor})'
        probe_mesh = reconstruct(False, probe_step, probe=True, stage=probe_stage, span=(41, 42),
                                 reference_probe=band_plan is not None, probe_signs=full_signs)
        probe_seconds = time.monotonic()-started_probe
        output_triangles = probe_mesh.topology.numValidFaces()*probe_factor**2
        if band_plan is not None:
            from .winding import compare_probe_surfaces
            from .scan_field import guard_probe_disagreements
            scan_signs = np.empty_like(full_signs)
            for method in ('oriented_scan', 'guarded_winding'):
                scan = method == 'oriented_scan'
                # A failed scan may only add conservative exact-field regions,
                # never reduce the guard around an original rim.
                try:
                    candidate_boxes = band_boxes
                    for attempt in range(2 if scan else 1):
                        band_started = time.monotonic()
                        trial = reconstruct(False, probe_step, probe=True, stage=probe_stage+' в полосе',
                                            span=(41, 42), boxes=candidate_boxes, scan=scan,
                                            probe_signs=scan_signs if scan else None)
                        band_seconds = time.monotonic()-band_started
                        comparison = compare_probe_surfaces(probe_mesh, trial, mm, probe_step, settings.quality_mm,
                            cuda_roundoff=not settings.strict_tolerance and 'cuda' in report['compute_device'])
                        del trial
                        band_info.setdefault('comparisons', []).append(dict(comparison, method=method))
                        if comparison['probe_matched']:
                            band_info.update(comparison, method=method)
                            band_boxes, use_scan, probe_seconds = candidate_boxes, scan, band_seconds
                            break
                        if not scan or attempt:
                            break
                        candidate_boxes = guard_probe_disagreements(full_signs, scan_signs, probe_grid_spec,
                                                                    probe_step, band_boxes)
                        if candidate_boxes is None:
                            break
                        band_info['additional_guard_boxes'] = len(candidate_boxes)-len(band_boxes)
                    if band_info['probe_matched']:
                        break
                except (RuntimeError, MemoryError) as exc:
                    band_info.setdefault('probe_errors', {})[method] = str(exc)
            if not band_info['probe_matched']:
                band_boxes = None
            del full_signs, scan_signs
            tracker.checkpoint({'boundary_band': dict(band_info)})
        del probe_mesh
        report['voxel_estimate'].update(probe_seconds=probe_seconds, probe_cells=probe_cells,
                                       probe_factor=probe_factor, estimated_output_triangles=output_triangles)
        if use_scan:
            # The expensive projections scale with the surface, not the
            # bounding volume. Report real layer progress instead of a cubic ETA.
            report['voxel_estimate']['method'] = 'validated_oriented_scan'
            emit(f'Проверено сканирование поверхности. Ожидается около {output_triangles:,} промежуточных граней.')
        elif winding is not None and not settings.restore_sharp_edges and probe_seconds < 1.0:
            report['voxel_estimate']['method'] = 'measured_layer_progress'
            emit(f'Промежуточная поверхность ≈ {output_triangles:,} граней. Оценка времени по рабочим слоям.')
        else:
            estimated_seconds = probe_seconds*cells/probe_cells
            report['voxel_estimate']['estimated_seconds'] = estimated_seconds
            emit(f'Оценка воксельного расчёта по пробе (шаг ×{probe_factor}): ≈ {estimated_seconds:,.0f} с. '
                 f'Промежуточная поверхность ≈ {output_triangles:,} треугольников.')
            if estimated_seconds > settings.voxel_warn_seconds:
                message = (f'Оценка воксельного расчёта: около {estimated_seconds/60:.0f} мин при допуске '
                           f'{settings.quality_mm:g} мм, без проверки и упрощения.')
                report['warnings'].append(message)
                emit(message)

    if giant_closed and cells > max(TIMING_PROBE_MIN_CELLS, DENSE_WINDING_VOXEL_LIMIT):
        from .winding import compare_probe_surfaces
        route = report['closed_band_selection'] = {'probes': [], 'selected': 'cpu'}
        # Use identical native distance cutoffs and lattice on both devices.
        # The first resolution warms the backend; the second measures more work.
        factor = max(2, math.ceil((cells/4_000_000)**(1/3)))
        allow_gpu = cuda is not None
        for multiple in (2*factor, factor):
            step = settings.quality_mm*multiple
            stage = 'Оценка времени замкнутой полосы'
            cpu_surface = reconstruct(False, step, probe=True, stage=stage)
            record = {'step_mm': step, 'cpu_seconds': report['voxel_passes'][-1]['elapsed_seconds'],
                      'triangles': cpu_surface.topology.numValidFaces(),
                      'cpu_volume_mm3': cpu_surface.volume()}
            route['probes'].append(record)
            if allow_gpu:
                closed_gpu = True
                try:
                    gpu_surface = reconstruct(False, step, probe=True, stage=stage)
                    record.update(compare_probe_surfaces(cpu_surface, gpu_surface, mm, step, settings.quality_mm,
                                                         closed_cuda=not settings.strict_tolerance))
                    record['cuda_seconds'] = report['voxel_passes'][-1]['elapsed_seconds']
                    allow_gpu = bool(winding is not None and record['probe_matched'] and gpu_surface.topology.isClosed())
                    del gpu_surface
                except (RuntimeError, MemoryError) as exc:
                    record['gpu_error'] = str(exc)
                    allow_gpu = False
                closed_gpu = False
            del cpu_surface
        closed_gpu = allow_gpu and record['cuda_seconds'] < .85*record['cpu_seconds']
        if closed_gpu:
            route['selected'] = 'cuda'
        else:
            winding = None
        estimate_info = report['voxel_estimate']
        estimate_info.update(method='measured_closed_band_probes', probe_factor=factor,
                             probe_cells=math.prod(grid_for(step)), probe_seconds=record[route['selected']+'_seconds'],
                             estimated_output_triangles=record['triangles']*factor**2)
        # A short cold-start run cannot predict thousands of fine layers.
        # Only extrapolate a consistent measured growth rate over a short span.
        first, second = [p[route['selected']+'_seconds'] for p in route['probes']]
        if first >= .25 and factor <= 8 and 4 <= second/first <= 8:
            estimate_info['estimated_seconds'] = second*factor**math.log2(second/first)

        tracker.checkpoint({'closed_band_selection': route})
        emit(f"Замкнутая поверхность: выбран {route['selected'].upper()} по контрольным проходам.")
    elif cells >= TIMING_PROBE_MIN_CELLS:
        if skip_probe:
            report['voxel_estimate'].update(method='bbox_and_surface_area',
                                            probe_skipped='closed_fixed_rims' if folded_rims else 'dense_input')
        else:
            try:
                calibrate()
            except (RuntimeError, MemoryError) as exc:
                if band_plan is None:
                    raise
                band_boxes, use_scan = None, False
                band_info.update(probe_matched=False, fallback_reason=str(exc))
                report['voxel_estimate'].update(method='bbox_and_surface_area', probe_skipped='reference_probe_failed')
                tracker.checkpoint({'boundary_band': dict(band_info)})
                emit('Контрольная проба не завершилась. Полный расчёт при выбранном шаге.')

    use_sharp = False
    if settings.restore_sharp_edges:
        try:
            probe = reconstruct(True, settings.quality_mm*4, probe=True)
            check = diagnostics(probe, mm)
            sharp['probe_initial'] = check
            # A few coarse-grid seam intersections need not disable a useful
            # sharp reconstruction. Repair only the small, closed probe and
            # validate it; noisy probes with many intersections are rejected.
            threshold = max(settings.local_fix_max_faces, int(check['triangles']*settings.local_fix_fraction))
            if check['closed'] and check['topology_valid'] and 0 < check['self_intersecting_faces'] <= threshold:
                params = mm.FixSelfIntersectionSettings()
                params.method = mm.FixSelfIntersectionMethod.CutAndFill
                mm.SelfIntersections.fix(probe, params)
                probe.pack()
                check = diagnostics(probe, mm)
                sharp['probe_local_fix'] = True
            sharp['probe'] = check
            if not valid(check):
                raise RuntimeError(f"дыр {check['boundary_loops']}, пересекающихся граней {check['self_intersecting_faces']}")
            use_sharp = True
            emit('Грубая проба Sharpening прошла проверку.')
        except (RuntimeError, AttributeError, TypeError) as exc:
            sharp['reason'] = str(exc)
            warning = f'Sharpening отклонён на грубой пробе: {exc}. Полный расчёт — обычные воксели.'
            report['warnings'].append(warning)
            emit(warning)
    def full_result(sharpen, winding_beta=2.0, deadline=None):
        result = reconstruct(sharpen, settings.quality_mm, winding_beta=winding_beta, boxes=band_boxes, scan=use_scan,
                             stage='Уточнение воксельной поверхности' if winding_beta > 2 else None, deadline=deadline)
        if translation is not None:
            result.transform(mm.AffineXf3f.translation(translation))
        # Validate in output coordinates, once per full candidate. Never try
        # CutAndFill on a failed full-resolution Sharpening reconstruction.
        if not sharpen and result.topology.numValidFaces() >= DENSE_MESH_FACES:
            tracker.update(65, 'Очистка оболочек воксельной поверхности')
            result, check = clean_reconstruction_artifacts(result, topology_info(result, mm), mm, settings, report, emit)
            collisions = None
            if band_boxes is not None and not use_scan and not check['closed'] and 0 < check['boundary_loops'] <= 32:
                # A rejected open band is about to be rebuilt. A successful seam
                # patch below receives its own complete intersection check.
                check.update(self_intersecting_faces=None, collision_check='deferred_until_seams_closed')
            else:
                tracker.update(65, 'Проверка пересечений воксельной поверхности')
                collisions = mm.findSelfCollidingTrianglesBS(mm.MeshPart(result))
                check['self_intersecting_faces'] = collisions.count()
            if (check['closed'] and check['topology_valid'] and 0 < collisions.count() <=
                    min(256, max(settings.local_fix_max_faces, int(check['triangles']*settings.local_fix_fraction)))):
                from .seams import relax_voxel_patch
                tracker.update(65, 'Локальное исправление воксельной поверхности')
                try:
                    patched, item = relax_voxel_patch(result, check, collisions, mm, settings.quality_mm*.25)
                except (RuntimeError, MemoryError) as exc:
                    patched, item = None, {'accepted': False, 'error': str(exc)}
                report['voxel_patch'] = item
                if patched is not None:
                    report['reconstruction_local_repair'] = item
                    return result, patched
        else:
            check = diagnostics(result, mm)
            if not sharpen and not valid(check):
                result, check = clean_reconstruction_artifacts(result, check, mm, settings, report, emit)
            collisions = None
        if not sharpen and check['topology_valid'] and not check['closed']:
            from .seams import fill_voxel_seams
            tracker.update(65, 'Закрытие микротрещин воксельной поверхности')
            candidate, seam_report = fill_voxel_seams(result, mm, settings.quality_mm*.25)
            report['reconstruction_seams'] = seam_report
            if seam_report['accepted']:
                candidate_info = diagnostics(candidate, mm)
                if candidate_info['components'] == check['components']:
                    result, check = candidate, candidate_info
                    collisions = None  # The seam patch changed face ids.
                else:
                    seam_report.update(accepted=False, reason='seam_shell_count_changed')
            emit('Закрытие микротрещин: ' + ('принято.' if seam_report['accepted']
                 else f"отклонено [{seam_report.get('reason')}]."))
            del candidate
        if not sharpen and not valid(check):
            if collisions is None:
                result, check = repair_reconstruction_intersections(result, check, mm, settings, tracker, report, emit)
            else:
                result, check = repair_reconstruction_intersections(result, check, mm, settings, tracker, report, emit,
                                                                      initial_collisions=collisions)
        return result, check

    try:
        result, check = full_result(use_sharp)
    except (RuntimeError, MemoryError) as exc:
        if closed_gpu:
            report['closed_band_selection']['fine_error'] = str(exc)
        elif band_boxes is not None:
            band_info['fallback_reason'] = str(exc)
        else:
            raise
        result, check = None, None
    if closed_gpu:
        coarse_volume = record['cpu_volume_mm3']
        margin = min(.1*abs(coarse_volume), 2*mesh.area()*record['step_mm'])
        gpu_ok = check is not None and valid(check) and abs(check['signed_volume_mm3']-coarse_volume) <= margin
    if closed_gpu and not gpu_ok:
        # A correct coarse result does not certify the fine surface. Re-run the
        # established closed CPU route before considering any relaxed repair.
        del result
        closed_gpu, winding = False, None
        report['closed_band_selection']['fine_fallback'] = 'invalid_cuda_surface'
        for key in ('reconstruction_artifacts', 'reconstruction_seams', 'reconstruction_local_repair', 'voxel_patch'):
            if key in report:
                report['closed_band_selection'][key] = report.pop(key)
        result, check = full_result(False)
    if band_boxes is not None:
        coarse_volume = band_info['full_probe_volume_mm3']
        # A full-grid probe also guards against a whole body disappearing.
        # Small features may legitimately differ at the coarse resolution.
        volume_margin = min(.1*abs(coarse_volume), 2*mesh.area()*band_info['probe_step_mm'])

        def accepted_surface(info):
            return info is not None and valid(info) and abs(info['signed_volume_mm3']-coarse_volume) <= volume_margin

        def record_rejection():
            rejected = {'surface': check}
            for key in ('reconstruction_artifacts', 'reconstruction_seams', 'reconstruction_local_repair', 'voxel_patch'):
                if key in report:
                    rejected[key] = band_info[key] = report.pop(key)
            band_info.setdefault('rejected_passes', []).append(rejected)
            band_info['rejected_surface'] = check

        # Small open contours in an otherwise valid band mesh can mark a sign
        # transition beyond its truncation radius. Restore the native field
        # there and rebuild once, still on the original voxel lattice.
        if (not use_scan and check is not None and check['topology_valid'] and
                0 < check['boundary_loops'] <= 32 and abs(check['signed_volume_mm3']-coarse_volume) <= volume_margin):
            from .winding import seam_field_boxes
            try:
                extra_boxes = seam_field_boxes(result, mm, settings.quality_mm, translation)
            except (RuntimeError, MemoryError):
                extra_boxes = None
            if extra_boxes is not None:
                record_rejection()
                band_info['seam_guard_boxes'] = len(extra_boxes)
                emit('Повтор узкой полосы с полным полем в области микротрещин.')
                del result
                result, check = None, None
                try:
                    band_boxes = np.concatenate((band_boxes, extra_boxes))
                    result, check = full_result(False)
                except (RuntimeError, MemoryError) as exc:
                    band_info['seam_retry_error'] = str(exc)
        band_info['accepted'] = accepted_surface(check)
        if not band_info['accepted']:
            record_rejection()
            band_info.setdefault('fallback_reason', 'invalid_surface_or_volume')
            del result
            band_boxes = None
            use_scan = False
            emit('Контроль узкой полосы не пройден. Полный расчёт при том же шаге.')
            result, check = full_result(False)
    if use_sharp:
        sharp['full_validation'] = check
    if use_sharp and not valid(check):
        reason = (f"Полный результат Sharpening невалиден: дыр {check['boundary_loops']}, "
                  f"пересекающихся граней {check['self_intersecting_faces']}, "
                  f"топология {'корректна' if check['topology_valid'] else 'повреждена'}.")
        fallback = sharp['fallback'] = {'reason': 'full_sharpening_invalid', 'reason_ru': reason,
            'estimated_seconds': estimated_seconds, 'limit_seconds': settings.sharpening_fallback_max_seconds,
            'automatic': estimated_seconds <= settings.sharpening_fallback_max_seconds,
            'attempted': False, 'elapsed_seconds': 0.0}
        sharp['reason'] = reason
        report['warnings'].append(reason)
        emit(reason)
        if not fallback['automatic']:
            report['retry_without_sharpening'] = True
            raise SharpeningRetryRequired(report)
        emit(f'Автоматический повтор без Sharpening; оценка {estimated_seconds:.1f} с.')
        started = time.monotonic()
        fallback['attempted'] = True
        # Drop the rejected dense mesh before allocating its replacement.
        del result
        try:
            result, check = full_result(False)
            fallback.update(accepted=valid(check), after=check)
        finally:
            fallback['elapsed_seconds'] = time.monotonic()-started
            emit(f"Повтор без Sharpening: {fallback['elapsed_seconds']:.2f} с.")
        use_sharp = False
    if not use_sharp and not valid(check) and check['topology_valid']:
        threshold = max(settings.local_fix_max_faces, int(check['triangles']*settings.local_fix_fraction))
        if (check['boundary_loops'] <= 200 and check['self_intersecting_faces'] is not None
                and check['self_intersecting_faces'] <= threshold
                and settings.accurate_winding_max_seconds > 0):
            # Near touching surfaces the approximate winding field can change
            # sign unreliably. Re-evaluate it more accurately, once, on the SAME
            # grid; do not relax the tolerance or accept a defective surface.
            retry = report['accurate_winding_retry'] = {
                'before': check, 'voxel_size_mm': settings.quality_mm, 'winding_beta': 4.0,
                'attempted': True, 'accepted': False,
                'limit_seconds': settings.accurate_winding_max_seconds,
                'previous_seams': report.pop('reconstruction_seams', None),
                'previous_local_repair': report.pop('reconstruction_local_repair', None)}
            report['reconstruction_validation'] = check
            emit('Остались дефекты поверхности: один повтор с более точным winding и тем же шагом; '
                 f'лимит вычисления поля {settings.accurate_winding_max_seconds:g} с.')
            started = time.monotonic()
            del result
            try:
                result, check = full_result(False, winding_beta=4.0,
                                            deadline=started+settings.accurate_winding_max_seconds)
                if time.monotonic()-started >= settings.accurate_winding_max_seconds:
                    raise TimeoutError('Уточнение winding остановлено по лимиту времени после расчёта поля.')
                retry.update(after=check, accepted=valid(check))
            except TimeoutError:
                retry['reason'] = 'winding_retry_time_limit'
                raise
            finally:
                retry['elapsed_seconds'] = time.monotonic()-started
    sharp['accepted'] = use_sharp
    report['reconstruction_validation'] = check
    return result


def repair_reconstruction_intersections(mesh, info, mm, settings, tracker, report, emit, *, initial_collisions=None,
                                        try_roundoff_repair=False, deadline=math.inf,
                                        stage='Локальное исправление воксельной поверхности'):
    """Keep bounded partial improvements and work on remaining collisions only."""
    from . import reduction as rd
    threshold = max(settings.local_fix_max_faces, int(info['triangles']*settings.local_fix_fraction))
    item = report['reconstruction_local_repair'] = {
        'attempted': False, 'accepted': False, 'before': info, 'threshold_faces': threshold,
        'tolerance_mm': settings.quality_mm*.25, 'maximum_tolerance_mm': settings.quality_mm*.5}
    if not (info['closed'] and info['topology_valid'] and 0 < info['self_intersecting_faces'] <= threshold):
        item['reason'] = 'outside_local_repair_limits'
        return mesh, info
    item['attempted'] = True
    started = time.monotonic()
    tracker.update(65, stage)
    emit(f"Воксельная поверхность: локальное исправление {info['self_intersecting_faces']} пересекающихся граней.")
    item['attempts'] = []
    best, best_info = mesh, info
    best_collisions = (mm.findSelfCollidingTrianglesBS(mm.MeshPart(mesh))
                       if initial_collisions is None else initial_collisions)

    def assess(candidate, attempt):
        nonlocal best, best_info, best_collisions
        candidate.invalidateCaches()
        if attempt['method'] in ('bounded_relax', 'boolean_seam_relax'):
            from .collisions import moved_face_conflicts
            affected = mm.getIncidentFaces(best.topology, region)
            hits = moved_face_conflicts(best, candidate, affected, mm, known=best_collisions)
            if hits is not None and (attempt['method'] == 'boolean_seam_relax' or
                                     hits.count() >= best_info['self_intersecting_faces']):
                attempt.update(local_collision_lower_bound=hits.count(), reason=(
                    'remaining_boolean_contacts' if attempt['method'] == 'boolean_seam_relax'
                    else 'no_local_improvement'))
                return False
        collisions = mm.findSelfCollidingTrianglesBS(mm.MeshPart(candidate))
        after = attempt['after'] = dict(topology_info(candidate, mm), self_intersecting_faces=collisions.count())
        if not after['closed'] or not after['topology_valid'] or not after['triangles']:
            attempt['reason'] = 'local_fix_invalid'
        elif after['components'] != info['components']:
            attempt['reason'] = 'local_fix_shell_count_changed'
        elif attempt['method'] == 'boolean_seam_relax' and after['self_intersecting_faces']:
            # Keep the established repair sequence's input intact on a miss.
            attempt['reason'] = 'remaining_boolean_contacts'
        elif after['self_intersecting_faces'] >= best_info['self_intersecting_faces']:
            attempt['reason'] = 'no_local_improvement'
        else:
            if mesh.topology == candidate.topology:
                proof = rd.vertex_displacement_bound(mesh, candidate, attempt['tolerance_mm'])
            else:
                proof = rd.verify_local_surface_bound(mesh, candidate, attempt['tolerance_mm'],
                    tracker.callback(65, 66, 'Проверка локального исправления'),
                    acceleration=report.get('acceleration'), emit=emit)
            attempt['verification'] = proof
            if proof.get('verified'):
                best, best_info, best_collisions = candidate, after, collisions
                attempt['retained'] = True
                item['best_remaining_faces'] = after['self_intersecting_faces']
                emit(f"Локальное исправление: осталось пересекающихся граней {collisions.count()}.")
                if valid(after):
                    item.update(attempt, accepted=True)
                    return True
            else:
                attempt['reason'] = proof.get('reason', 'local_fix_exceeds_tolerance')
        return False

    try:
        # No pack() between local edits: stable face ids permit a patch proof.
        # Every attempt is bounded against the original reconstruction, so the
        # per-pass error budget cannot accumulate along retained candidates.
        methods = [('bounded_relax', 2, 20, .25), ('bounded_relax', 3, 40, .25),
                   ('local_degeneracies', 1, 0, .25), ('bounded_relax', 1, 80, .25),
                   ('native_relax', 0, 0, .25), ('cut_and_fill', 0, 0, .25),
                   ('bounded_relax', 2, 80, .5), ('cut_and_fill', 0, 0, .5)]
        if try_roundoff_repair and info['self_intersecting_faces'] <= 64 and info['triangles'] <= DENSE_MESH_FACES:
            # Float32 contacts at a Boolean seam often need only the incident
            # vertices to move. Try the same scale used to separate STL fans.
            methods.insert(0, ('boolean_seam_relax', 0, 4, .01))
        for method, hops, iterations, fraction in methods:
            if time.monotonic() >= deadline:
                item.update(after=best_info, reason='local_time_budget')
                return best, best_info
            # Only a few residual faces may use the larger, still sub-voxel,
            # correction budget. It is always checked against the same origin.
            if fraction > .25 and best_info['self_intersecting_faces'] > 64:
                continue
            budget = settings.quality_mm*fraction
            attempt = {'method': method, 'input_intersecting_faces': best_info['self_intersecting_faces'],
                       'tolerance_mm': budget}
            item['attempts'].append(attempt)
            candidate = None
            try:
                candidate = mm.Mesh(best)
                if method in ('bounded_relax', 'boolean_seam_relax'):
                    attempt.update(region_hops=hops, iterations=iterations)
                    region = mm.getIncidentVerts(candidate.topology, best_collisions)
                    mm.expand(candidate.topology, region, hops)
                    params = mm.MeshRelaxParams()
                    params.region, params.iterations, params.force = region, iterations, .25
                    params.limitNearInitial = True
                    # STL fan separation uses .004*q with .01*q for the
                    # verified bound after float32 rounding.
                    params.maxInitialDist = budget*(.4 if method == 'boolean_seam_relax' else .98)
                    mm.relax(candidate, params)
                    if method != 'boolean_seam_relax' and mesh.topology == candidate.topology:
                        rd.clamp_displacements(mesh, candidate, budget*.98, mm)
                elif method == 'local_degeneracies':
                    region = mm.FaceBitSet(best_collisions)
                    mm.expand(candidate.topology, region, hops)
                    params = mm.FixMeshDegeneraciesParams()
                    params.region = region
                    params.mode = mm.FixMeshDegeneraciesParams.Mode.Decimate
                    params.maxDeviation = budget*.1
                    params.tinyEdgeLength = settings.quality_mm*.001
                    params.maxAngleChange = -1
                    mm.fixMeshDegeneracies(candidate, params)
                else:
                    params = mm.FixSelfIntersectionSettings()
                    params.method = (mm.FixSelfIntersectionMethod.Relax if method == 'native_relax'
                                     else mm.FixSelfIntersectionMethod.CutAndFill)
                    params.mimicPatch = True
                    params.touchIsIntersection = False
                    mm.SelfIntersections.fix(candidate, params)
                if assess(candidate, attempt):
                    return best, best_info
            except (RuntimeError, MemoryError) as exc:
                attempt.update(reason='local_fix_native_error', detail=str(exc))
            del candidate
        item.update(after=best_info, partial_improvement=best is not mesh, reason='remaining_local_intersections')
    finally:
        item['elapsed_seconds'] = time.monotonic()-started
        emit(f"Локальное исправление воксельной поверхности: {'принято' if item['accepted'] else 'отклонено'}; "
             f"{item['elapsed_seconds']:.2f} с" + (f" [{item['reason']}]" if item.get('reason') else '.'))
    return best, best_info


def local_repair(mesh, info, mm, settings, tracker, report, emit, *, finish_residual=False):
    threshold = max(settings.local_fix_max_faces, int(info['triangles']*settings.local_fix_fraction))
    item = report['local_repair'] = {'threshold_faces': threshold, 'attempted': False, 'accepted': False}
    if not 0 < info['self_intersecting_faces'] <= threshold:
        return None, None
    tracker.update(31, 'Локальное устранение самопересечений')
    started = time.monotonic()
    item.update(attempted=True, before=info)
    try:
        candidate = mm.Mesh(mesh)
        params = mm.FixSelfIntersectionSettings()
        params.method = mm.FixSelfIntersectionMethod.CutAndFill
        mm.SelfIntersections.fix(candidate, params)
        candidate.pack()
        after = diagnostics(candidate, mm)
        item['after'] = after
        if (finish_residual and after['closed'] and after['topology_valid']
                and 0 < after['self_intersecting_faces'] < info['self_intersecting_faces']
                and after['self_intersecting_faces'] <= 64):
            edits = {'acceleration': report.get('acceleration'), 'warnings': []}
            candidate, after = repair_reconstruction_intersections(candidate, after, mm, settings, tracker,
                edits, emit, stage='Исправление остаточных пересечений после CutAndFill')
            item.update(after=after, residual_repair=edits['reconstruction_local_repair'])
        if valid(after):
            if info['closed']:
                check = item['fidelity'] = level_set_distances(mesh, candidate, mm, settings.quality_mm,
                    allow_local=not settings.strict_tolerance, acceleration=report.get('acceleration'))
                if not check['accepted']:
                    item['reason'] = 'local_fix_exceeds_tolerance'
                    return None, None
            item['accepted'] = True
            from .inspection import shell_summary
            _, item['shells'] = shell_summary(candidate, mm)
            return candidate, after
        item['reason'] = 'local_fix_invalid'
    except (RuntimeError, MemoryError) as exc:
        item.update(reason='local_fix_failed', detail=str(exc))
    finally:
        item['elapsed_seconds'] = time.monotonic()-started
        report['steps'].append({'name': 'Локальное устранение самопересечений', **item})
        emit(f"CutAndFill: {'принят' if item['accepted'] else 'отклонён'}; "
             f"{info['self_intersecting_faces']} → {item.get('after', {}).get('self_intersecting_faces', '—')}; "
             f"{item['elapsed_seconds']:.2f} с; compute_device=cpu_native_parallel.")
    return None, None



def clean_json(value):
    """Reports remain serializable even when an SDK diagnostic is non-finite."""
    if isinstance(value, dict):
        return {str(k): clean_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean_json(v) for v in value]
    if isinstance(value, np.generic):
        return clean_json(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def publish_stl(source, target):
    # Windows rename is no-replace and works on filesystems without hard links.
    if os.name == 'nt':
        os.rename(source, target)
    else:
        os.link(source, target)


def cleanup_exported(exported, path, mm, settings, tracker, report, folder, emit, shape_reference=None):
    """Compatibility name; cleanup and validation now stay entirely in memory."""
    started = time.monotonic()
    item = {'accepted': False, 'before': report['after']['triangles']}
    try:
        candidate = mm.Mesh(exported)
        params = mm.FixMeshDegeneraciesParams()
        params.mode = mm.FixMeshDegeneraciesParams.Mode.Decimate
        params.maxDeviation = settings.quality_mm*.01
        params.tinyEdgeLength = settings.quality_mm*.001
        params.cb = tracker.callback(78, 79, 'Очистка вырожденных граней')
        mm.fixMeshDegeneracies(candidate, params)
        candidate.invalidateCaches()
        candidate.pack()
        info = diagnostics(candidate, mm)
        if not valid(info) or not indexable(candidate, mm):
            item['reason'] = 'cleanup_topology_changed'
        elif info['components'] != report['after']['components']:
            item['reason'] = 'cleanup_shell_count_changed'
        elif not same_closed_surface_topology(report['after'], info):
            item['reason'] = 'cleanup_topology_changed'
        elif shape_reference is not None:
            checked = item['level_set_source_check'] = level_set_distances(
                shape_reference, candidate, mm, settings.quality_mm, allow_local=not settings.strict_tolerance,
                acceleration=report.get('acceleration'))
            if not checked['accepted']:
                item['reason'] = 'level_set_distance_exceeds_step'
        if 'reason' not in item:
            exported = candidate
            report['after'] = info
            item.update(accepted=True, after=info['triangles'])
    except (RuntimeError, MemoryError) as exc:
        item.update(reason='cleanup_native_error', detail=str(exc))
    item['elapsed_seconds'] = time.monotonic()-started
    report['degenerate_cleanup'] = item
    report['steps'].append({'name': 'Очистка вырожденных граней', **item})
    emit(f"Очистка: {item['elapsed_seconds']:.2f} с; compute_device=cpu_native_parallel.")
    if not item['accepted']:
        message = 'Очистка вырожденных граней отклонена. Сохранена сетка до очистки. ['+item['reason']+']'
        emit(message)
        report['warnings'].append(message)
    return exported


def _protect_repaired_features(prepared, report):
    if report.get('surface_union', {}).get('method') == 'contact_hull':
        prepared['protect_thin_contacts'] = True
    backing = report.get('relief_backing', {})
    if backing.get('accepted'):
        prepared['back_planes'] = [d for d in backing['details']
                                   if d.get('recognition') == 'relief_envelope' or 'wall_recovery' in d]


def simplify_attempts(exported, tmp, mm, settings, tracker, report, emit, workdir, shape_reference=None):
    """Search measured error against the unchanged repaired reference; prove once."""
    from . import reduction as rd
    from .local_tolerance import accept_measured, LOCAL_FACTOR
    original = report['after']
    mode = 'proven' if settings.strict_tolerance else 'measured_not_proven'
    target = .95 * settings.quality_mm
    summary = {'requested': True, 'accepted': False, 'before': original['triangles'],
               'after': original['triangles'], 'tolerance_mm': settings.quality_mm,
               'measured_target_mm': target, 'scale_range': [0., .8],
               'reference_volume_mm3': original['signed_volume_mm3'],
               'max_relative_volume_change': MAX_SIMPLIFICATION_VOLUME_CHANGE,
               'strict_tolerance': settings.strict_tolerance, 'mode': mode,
               'input_triangles': report.get('before', {}).get('triangles'), 'attempts': []}
    report['simplification'] = summary
    emit('Режим допуска: '+('доказано (строгая проверка).' if settings.strict_tolerance else 'измерено (вершины в обе стороны).'))
    started = time.monotonic()
    shellwise = False
    prepared = None

    tracker.update(76, 'Подготовка к упрощению')

    dense = settings.simplify_curved and original['triangles'] >= DENSE_MESH_FACES
    contact_hull = report.get('surface_union', {}).get('method') == 'contact_hull'

    protect_after = 1 if contact_hull else 2
    oversize = dense and original['triangles'] > OUTPUT_FACE_BUDGET
    near_budget = None
    hotspots = None
    failed_patch = None
    protectable = (not dense and settings.simplify_curved and original['components'] == 1
                   and not settings.strict_tolerance and report.get('algorithm') not in
                   {'sparse_openvdb_winding', 'closed_openvdb_level_set'})
    guarded = report.get('adaptive_repair', {}).get('before_reduction', {}).get('accepted', False)
    # Protected strips keep their pre-reduction bound. A fresh QEM pass
    # cannot buy back any of the tolerance already used by these walls.
    backing = report.get('relief_backing', {})
    protected_bound = max((d['wall_recovery']['upper_bound_mm'] for d in backing.get('details', ())
                           if backing.get('accepted') and d.get('verify_base') and 'wall_recovery' in d), default=0.)
    if protected_bound:
        summary['protected_wall_bound_mm'] = protected_bound
    distance_cache = None
    if not dense and not settings.strict_tolerance and report.get('acceleration', {}).get('cuda_available'):
        distance_cache = {'acceleration': report['acceleration'], 'quality': settings.quality_mm}

    def propose(factor, phase, base=None, *, protect_contacts=False):
        nonlocal shellwise, prepared
        working = exported if base is None else base
        item = {'attempt': len(summary['attempts'])+1, 'phase': phase, 'shellwise': shellwise,
                'input_triangles': working.topology.numValidFaces(),
                'error_scale': factor, 'max_error_mm': settings.quality_mm*factor, 'checkpoints': []}
        compact_base = ((base is not None and item['input_triangles'] <= OUTPUT_FACE_BUDGET) or
                        (best is not None and best[1]['triangles'] <= OUTPUT_FACE_BUDGET))
        summary['attempts'].append(item)
        t = time.monotonic()
        last_valid = None

        def checkpoint(candidate, stages):
            nonlocal last_valid, near_budget, hotspots, failed_patch
            check = {'pass': len(stages), 'stages': stages}
            item['checkpoints'].append(check)
            if candidate.topology.numValidFaces() >= working.topology.numValidFaces():
                check['reason'] = 'no_reducible_edges'
                return False
            callback = tracker.callback(86, 88, 'Проверка упрощённой сетки')
            if dense:
                collisions = mm.findSelfCollidingTrianglesBS(mm.MeshPart(candidate), callback)
                info = dict(topology_info(candidate, mm), self_intersecting_faces=collisions.count())
                if (0 < collisions.count() <= 64 and info['triangles'] <= original['triangles']//2
                        and info['closed'] and info['topology_valid']):
                    # One local movement of a private candidate. Its result must
                    # pass the same whole-surface checks against the original.
                    region = mm.getIncidentVerts(candidate.topology, collisions)
                    mm.expand(candidate.topology, region, 2)
                    params = mm.MeshRelaxParams()
                    params.region, params.iterations, params.force = region, 15, .25
                    params.limitNearInitial, params.maxInitialDist = True, settings.quality_mm*.15
                    mm.relax(candidate, params)
                    check['local_relax'] = {'initial_intersecting_faces': collisions.count(),
                                            'limit_mm': params.maxInitialDist}
                    info = diagnostics(candidate, mm)
            else:
                geometry = {}
                info = diagnostics(candidate, mm, callback, geometry=geometry)
                if (protectable and last_valid is None and best is None and
                        (item['attempt'] == protect_after or phase == 'protected_surface')):
                    failed_patch = (candidate, geometry['collisions'])
            if not valid(info) and mm.findDegenerateFaces(mm.MeshPart(candidate)).count():
                cleanup_report = {'after': info, 'steps': [], 'warnings': []}
                candidate = cleanup_exported(candidate, None, mm, settings, tracker, cleanup_report, None, emit)
                info = cleanup_report['after']
                check['cleanup'] = cleanup_report['degenerate_cleanup']
            check['candidate'] = info
            check['delta_volume_mm3'] = info['signed_volume_mm3']-original['signed_volume_mm3']
            check['delta_bound_mm3'] = min(MAX_SIMPLIFICATION_VOLUME_CHANGE*original['signed_volume_mm3'],
                                           settings.quality_mm*exported.area())
            if info['self_intersecting_faces'] and info['closed'] and info['topology_valid']:
                check['reason'] = 'self_intersections'
            elif not valid(info):
                check['reason'] = 'topology_changed'
            elif not indexable(candidate, mm):
                check['reason'] = 'duplicate_edges_or_faces'
            elif info['components'] != original['components']:
                check['reason'] = 'kept_shell_count_changed'
            elif not same_closed_surface_topology(original, info):
                check['reason'] = 'genus_changed'
            elif abs(check['delta_volume_mm3']) > check['delta_bound_mm3']:
                check['reason'] = 'volume_changed'
            else:
                tracker.update(88, f"Подбор допуска: {item['attempt']}")
                verification = check['verification'] = {'verified': False, 'mode': 'measured_not_proven',
                    'reference': 'repaired_mesh_before_simplification',
                    'method': 'bidirectional_vertices_to_surface'}
                deviation = rd.measured_distance(exported, candidate, mm, verification, None, distance_cache)
                verification['max_deviation_mm'] = deviation
                compact = info['triangles'] <= OUTPUT_FACE_BUDGET
                compact_saved = compact_base or (last_valid is not None and last_valid[1]['triangles'] <= OUTPUT_FACE_BUDGET)
                allow_local = (not settings.strict_tolerance and not compact_saved and
                               not guarded and not job_audit.protected(report, settings) and phase != 'protected_surface')
                admissible = math.isfinite(deviation) and deviation <= target
                if not admissible and not settings.strict_tolerance and (not oversize or compact):
                    admissible = deviation <= settings.quality_mm
                    if not admissible and allow_local:
                        admissible = accept_measured(exported, candidate, mm, settings.quality_mm, verification,
                                                     report.get('acceleration'))
                reserve_for_proof = (settings.strict_tolerance and oversize and compact and
                                     target < deviation <= settings.quality_mm)
                if admissible or reserve_for_proof:
                    if shape_reference is not None:
                        source_check = check['level_set_source_check'] = level_set_distances(
                            shape_reference, candidate, mm, settings.quality_mm, allow_local=allow_local,
                            acceleration=report.get('acceleration'))
                        if not source_check['accepted']:
                            check['reason'] = 'level_set_distance_exceeds_step'
                            return False
                    if deviation > target:
                        check['acceptance_limit_mm'] = (LOCAL_FACTOR if deviation > settings.quality_mm else 1.)*settings.quality_mm
                    if reserve_for_proof:
                        if near_budget is None or info['triangles'] < near_budget[1]['triangles']:
                            near_budget = candidate, info, item
                            item.update(check)
                        return False
                    if last_valid is None or info['triangles'] < last_valid[1]['triangles']:
                        last_valid = candidate, info, check
                    if ('local_allowance' in verification or
                            'local_allowance' in check.get('level_set_source_check', {})):
                        check['used_local_allowance'] = True
                    # Keep the checked snapshot and stop multi-pass QEM here if
                    # a further pass would spend an already extended budget.
                    return not check.get('used_local_allowance')
                if (oversize and near_budget is None and phase == 'conservative_seed' and
                        prepared['candidate'] is exported and info['triangles'] <= OUTPUT_FACE_BUDGET and
                        settings.quality_mm < deviation <= 1.2*settings.quality_mm):
                    hotspots = rd.deviation_hotspots(exported, candidate, mm, settings.quality_mm,
                                                     report.get('acceleration'))
                    check['localized_hotspots'] = len(hotspots)
                check['reason'] = 'sample_exceeds_tolerance'
            emit(f"Попытка {item['attempt']}, проход {len(stages)} отклонён: {rd.reason_text(check['reason'])}")
            return False

        try:
            reduce = rd.propose_reduction_by_shell if shellwise else rd.propose_reduction
            # Keep the whole-mesh -> per-shell fallback. A single body also
            # retains safe intermediate QEM passes against the same reference.
            per_pass = original['components'] == 1 and not shellwise and not dense
            options = {'checkpoint': checkpoint} if per_pass else {}
            deferred = []
            # A repaired crossing is a fragile edge constraint. Test each
            # pass there immediately so the first failure can protect the
            # local feature within the same search budget. Also stop
            # speculating once an earlier scale failed on this surface.
            if (per_pass and not settings.strict_tolerance and settings.simplify_curved
                    and phase == 'search' and original['triangles'] >= 5000
                    and not contact_hull and report.get('surface_union', {}).get('method') != 'verified_seams'
                    and not any(a.get('reason') for a in summary['attempts'])
                    and report.get('algorithm') in {'surface_repair', 'solid_union', 'surface_solid_union'}):
                options['deferred'] = deferred
            if dense or contact_hull:
                options['single_pass'] = True
            if phase == 'budget_endpoints':
                options['target_faces'] = OUTPUT_FACE_BUDGET * 98 // 100
                options['endpoint_only'] = True
            if phase in {'protected_seed', 'protected_surface'}:
                options.update(frozen_points=hotspots, single_pass=True)
            if protect_contacts:
                options['protect_contacts'] = True
            if phase in {'protected_seed', 'endpoint_retry', 'dense_seed', 'conservative_seed', 'compact_endpoints'}:
                options['endpoint_only'] = True
            if not shellwise:
                if base is None and prepared is None:
                    prepared = rd.prepare_reduction(exported, mm, components=original['components'])
                    summary['preparation_seconds'] = time.monotonic()-t
                options['prepared'] = prepared if base is None else rd.prepare_reduction(
                    base, mm, components=original['components'])
                _protect_repaired_features(options['prepared'], report)
            candidate, stages = reduce(working, mm, settings, tracker, error_scale=factor,
                preserve_planar_corners=report.get('algorithm') in {
                    'surface_repair', 'solid_union', 'surface_solid_union', 'grouped_solid_union', 'closed_components_preserved'}, **options)
            if not item['checkpoints']:
                checkpoint(candidate, stages)
            if deferred:
                item['deferred_passes'] = len(deferred)
                # No earlier stage gets a fresh error budget. The same
                # checkpoint measures each one against the original body.
                while deferred and last_valid is None:
                    previous, passes = deferred.pop()
                    previous.pack()
                    checkpoint(previous, passes)
                item['skipped_checks'] = len(deferred)
                deferred.clear()
            if not item['checkpoints']:
                item.update(reason='no_reducible_edges', stages=stages)
            elif last_valid is None:
                item.update(item['checkpoints'][-1])
        except (RuntimeError, MemoryError) as exc:
            item.update(reason='native_error', detail=str(exc))
        finally:
            item['elapsed_seconds'] = time.monotonic()-t
            emit(f"Упрощение, попытка {item['attempt']}: {item['elapsed_seconds']:.2f} с; compute_device=cpu_native_parallel.")
            if item.get('reason') and last_valid is None:
                emit(f"Попытка {item['attempt']} отклонена: {rd.reason_text(item['reason'])}")
        if last_valid is not None:
            candidate, info, selected = last_valid
            if item['checkpoints'][-1].get('reason') or item.get('reason'):
                item['stopped_reason'] = item.get('reason') or item['checkpoints'][-1]['reason']
                emit(f"Сохранён проверенный проход {selected['pass']} попытки {item['attempt']}.")
            item.pop('reason', None)
            item.update(selected)
            return candidate, info, item
        if not dense and item.get('reason') in {'topology_changed', 'kept_shell_count_changed', 'self_intersections'} and not shellwise \
                and original['components'] > 1:
            shellwise = True
            summary['shellwise'] = True
            emit('Общее упрощение меняет оболочки; упрощение каждой оболочки отдельно.')
            return propose(factor, phase)
        return None, None, item

    best = seed = None
    if dense:
        summary['search_strategy'] = 'progressive_dense'
        # Start with existing vertices. Typically a voxel surface loses most
        # faces in this step. Only a rejected seed permits one dense retry.
        seeds = ((.15625, 'dense_seed'), (.04, 'conservative_seed'))
        # An STL can load as many pieces and become one body after welding.
        # Compare to the actual surface submitted to the winding reconstruction.
        source = report.get('after_hole_filling') or report.get('before', {})
        if (report.get('algorithm') == 'sparse_openvdb_winding' and source.get('components') == 1
                and original['components'] == 1 and original['triangles'] >= 4*OUTPUT_FACE_BUDGET
                and original['triangles'] >= 40*source['triangles']):
            seeds = tuple(reversed(seeds))
        for factor, phase in seeds:
            candidate, info, item = propose(factor, phase)
            if candidate is not None:
                seed = best = candidate, info, item
                summary['search_stop'] = 'accepted_seed'
                if item.get('used_local_allowance'):
                    summary['search_stop'] = 'accepted_isolated_deviation'
                    break
                if (info['triangles'] <= min(original['triangles']//8, OUTPUT_FACE_BUDGET) and
                        item['verification']['max_deviation_mm'] >= .8*target):
                    summary['search_stop'] = 'dense_seed_near_budget'
                    break
                if info['triangles'] <= original['triangles']//2:
                    for _ in range(2):
                        previous = best[1]['triangles']
                        used = best[2]['verification']['max_deviation_mm']
                        scale = min(target/2, max(target-used, 0.)/2)/settings.quality_mm
                        if not scale:
                            break
                        candidate, info, item = propose(scale, 'compact_refinement', base=best[0])
                        if candidate is None:
                            if item.get('reason') in {'self_intersections', 'level_set_distance_exceeds_step',
                                                      'sample_exceeds_tolerance', 'volume_changed'}:
                                candidate, info, item = propose(.15625, 'compact_endpoints', base=best[0])
                                if candidate is not None:
                                    best = candidate, info, item
                                    summary['search_stop'] = 'accepted_endpoint_refinement'
                            break
                        best = candidate, info, item
                        if item.get('used_local_allowance'):
                            summary['search_stop'] = 'accepted_isolated_deviation'
                            break
                        summary['search_stop'] = 'accepted_refinement'
                        if info['triangles'] > previous*.97:
                            break
                break
            if item.get('reason') == 'no_reducible_edges':
                break
        if near_budget is not None and (best is None or best[1]['triangles'] > OUTPUT_FACE_BUDGET):
            best = seed = near_budget
            best[2].pop('reason', None)
            summary['search_stop'] = 'accepted_within_requested_tolerance'
        if (best is not None and OUTPUT_FACE_BUDGET < best[1]['triangles'] <= 2*OUTPUT_FACE_BUDGET
                and original['components'] == 1 and not best[2].get('used_local_allowance')):
            # Reduce only the missing fraction on an already validated seed. An
            # unrestricted second pass can destroy thin contacts far below the cap.
            candidate, info, item = propose(.15625, 'budget_endpoints', base=best[0])
            if candidate is not None and info['triangles'] <= OUTPUT_FACE_BUDGET:
                best = candidate, info, item
                summary['search_stop'] = 'accepted_budget_refinement'
        if best is None and hotspots is not None and len(hotspots):
            candidate, info, item = propose(.04, 'protected_seed')
            if candidate is not None:
                best = seed = candidate, info, item
                summary['search_stop'] = 'accepted_protected_seed'
            elif near_budget is not None:
                best = seed = near_budget
                best[2].pop('reason', None)
                summary['search_stop'] = 'accepted_within_requested_tolerance'
        if best is None:
            summary['search_stop'] = 'dense_seed_unavailable'
    low, high = 0., .8
    for iteration in range(0 if dense else 6):
        # A contact or a protected back shares the nominal budget with
        # repair. Start conservatively, then bisect the measured bracket.
        if iteration == 0:
            factor = target/settings.quality_mm/(3 if contact_hull else 2)
        else:
            factor = (low+high)/2
        # A contact hull already identifies vulnerable seams. Protect on first failure.
        # Reuse the collision set (or measure the outliers only once), and
        # freeze that neighbourhood on a fresh copy of the repaired surface.
        if iteration == protect_after and best is None and failed_patch is not None:
            from .adaptive import EXTRA_SECONDS, retry
            rejected, hits = failed_patch
            failed_patch = None
            last = summary['attempts'][-1]
            # Contact hulls use one QEM pass. Reserve that single pass,
            # then recheck the actual remaining budget after locating defects.
            # Reserving three passes up front sent busy machines straight
            # into a much more expensive series of unprotected retries.
            remaining = EXTRA_SECONDS - report.get('adaptive_repair', {}).get('elapsed_seconds', 0.)
            estimate = (1 if contact_hull else 3)*last['elapsed_seconds']
            if (estimate < remaining and
                    ((last.get('reason') == 'self_intersections' and 0 < hits.count() <= 64) or
                     last.get('reason') == 'sample_exceeds_tolerance')):
                with retry(report, 'protect_features') as (trial, stop):
                    if trial is not None:
                        # A trial can both intersect and exceed the distance
                        # budget. Protect both defects in the same QEM retry.
                        hotspots = rd.collision_hotspots(rejected, hits) if hits.count() else []
                        outliers = rd.deviation_hotspots(exported, rejected, mm, settings.quality_mm,
                                                         report.get('acceleration'))
                        if hotspots and outliers:
                            from .surface_recovery import face_hotspots
                            extra = face_hotspots(exported, rejected, mm, settings.quality_mm,
                                                  report.get('acceleration'), stop)
                            trial.update(collision_points=len(hotspots), vertex_outliers=len(outliers),
                                         face_outliers=len(extra))
                            hotspots.extend(extra)
                        hotspots.extend(outliers)
                        trial.update(points=len(hotspots), cause=last['reason'])
                        if hotspots:
                            # A displacement near a repaired Boolean seam can
                            # originate on either of two close surface fans.
                            # Lock both even when the first miss was distance only.
                            seam = report.get('surface_union', {}).get('method') == 'verified_seams'
                            protect = bool(hits.count()) or seam
                            trial['protect_contacts'] = protect
                            candidate, info, item = propose(last['error_scale'], 'protected_surface',
                                                            protect_contacts=protect)
                            # New collapses can create a second contact at the
                            # edge of the locked region. Reuse all earlier locks.
                            if (candidate is None and item.get('reason') == 'self_intersections'
                                    and failed_patch and 0 < failed_patch[1].count() <= 64
                                    and (failed_patch[1].count() < hits.count() or (seam and not hits.any()))
                                    ):
                                more = rd.collision_hotspots(*failed_patch)
                                added = sorted(set(more)-set(map(tuple, hotspots)))
                                if added:
                                    hotspots.extend(added)
                                    trial['extra_contacts'] = len(added)
                                    candidate, info, item = propose(last['error_scale'], 'protected_surface',
                                                                    protect_contacts=True)
                            failed_patch = None
                            # The budget limits new work. Never throw away a
                            # fully validated result already paid for.
                            if candidate is not None:
                                best = candidate, info, item
                                trial['accepted'] = True
                                summary['search_stop'] = 'accepted_protected_surface'
                                break
                            trial['reason'] = item.get('reason', 'time_budget')
                        else:
                            trial['reason'] = 'time_budget' if hotspots else 'no_isolated_defect'
            del rejected, hits
        # Similar to disabling OptimalPlacement in MeshLab. Reuse one probe
        # from the existing budget only after three failed free placements.
        # Retain the original repaired mesh as the distance reference.
        if (iteration == 3 and best is None and settings.simplify_curved and original['components'] == 1 and
                all(a.get('reason') in {'self_intersections', 'sample_exceeds_tolerance', 'volume_changed'}
                    for a in summary['attempts'])):
            previous_scale = summary['attempts'][-1]['error_scale']
            candidate, info, item = propose(previous_scale, 'endpoint_retry')
            if candidate is not None:
                best = candidate, info, item
                summary['search_stop'] = 'valid_endpoint_retry'
                break
            continue
        candidate, info, item = propose(factor, 'search')
        if candidate is None:
            high = factor
            if item.get('reason') == 'no_reducible_edges':
                break
        else:
            low = factor
            # QEM is not strictly monotone in scale. Retain the smallest valid
            # candidate, even if a later, larger scale gives a worse mesh.
            if best is None or info['triangles'] < best[1]['triangles']:
                best = candidate, info, item
            if contact_hull:
                summary['search_stop'] = 'accepted_protected_contacts'
                break
            if item.get('used_local_allowance'):
                summary['search_stop'] = 'isolated_deviation_reached'
                break
            if (not settings.strict_tolerance and item.get('pass', 0) >= 3
                    and info['triangles'] <= original['triangles']*.5
                    and max(protected_bound, item['verification']['max_deviation_mm']) >= .8*settings.quality_mm):
                # All three passes already succeeded. A larger single-pass
                # error often prevents the second and third passes altogether.
                summary['search_stop'] = 'multi_pass_near_budget'
                break
            if item['verification']['max_deviation_mm'] < settings.quality_mm*1e-4:
                # Exact planar collapse has no unused curved error budget.
                break
            if item['verification']['max_deviation_mm'] >= target*.99:
                summary['search_stop'] = 'within_one_percent_of_measured_target'
                break

    # Strict proof is intentionally outside the binary search. Each proof and
    # every retry uses the original repaired surface, never the previous pass.
    if best is not None and settings.strict_tolerance:
        for proof_attempt in range(3):
            candidate, info, item = best
            t = time.monotonic()
            try:
                verification = rd.verify_surface_bound(exported, candidate, settings.quality_mm,
                    tracker.callback(88, 96, f'Строгая проверка допуска: {proof_attempt+1}/3'),
                    acceleration=report['acceleration'], emit=emit)
            except (RuntimeError, MemoryError) as exc:
                verification = {'verified': False, 'reason': 'native_error', 'detail': str(exc)}
            verification['mode'] = mode
            verification['reference'] = 'repaired_mesh_before_simplification'
            item['measured_verification'] = item['verification']
            item['verification'] = verification
            item['proof_seconds'] = time.monotonic()-t
            if verification.get('verified'):
                verification['max_deviation_mm'] = verification['upper_bound_mm']
                break
            item['reason'] = verification.get('reason', 'distance_not_confirmed')
            best = None
            if dense:
                if seed is not None and seed[2] is not item:
                    best = seed
                    continue
                break
            if proof_attempt < 2:
                candidate, info, item = propose(item['error_scale']*.8, 'proof_retry')
                if candidate is not None:
                    best = candidate, info, item
                else:
                    break

    accepted = exported
    if best is not None:
        accepted, info, item = best
        report['after'] = info
        summary.update(accepted=True, after=info['triangles'], accepted_attempt=item['attempt'],
                       acceptance_limit_mm=item.get('acceptance_limit_mm', target),
                       error_scale=item['error_scale'], stages=item['stages'], verification=item['verification'])
        if 'level_set_source_check' in item:
            summary['level_set_source_check'] = item['level_set_source_check']
    else:
        item = summary['attempts'][-1]
        summary['reason'] = item.get('reason', 'native_error')
        summary['reason_ru'] = rd.reason_text(summary['reason'])
        summary['verification'] = item.get('verification', {})
        emit('Сохранена сетка без упрощения. ' + summary['reason_ru'])
        if summary['reason'] != 'no_reducible_edges':
            report['warnings'].append('Вариант общего упрощения отклонён. '+summary['reason_ru'])
    summary['elapsed_seconds'] = time.monotonic()-started
    emit(f"Упрощение: {summary['before']:,} → {summary['after']:,} треугольников.")
    report['steps'].append({'name': 'Упрощение', 'elapsed_seconds': summary['elapsed_seconds']})
    return accepted


def finish_planar_faces(reference, current, mm, settings, tracker, report, emit, shape_reference=None):
    """Remove planar partition seams, without renewing the total error budget."""
    from . import reduction as rd
    before = report['after']
    item = report['planar_finish'] = {'requested': True, 'accepted': False,
                                     'before': before['triangles'], 'after': before['triangles']}
    started = time.monotonic()
    tracker.update(94, 'Финальное схлопывание плоских участков')
    try:
        # Existing vertices and ridge corners stay fixed. A single unpartitioned
        # pass removes the artificial seams left by parallel general decimation.
        planar = replace(settings, simplify_curved=False, collapse_coplanar=True)
        # A simplified whole body can have <50 faces. The general reducer's
        # small-shell exclusion must not disable its planar finishing pass.
        prepared = {'candidate': current, 'protected': None, 'protected_count': 0}
        _protect_repaired_features(prepared, report)
        candidate, stages = rd.propose_reduction(current, mm, planar, tracker, error_scale=.001, prepared=prepared)
        item['stages'] = stages
        if candidate.topology.numValidFaces() >= before['triangles']:
            item['reason'] = 'no_reducible_edges'
            return current
        after = item['candidate'] = diagnostics(candidate, mm)
        if not valid(after) or not same_closed_surface_topology(before, after) or not indexable(candidate, mm):
            item['reason'] = 'planar_finish_topology_changed'
            return current
        if abs(after['signed_volume_mm3'] / reference.volume() - 1) > MAX_SIMPLIFICATION_VOLUME_CHANGE:
            item['reason'] = 'volume_changed'
            return current
        # Always compare to the original repaired surface, not the preceding
        # simplified mesh. No independent second tolerance can accumulate.
        proof = item['verification'] = {'verified': False, 'mode': 'measured_not_proven',
            'reference': 'repaired_mesh_before_simplification',
            'method': 'bidirectional_vertices_to_surface'}
        from .local_tolerance import accept_measured
        cache = None if settings.strict_tolerance else dict(
            acceleration=report.get('acceleration', {'cuda_disabled': True}),
            quality=settings.quality_mm, endpoint_pass=True)
        measured = rd.measured_distance(reference, candidate, mm, proof, None, cache)
        proof['max_deviation_mm'] = measured
        compact_saved = current is not reference and before['triangles'] <= OUTPUT_FACE_BUDGET
        previous = report.get('simplification', {})
        if not previous.get('accepted'):
            previous = {}
        # Preserve the limit actually achieved against each reference. A seed
        # already using a local allowance can still shed planar seams if it
        # passes the complete audit against that same original surface again.
        prior_local = previous.get('verification', {}).get('local_allowance', {}).get('accepted', False)
        guarded = report.get('adaptive_repair', {}).get('before_reduction', {}).get('accepted', False)
        allow_local = not job_audit.protected(report, settings) and not guarded and (not compact_saved or prior_local)
        if settings.strict_tolerance:
            admissible = math.isfinite(measured) and measured <= settings.quality_mm*.95
        elif allow_local:
            admissible = accept_measured(reference, candidate, mm, settings.quality_mm, proof, report.get('acceleration'))
        else:
            admissible = measured <= settings.quality_mm
        if not admissible:
            item['reason'] = 'planar_finish_exceeds_total_tolerance'
            return current
        if shape_reference is not None:
            prior_source_local = previous.get('level_set_source_check', {}).get('local_allowance', {}).get('accepted', False)
            allow_source_local = not settings.strict_tolerance and (not compact_saved or prior_source_local)
            source_check = item['level_set_source_check'] = level_set_distances(
                shape_reference, candidate, mm, settings.quality_mm, allow_local=allow_source_local,
                acceleration=report.get('acceleration'))
            if not source_check['accepted']:
                item['reason'] = 'level_set_distance_exceeds_step'
                return current
        if settings.strict_tolerance:
            proof = item['verification'] = rd.verify_surface_bound(reference, candidate, settings.quality_mm,
                tracker.callback(94, 96, 'Строгая проверка финальных плоскостей'),
                acceleration=report.get('acceleration'), emit=emit)
            if not proof.get('verified'):
                item['reason'] = proof.get('reason', 'planar_finish_bound_unconfirmed')
                return current
        item.update(accepted=True, after=after['triangles'])
        report['after'] = after
        return candidate
    except (RuntimeError, MemoryError) as exc:
        item.update(reason='planar_finish_native_error', detail=str(exc))
        return current
    finally:
        item['elapsed_seconds'] = time.monotonic()-started
        report['steps'].append({'name': 'Финальное схлопывание плоских участков',
                               'elapsed_seconds': item['elapsed_seconds'], 'accepted': item['accepted']})
        emit(f"Финальные плоскости: {item['before']:,} → {item['after']:,} треугольников; "
             f"{item['elapsed_seconds']:.2f} с." + (f" [{item['reason']}]" if item.get('reason') else ''))



def run(source, destination=None, settings=Settings(), emit=lambda message: None,
        progress=lambda event: None, work_dir=None, *, array_output=None, checkpoint=None, checked_advice=None,
        surface_only=False):
    from .storage import create_job, remove_job
    settings.validate()
    source = Path(source).resolve()
    if not source.is_file():
        raise ValueError('Входной файл не найден.')
    if source.suffix.lower() not in {'.stl', '.obj', '.ply'}:
        raise ValueError('Поддерживаются STL, OBJ и PLY.')
    target = Path(destination).resolve() if destination else None
    if array_output is not None:
        array_output = tuple(Path(path).resolve() for path in array_output)
        if target or len(array_output) != 2 or len(set(array_output)) != 2 or source in array_output:
            raise ValueError('Для индексированной сетки нужны два разных выходных файла, отдельно от STL.')
        if any(path.exists() for path in array_output):
            raise ValueError('Выходные файлы сетки уже существуют.')
    if target:
        if target == source or any(Path(str(target)+suffix).exists() for suffix in ('', '.json', '.deviation.npz')):
            raise ValueError('Выходной файл уже существует. Исходники и результаты не перезаписываются.')
        if not target.parent.is_dir() or target.suffix.lower() != '.stl':
            raise ValueError('Нужна существующая папка и новое имя STL.')
    owned = work_dir is None
    folder = create_job(settings.temp_directory) if owned else Path(work_dir).resolve()
    folder.mkdir(parents=True, exist_ok=True)
    report = {}
    started = time.monotonic()
    try:
        from .work import collecting
        with collecting(report):
            report = _run(source, settings, emit, progress, folder, report, array_output=array_output,
                          checkpoint=checkpoint, checked_advice=checked_advice, surface_only=surface_only)
        job_audit.finish(report, settings)
        # audit.finish already accounts for fragments that collapsed during
        # welding. Their presence cannot excuse an unrelated exterior loss.
        verdict = report.get('verdict', {})
        if (array_output is not None and not surface_only and not verdict.get('accepted')
                and not settings.request_voxel_fallback and not report.get('voxel_passes')
                and not settings.request_plane):
            report['requires_confirmation'] = True
        if report.get('artifacts'):
            rows = report.setdefault('candidates', [])
            if not any(r['selected'] for r in rows):
                rows.append(dict(stage=report['algorithm'], triangles=report['after']['triangles'],
                                 level=verdict.get('level'), max_mm=verdict.get('max_mm'), selected=True))
        if target:
            _publish_cli(report, target)
        return clean_json(report)
    except BaseException as exc:
        job_audit.finish(report, settings)
        if isinstance(exc, RepairRetryRequired):
            report.update(status=exc.status, elapsed_seconds=time.monotonic()-started)
        elif isinstance(exc, Exception) and not hasattr(exc, 'report'):
            report.update(status='error', error=str(exc), elapsed_seconds=time.monotonic()-started)
            exc.report = clean_json(report)
        if owned:
            remove_job(folder)
        raise
    finally:
        if owned and target:
            remove_job(folder)


def _publish_cli(report, target):
    """Explicit --output retains STL + JSON + deviation and no-overwrite semantics."""
    from .storage import save_artifacts
    # Sidecar errors must not hide a successfully published STL (legacy contract).
    saved, _ = save_artifacts(report, target, {'stl': True}, no_replace=True)
    report.update(output=str(target), saved_at=saved['saved_at'])
    published = {'stl': str(target)}
    try:
        if report['source_deviation'].get('heatmap_error'):
            raise OSError(report['source_deviation']['heatmap_error'])
        save_artifacts(report, target, {'deviation': True}, no_replace=True)
        report['source_deviation']['heatmap_file'] = str(target)+'.deviation.npz'
        published['deviation'] = str(target)+'.deviation.npz'
    except OSError as exc:
        report['source_deviation']['heatmap_file'] = None
        report['warnings'].append('STL сохранён, но карту отклонения записать не удалось: '+str(exc))
    report['artifacts'] = published
    report.pop('work_directory', None)
    try:
        atomic_json(str(target)+'.json', report)
    except (OSError, ValueError, TypeError) as exc:
        report['warnings'].append('STL сохранён, но не удалось записать JSON-отчёт: '+str(exc))


def check_output_size(mesh, report, emit):
    count = mesh.topology.numValidFaces()
    if count <= OUTPUT_FACE_BUDGET:
        return
    message = f'Итоговая сетка содержит {count:,} треугольников при пороге {OUTPUT_FACE_BUDGET:,}.'
    if message not in report['warnings']:
        report['warnings'].append(message)
        emit(message)
    if (report.get('settings', {}).get('simplify_curved') and
            report.get('before', {}).get('triangles', count) <= OUTPUT_FACE_BUDGET and
            report['algorithm'] in {'closed_openvdb_level_set', 'sparse_openvdb_winding', 'surface_solid_union'}):
        raise RuntimeError(message+' В пределах допуска не получен компактный результат. '
                           'Увеличьте допуск или отключите «Упрощать всю поверхность» для вывода плотной сетки.')


def _removed_before_final_cleanup(report):
    removed = [part for part in report.get('reconstruction_artifacts', {}).get('removed', [])
               if part['reason'] == 'small_shell']
    backing = report.get('relief_backing', {})
    if backing.get('accepted'):
        removed.extend(backing.get('removed_shells', ()))
    return removed


def _revert_adaptive_reduction(report, baseline, reason):
    report.setdefault('adaptive_repair', {})['restored_verified_surface'] = True
    if 'removed_shells' in report and reason != 'cavity_clearance':
        report['removed_shells'] = _removed_before_final_cleanup(report)
    for name in ('simplification', 'planar_finish', 'degenerate_cleanup'):
        if report.get(name, {}).get('accepted'):
            report[name].update(accepted=False, reason=reason, after=baseline['triangles'])
    union = report.get('surface_union', report)
    contacts = union.get('stl_contacts', {})
    if contacts.get('accepted'):
        contacts.update(accepted=False, reason=reason)
    if 'retriangulated_collinear_faces' in union:
        union['retriangulated_collinear_faces'] = 0


def _export_stl(final, tmp, mm, tracker, report, emit, fallbacks):
    """Validate the serialized CLI output and retry earlier accepted stages if needed."""
    roundtrips = report['export_attempts'] = []
    while True:
        check_output_size(final, report, emit)
        save_settings = mm.SaveSettings()
        save_settings.progress = tracker.callback(96, 97, 'Запись итогового STL')
        mm.saveMesh(final, tmp, save_settings)
        exported = mm.loadMesh(tmp)
        final_info = diagnostics(exported, mm, tracker.callback(97, 98, 'Контроль итогового STL'))
        if valid(final_info):
            from .intersections import check
            exported.pack()
            final_info['self_intersecting_faces'] = len(check(exported, final_info.setdefault('exact', {})))
        roundtrips.append(final_info)
        if valid(final_info):
            shells_changed = final_info['components'] != report['after']['components']
            if shells_changed and report.get('cavities', {}).get('preserved'):
                raise RuntimeError('При записи STL изменилась связность стенок полостей.')
            if not shells_changed or not fallbacks:
                if shells_changed:
                    # STL stores triangle soup. Its loader can split coincident
                    # voxel seams even when both meshes are closed and valid.
                    # Optional changes are rolled back first; a valid base is
                    # still usable, with the actual exported topology reported.
                    report['export_topology'] = {'before': report['after'], 'after': final_info}
                    report['warnings'].append(f"STL изменил связность при загрузке: {report['after']['components']} → "
                        f"{final_info['components']} оболочек. Замкнутость, топология и отсутствие пересечений проверены; "
                        'проверьте раздельные фрагменты. [stl_shell_count_changed]')
                break
        if not fallbacks:
            raise RuntimeError('Итоговый STL не прошёл проверку; проверенные стадии исчерпаны.')
        final, restored, stage = fallbacks.pop()
        report['after'] = restored
        report['warnings'].append(f'Итоговый STL не прошёл проверку; откат стадии [{stage}] и повторная запись.')
        if stage == 'adaptive_reduction':
            _revert_adaptive_reduction(report, restored, 'export_validation_failed')
        elif stage == 'simplification':
            from .reduction import reason_text
            reason_code = 'export_validation_failed'
            report['simplification'].update(accepted=False, after=restored['triangles'], reason=reason_code,
                                             reason_ru=reason_text(reason_code))
        elif stage == 'small_shells':
            report['removed_shells'] = _removed_before_final_cleanup(report)
        elif stage == 'cavities':
            report['removed_cavities'] = []
        elif stage == 'cleanup':
            report['degenerate_cleanup'].update(accepted=False, reason='export_validation_failed')
        elif stage == 'planar_finish':
            report['planar_finish'].update(accepted=False, after=restored['triangles'],
                                          reason='export_validation_failed')
        elif stage == 'stl_contacts':
            report.get('surface_union', report)['stl_contacts'].update(accepted=False, reason='export_validation_failed')
        elif stage == 'collinear_seams':
            report.get('surface_union', report)['retriangulated_collinear_faces'] = 0
        elif stage == 'exterior_recovery':
            report['exterior_recovery'].update(accepted=False, reason='export_validation_failed')
        elif stage == 'voxel_handle':
            report['voxel_handle'].update(accepted=False, reason='export_validation_failed')
    report['final_roundtrips'] = len(roundtrips)
    return exported, final_info


def _run(source, settings, emit, progress, folder, report=None, *, array_output=None, checkpoint=None,
         checked_advice=None, surface_only=False):
    from meshlib import mrmeshpy as mm, mrmeshnumpy as mn
    from .orientation import prepare_orientation, finite_vertices, is_flat_input
    from .inspection import describe_mesh
    started = time.monotonic()
    if report is None:
        report = {}
    report.update({'version': '1.0.0', 'engine_revision': 'blender-2.2.0',
              'settings': asdict(settings), 'source': str(source),
              'units': 'mm', 'tolerance_certified': False, 'warnings': [], 'steps': [],
              'compute_device': 'cpu_native_parallel', 'acceleration': capabilities(settings.disable_cuda)})
    report['stage_timings'] = []
    tracker = Progress(progress, emit, report['stage_timings'],
        lambda stage: report['compute_device'] if stage.startswith(
            ('Проба острых рёбер', 'Оценка времени', 'Восстановление поверхности', 'Уточнение воксельной поверхности'))
        else ','.join(report['acceleration'].get('projection_backends', ['cpu_native_parallel']))
        if stage == 'Карта отклонения от исходника' or stage.startswith('Строгая проверка') else 'cpu_native_parallel',
        checkpoint)
    tracker.checkpoint({'engine_revision': report['engine_revision'], 'acceleration': report['acceleration']})
    emit('compute_device=cpu_native_parallel; CUDA '+('выключена настройкой.' if settings.disable_cuda else 'авто.'))
    load_settings = mm.MeshLoadSettings()
    skipped, duplicated = mm.int_output(), mm.int_output()
    load_settings.skippedFaceCount, load_settings.duplicatedVertexCount = skipped, duplicated
    load_settings.callback = tracker.callback(0, 5, 'Загрузка сетки')
    mesh = mm.loadMesh(source, load_settings)
    finite_vertices(mn.getNumpyVerts(mesh))
    if not mesh.topology.numValidFaces():
        raise ValueError('Файл не содержит пригодных треугольников.')
    mesh.pack()
    job_audit.begin(report, mesh, settings)
    from .work import active, capacity
    report['work_budget'] = capacity(mesh.topology.numValidFaces())
    if is_flat_input(mn.getNumpyVerts(mesh), mn.getNumpyFaces(mesh.topology)):
        report['failure_reason'] = 'planar_input_without_thickness'
        raise ValueError('Все грани лежат в одной плоскости. Для объёмного ремонта нужна толщина. '
                         'Задайте её в Blender модификатором Solidify.')
    from .storage import check_space
    report['temporary_storage'] = check_space(folder, mesh.topology.numValidFaces())
    report['loader'] = {'skipped_faces': skipped.value, 'duplicated_vertices': duplicated.value,
                        'non_finite_vertices': 0}
    if skipped.value:
        report['warnings'].append(f'Загрузчик пропустил непригодные грани: {skipped.value}. Проверьте форму результата.')
    protected = None
    if settings.preserve_cavities:
        from .cavities import identify
        tracker.update(5, 'Проверка внутренних полостей')
        mesh, protected = identify(mesh, mm, report)
    # prepare_orientation works on a copy. Retain the loaded source and its
    # native AABB tree for every subsequent check against the input.
    reference = mesh
    if settings.request_plane:
        from .plane_repair import proposal, reconstruct
        tracker.update(6, 'Проверка направления рельефа')
        profile = proposal(reference, mm)
        if not profile:
            raise ValueError('У выделенной сетки не найдено общего открытого основания.')
        report['before'] = dict(topology_info(reference, mm), self_intersecting_faces=None,
                                collision_check='not_enumerated', area_mm2=reference.area(),
                                dimensions_mm=list(reference.computeBoundingBox().size()))
        report.update(algorithm='projected_relief', surface_class='open_relief', plane_offer=profile,
                      algorithm_reason='Видимая поверхность рельефа соединена с общей плоскостью.',
                      voxel_passes=[])
        final, report['after'], measured = reconstruct(reference, mm, settings, profile, tracker, report)
        del report['plane_offer']
        report['steps'].append({'name': 'Закрытие общей плоскостью', **report['plane_repair']})
        return _deliver(reference, final, mm, settings, tracker, report, emit, folder, started,
                        array_output, [], measured, protected=protected)
    if (not surface_only and not settings.plane_already_offered and settings.voxel_policy == 'off'
            and not mesh.topology.isClosed()
            and mesh.topology.numValidFaces() >= DENSE_MESH_FACES):
        from .plane_repair import offer
        profile = offer(mesh, mm, settings)
        # Suggest projection before spending the full assembly budget when
        # the temporary cap route cannot accept the longest opening.
        if (profile and profile['longest_contour'] > 2048 and profile['warped_contours'] >= 3
                and 2*profile['warped_contours'] > profile['contours']):
            report['before'] = dict(topology_info(mesh, mm), self_intersecting_faces=None,
                                    collision_check='not_enumerated')
            report.update(plane_offer=profile, algorithm='open_relief_preflight', voxel_passes=[])
            raise PlaneClosureAvailable(report, 'У рельефа несколько неплоских открытых контуров.')
    # The STL reader splits vertex fans at shared edges. Try to recover
    # the original solids before deduplication or filling their apparent rims.
    try_sheets = (duplicated.value and not settings.strict_tolerance
                  and not settings.request_voxel_fallback and settings.union_max_seconds > 0)
    # Decouple cleanup from acceptance. A finely tessellated thin part
    # should not be welded at the same scale as a coarse part of the same size.
    from .work import step
    faces = mn.getNumpyFaces(mesh.topology)
    stride = max(1, math.ceil(len(faces)/4096))
    h = step(mn.getNumpyVerts(mesh)[faces[::stride]], settings.quality_mm)
    del faces
    report['work_budget']['cleanup_step_mm'] = h
    mesh, orientation = prepare_orientation(mesh, mm,
        tracker.callback(5, 12, 'Согласование ориентации'),
        h*.1 if settings.weld_close_vertices else 0,
        sheet_settings=settings if try_sheets else None, fin_tolerance=.25*h)
    shared_sheets = orientation.get('method') == 'shared_sheets'
    report['orientation'] = orientation
    report['steps'].append({'name': 'Согласование ориентации', **orientation})
    emit(f"Ориентация: несогласованных рёбер {orientation['disoriented_edges']}; фрагментов {orientation['components_before']} → {orientation['components_after']}; {orientation['elapsed_seconds']:.2f} с.")
    if orientation.get('conflicting_faces'):
        report['warnings'].append(f"Неориентируемых компонентов: {orientation['unoriented_components']}, граней: {orientation['conflicting_faces']}. Их ориентация пропущена; остальные компоненты обработаны.")
    if not orientation['accepted']:
        report['warnings'].append('Согласование ориентации не принято: ' + orientation.get('reason', 'unknown'))
    dense_input = reference.topology.numValidFaces() >= DENSE_MESH_FACES
    if dense_input:
        # Counting every collision and bounding every source shell is useful
        # for Check. During repair it cannot alter the decision on an open rim.
        tracker.update(12, 'Проверка границ крупной сетки')
        before = topology_info(reference, mm)
        before.update(area_mm2=reference.area(), dimensions_mm=list(reference.computeBoundingBox().size()),
                      self_intersecting_faces=None, collision_check='not_enumerated')
        report['source_shells'] = []
        report['dense_routing'] = {'threshold_triangles': DENSE_MESH_FACES,
                                   'source_triangles': before['triangles'], 'source_shell_details': 'not_enumerated'}
    else:
        before, report['source_shells'] = describe_mesh(reference, mm, tracker.callback(12, 15, 'Диагностика исходника'))
    report['before'] = before
    # Blender passes completed measurements for the same evaluated selection.
    # Keep them strictly informational, including when the user changed q.
    if checked_advice:
        from .tolerance_curve import priced_advice
        curve = checked_advice['curve']
        if (curve['source_faces'] == before['triangles'] and curve['dimensions_mm'] == before['dimensions_mm']
                and math.isclose(curve['source_area_mm2'], before['area_mm2'], rel_tol=1e-6)):
            report['tolerance_advice'] = priced_advice(checked_advice, settings.quality_mm)
    before['disoriented_edges'] = orientation['disoriented_edges']
    before['skipped_faces'], before['non_finite_vertices'] = skipped.value, 0
    reuse_source = not dense_input and orientation.get('unchanged', False)
    if (not settings.strict_tolerance and not protected and not shared_sheets
            and not settings.request_voxel_fallback and mesh.topology.isClosed()):
        from .folds import unfold
        prepared = unfold(mesh, mm, settings.quality_mm, report.setdefault('folds', {}))
        if prepared is not mesh:
            reuse_source = False
            mesh = prepared
            emit(f"Устранены наложения на плоских участках. Перестроено граней {report['folds']['faces']}.")
    if (not protected and not settings.preserve_cavities and not settings.request_voxel_fallback
            and not shared_sheets and not mesh.topology.isClosed() and orientation.get('components_after', 0) > 1):
        from .layers import supported_skins
        layer = report['sheet_recovery'] = {'accepted': False}
        try:
            stripped = supported_skins(mesh, mm, settings.quality_mm, layer)
            if stripped is not mesh:
                mesh, reuse_source = stripped, False
        except (ValueError, RuntimeError, MemoryError) as exc:
            layer['reason'] = str(exc)
    info = ({key: before[key] for key in ('vertices', 'triangles', 'closed', 'topology_valid',
                                        'boundary_loops', 'components', 'signed_volume_mm3')}
            if reuse_source else topology_info(mesh, mm))
    report['prepared'] = info
    tracker.checkpoint({'before': before, 'prepared': info})
    emit(f"После согласования: треугольников {info['triangles']:,}; оболочек {info['components']}; дыр {info['boundary_loops']}.")
    from .holes import fill_simple_holes
    before_holes = mesh
    from .relief import try_relief_backing
    from .adaptive import measure_exterior, surface_class
    guarded = None
    relief = try_relief_backing(mesh, info, mm, settings, tracker, report, folder)
    backing = report.get('relief_backing', {})
    if (relief is not None and not backing.get('requires_surface_repair')
            and (backing.get('adaptive_join') or backing.get('rim_repair'))):
        measured = measure_exterior(reference, relief[1], mm, settings.quality_mm, report, 'before_reduction')
        if measured is None:
            if active() and valid(relief[2]):
                a = report['adaptive_repair']['before_reduction']
                active().offer(relief[1], relief[2], 'relief', dict(max_mm=a.get('max_deviation_mm'),
                               level='OVER'), mm, why='source_exterior_tolerance')
            report['relief_backing'].update(accepted=False, reason='source_exterior_tolerance')
            report.pop('surface_union', None)
            relief = None
        else:
            guarded = (relief[1], relief[2], measured)
    if settings.request_voxel_fallback and settings.voxelize_capped_relief and relief is None:
        raise ValueError('Не удалось повторно построить проверенную крышку на текущем выделении. Запустите обычный ремонт.')
    backing_reference = None
    union_references = {}
    defer_patches = not dense_input and not settings.request_voxel_fallback
    local_limit = max(settings.local_fix_max_faces, int(info['triangles']*settings.local_fix_fraction))
    if relief is None and defer_patches and info['boundary_loops'] and before['self_intersecting_faces'] > local_limit:
        # The original and the oriented/welded work mesh can differ. Decide
        # from actual prepared geometry; still try local repair after safe caps.
        prepared_hits = (before['self_intersecting_faces'] if reuse_source else
                         mm.findSelfCollidingTrianglesBS(mm.MeshPart(mesh)).count())
        info['self_intersecting_faces'] = prepared_hits
        defer_patches = prepared_hits <= local_limit
    if relief is None:
        mesh, hole_report = fill_simple_holes(mesh, mm, settings.quality_mm,
            tracker.callback(18, 30, 'Заполнение простых дыр'), emit, defer_intersections=defer_patches,
            time_budget_seconds=8.0 if dense_input else 60.0,
            job=None if dense_input or settings.strict_tolerance or settings.request_voxel_fallback else report)
    else:
        backing_reference, mesh, info, hole_report = relief
        del relief
        emit(f"Закрыты задние контуры рельефа ({hole_report['filled']}).")
    hole_report['deferred_patches_enabled'] = defer_patches and backing_reference is None
    report['hole_filling'] = hole_report
    tracker.update(30, 'Проверка после заполнения дыр')
    if backing_reference is not None and report['relief_backing'].get('requires_surface_repair'):
        repaired = after = None
        report['local_repair'] = {'attempted': False, 'accepted': False, 'reason': 'closed_surface_solver_first'}
        report['rim_capping'] = {'accepted': True, 'loops': hole_report['filled'], 'method': 'relief_backs',
                                 'wide_relief_back': any(item['rim_span_mm'] > 100*settings.quality_mm
                                                         for item in hole_report['details']),
                                 'inherited_intersecting_faces': info['self_intersecting_faces']}
    elif backing_reference is not None:
        repaired, after = mesh, info
        if backing_reference is not mesh:
            # This stage describes the closed operands before their Boolean.
            # Inter-body contacts were resolved without enumerating every pair.
            info = dict(topology_info(backing_reference, mm), self_intersecting_faces=None,
                        collision_check='checked_within_each_operand')
        report['local_repair'] = {'attempted': False, 'accepted': False, 'reason': 'relief_backing_verified'}
        if dense_input:
            report['dense_routing'].update(needs_voxels=False, surface_route='relief_backing')
    elif shared_sheets:
        # The recovered sheets intentionally share faces. Enumerating
        # their coincident pairs cannot tell us how to repair either solid.
        info = dict(info, self_intersecting_faces=None, collision_check='shared_faces')
        repaired = after = None
        report['local_repair'] = {'attempted': False, 'accepted': False, 'reason': 'shared_faces'}
    elif dense_input:
        # A closed valid surface can avoid voxels altogether. The null output
        # tells MeshLib to stop at the first collision instead of listing pairs.
        info = topology_info(mesh, mm)
        has_collision = None
        if info['closed'] and info['topology_valid'] and info['signed_volume_mm3'] > 0:
            has_collision = mm.findSelfCollidingTriangles(mm.MeshPart(mesh), outCollidingPairs=None)
        info.update(self_intersecting_faces=0 if has_collision is False else None,
                    collision_check='first_hit' if has_collision is not None else 'open_or_invalid_surface',
                    has_self_intersection=has_collision)
        needs_voxels = not valid(info)
        report['dense_routing'].update(needs_voxels=needs_voxels, had_intersection=has_collision)
        report['local_repair'] = {'attempted': False, 'accepted': False,
                                  'reason': 'dense_mesh_to_voxels' if needs_voxels else 'valid_surface'}
        repaired = after = None
    else:
        # Hole filling is copy-on-write. Reuse the completed global test
        # only when no edit was accepted on this exact native snapshot.
        if mesh is before_holes and (reuse_source or 'self_intersecting_faces' in info):
            info = dict(info, self_intersecting_faces=before['self_intersecting_faces'] if reuse_source
                        else info['self_intersecting_faces'], collision_check='unchanged_surface')
        else:
            info = diagnostics(mesh, mm)
        if (info['closed'] and info['self_intersecting_faces']
                and not hole_report['pending_local_fix']):
            repaired = after = None
            report['local_repair'] = {'attempted': False, 'accepted': False, 'threshold_faces': local_limit,
                                      'reason': 'explicit_voxels' if settings.request_voxel_fallback else 'closed_surface_solver_first'}
        else:
            repaired, after = local_repair(mesh, info, mm, settings, tracker, report, emit)
    report['after_hole_filling'] = info
    pending = hole_report['pending_local_fix']
    if pending:
        hole_report['intersections_before_local_fix'] = info['self_intersecting_faces']
        if repaired is not None:
            hole_report.update(accepted_with_local_fix=pending, pending_local_fix=0,
                               intersections_after_local_fix=after['self_intersecting_faces'])
            for item in hole_report['details']:
                if item.pop('pending_local_fix', False):
                    item['accepted_with_local_fix'] = True
            emit(f'Заплаток принято после локального исправления: {pending}.')
        else:
            # Patches can move old rim vertices, so deleting added faces is not
            # a rollback. Replay only safe patches from the untouched input.
            attempt_report = dict(hole_report)
            started_rollback = time.monotonic()
            mesh, hole_report = fill_simple_holes(before_holes, mm, settings.quality_mm, emit=emit)
            hole_report.update(rolled_back_local_fix=pending, conditional_attempt=attempt_report,
                rollback_reason=report['local_repair'].get('reason', 'local_fix_threshold_exceeded'),
                rollback_seconds=time.monotonic()-started_rollback)
            report['hole_filling'] = hole_report
            info = diagnostics(mesh, mm)
            report['after_hole_filling'] = info
            emit(f'Локальное исправление заплаток не принято; отменено заплаток: {pending}.')
    report['steps'].append({'name': 'Заполнение простых дыр', **hole_report})
    tracker.checkpoint({'after_hole_filling': info, 'hole_filling': {key: hole_report[key]
                        for key in ('holes_before', 'holes_after', 'filled', 'rejected', 'skipped')}})
    del before_holes
    backing = report.get('relief_backing', {})
    report['surface_class'] = surface_class(before if before['boundary_loops'] else info, backing_reference is not None)
    unsafe_join = (backing.get('reason_code') == 'interior_cap_on_boundary'
                   or backing.get('reason') == 'source_exterior_tolerance'
                   or any(not p['verified'] for p in backing.get('exposed_joins', [])))
    if (repaired is None and backing_reference is None and not unsafe_join and not dense_input and not info['closed']
            and info['topology_valid'] and info['boundary_loops'] and not settings.request_voxel_fallback):
        # Close each remaining body on a private copy before the solid solver.
        from .capping import cap_remaining_rims
        tracker.update(30, 'Закрытие оставшихся контуров заплатками')
        capped, cap_report = cap_remaining_rims(mesh, mm, settings, tracker, emit)
        report['rim_capping'] = cap_report
        if capped is not None:
            mesh = capped
            info = diagnostics(mesh, mm)
            backing_reference = mesh
            report['after_rim_capping'] = info
            report['warnings'].append('Оставшиеся контуры закрыты заплатками. Проверьте форму задней стороны.')
    t = time.monotonic()
    if repaired is not None and backing_reference is None:
        report['algorithm'] = 'local_cut_and_fill'
        from .deviation import source_deviation
        report['local_repair']['source_deviation'] = source_deviation(reference, repaired, mm,
            settings.quality_mm, None, report['acceleration'], emit=emit)
    elif repaired is None and valid(info):
        if info['components'] == 1:
            repaired, after = mesh, info
            report['algorithm'] = 'surface_repair'
        elif info['components'] <= 32:
            try:
                repaired = union_small(mesh, mm, tracker)
                after = diagnostics(repaired, mm)
                if not valid(after):
                    repaired = None
                report['algorithm'] = 'solid_union'
            except RuntimeError as exc:
                report['surface_attempt_error'] = str(exc)
                repaired = None
        else:
            from .assembly import exterior_components
            try:
                repaired, after = exterior_components(mesh, info, mm, report.setdefault('nested_solids', {}))
                report['algorithm'] = 'closed_components_preserved'
            except (ValueError, RuntimeError) as exc:
                report['surface_attempt_error'] = str(exc)
                repaired = None
    if repaired is None and info['closed'] and info['topology_valid'] and not settings.request_voxel_fallback:
        # A first collision already proves a dense assembly needs union. Enumerating
        # all global collision pairs before inspecting its operands can be quadratic.
        if info['components'] > 1 and not dense_input and not shared_sheets:
            if info['components'] <= 32:
                repaired, after = union_between_shells(mesh, info, mm, settings, tracker, report, emit, union_references)
            else:
                from .solid_union import many_shell_union
                repaired, after = many_shell_union(mesh, info, mm, settings, tracker, report, emit)
        # A high-density single body can already be cheaper to remesh at q
        # than to intersect every source triangle. Keep that bounded path.
        compact_grid = (settings.voxel_policy == 'auto' and not surface_only and dense_input and info['components'] == 1
            and math.prod(_grid_dimensions(mesh.computeBoundingBox().size(), settings.quality_mm)) <= DENSE_WINDING_VOXEL_LIMIT
            and 2*mesh.area()/settings.quality_mm**2 <= info['triangles'])
        if compact_grid:
            report['dense_routing']['surface_route'] = 'compact_voxel_grid'
        elif repaired is None:
            from .surface_union import repair_assembly
            repaired, after = repair_assembly(mesh, info, mm, settings, tracker, report, emit, folder, reference,
                                              union_references)
            if repaired is not None and 'source_deviation' in report['surface_union']:
                guarded = (repaired, after, report['surface_union']['source_deviation'])
            if dense_input and repaired is not None:
                report['dense_routing'].update(needs_voxels=False, surface_route=report['algorithm'])
                report['local_repair']['reason'] = 'closed_surface_solver_first'
            if repaired is None and info['components'] == 1 and not dense_input and not report['local_repair']['attempted']:
                repaired, after = local_repair(mesh, info, mm, settings, tracker, report, emit, finish_residual=True)
                if repaired is not None:
                    report['algorithm'] = 'local_cut_and_fill'
    if (repaired is None and not info['closed'] and not unsafe_join and backing_reference is None
            and not settings.strict_tolerance and not settings.request_voxel_fallback
            and settings.union_max_seconds > 0):
        from .surface_recovery import recover
        repaired, after = recover(reference, mm, settings, tracker, report, folder)
        tracker.checkpoint({'surface_recovery': clean_json(report['surface_recovery'])})
        if repaired is not None and dense_input:
            report['dense_routing'].update(needs_voxels=False, surface_route=report['algorithm'])
    ledger = active()
    reviewable = (repaired is None and not surface_only and array_output is not None and not unsafe_join
                  and settings.voxel_policy != 'auto'
                  and not protected and not settings.preserve_cavities and not settings.request_voxel_fallback)
    previous = union_references.pop('review', None)
    if reviewable and ledger and previous and info['closed'] and backing_reference is None:
        candidate, stats, evidence = previous
        ledger.offer(candidate, stats, 'union', evidence, mm, why='surface_distance')
    best = ledger.best() if reviewable and ledger else None
    if best:
        final, after, review = best
        report.update(algorithm='surface_candidate', requires_confirmation=True, review=review,
                      after=after, voxel_passes=[])
        message = ('Измерение неполное.' if review['max_mm'] is None
                   else f"Измерено {review['max_mm']:.6g} мм при допуске {settings.quality_mm:g} мм.")
        report['warnings'].append('Вариант для просмотра. '+message+' Требуется подтверждение.')
        return _deliver(reference, final, mm, settings, tracker, report, emit, folder, started,
                        array_output, [], None)
    if ledger and (surface_only or not array_output or unsafe_join or settings.preserve_cavities or
                   protected or settings.request_voxel_fallback):
        ledger.saved.clear()
    if repaired is None:
        if not info['closed'] and hole_report['holes_after']:
            report['warnings'].append(f"После закрытия контуров осталось отверстий: {info['boundary_loops']}.")
        if not surface_only and settings.voxel_policy != 'auto' and not before['closed']:
            from .plane_repair import offer
            profile = offer(reference, mm, settings)
            if profile:
                report['plane_offer'] = profile
                if settings.voxel_policy == 'off':
                    reason = _surface_rejection(report)
                    report.update(algorithm='surface_routes_exhausted', algorithm_reason=reason, voxel_passes=[])
                    raise PlaneClosureAvailable(report, reason)
        if surface_only or (settings.voxel_policy == 'off' and not settings.request_voxel_fallback):
            reason = _surface_rejection(report)
            report.update(algorithm='surface_routes_exhausted', algorithm_reason=reason, voxel_passes=[])
            raise SurfaceUnavailable(reason)
        center = mesh.computeBoundingBox().center()
        centered = mm.Mesh(mesh)
        centered.transform(mm.AffineXf3f.translation(-center))
        try:
            repaired = sparse_repair(centered, mm, settings, tracker, report, emit, translation=center)
        except VoxelFallbackRequired:
            from .advice import preflight_advice
            from .tolerance_curve import priced_advice
            budget = report['voxel_preflight']
            tested = report.get('adaptive_repair', {}).get('tested_surface_mm')
            if tested is not None:
                budget['tested_surface_mm'] = tested
            try:
                hint = report.get('tolerance_advice') or preflight_advice(reference, mm, report['before'], settings)
                report['tolerance_advice'] = priced_advice(
                    hint, settings.quality_mm, preflight=budget, grid=report['voxel_estimate']['grid'])
            except Exception as exc:
                # Original face count still gives a lower bound N(q) <= N_source.
                report['tolerance_advice'] = {
                    'origin': 'voxel_preflight', 'status': 'unavailable', 'reason': 'measurement',
                    'voxel_ratio_lower_bound': budget['estimated_surface_faces']/report['before']['triangles'],
                    'diagnostic': str(exc)}
            if tested is not None:
                report['tolerance_advice']['tested_surface_mm'] = tested
            report['tolerance_advice']['preflight_faces'] = budget['estimated_surface_faces']
            raise
        del centered
        after = report['reconstruction_validation']
        reason = ('Крупная повреждённая сетка после ориентации и заполнения дыр передана напрямую воксельному ремонту.'
                  if dense_input else 'После локального ремонта остались повреждения; выполнено воксельное восстановление.')
    elif backing_reference is not None:
        reason = 'Задние контуры рельефа закрыты по исходным границам. Поверхность прошла проверку.'
    elif report['algorithm'] == 'local_cut_and_fill':
        reason = 'Самопересечения устранены локально методом CutAndFill, без вокселизации модели.'
    elif report.get('surface_recovery', {}).get('accepted'):
        reason = 'Стыки восстановлены по исходным оболочкам. Форма и объём проверены после объединения.'
    elif report.get('surface_union', {}).get('fine_contacts', {}).get('accepted'):
        reason = 'Исправлены мелкие складки. Проверены замкнутость, объём и расстояния до исходной поверхности.'
    elif report['algorithm'] == 'surface_solid_union':
        reason = 'Повреждённые оболочки обработаны поверхностным решателем. Объединение проверено по исходной форме.'
    elif report['algorithm'] == 'grouped_solid_union':
        reason = 'Замкнутые оболочки сборки объединены с проверкой объёма и поверхности.'
    elif report['algorithm'] == 'solid_union' and report.get('union_attempt', {}).get('accepted'):
        reason = 'Оболочки пересекались только друг с другом; объединены булевой операцией без вокселей.'
    else:
        reason = 'Ориентация и заполнение простых дыр позволили сохранить поверхность без вокселей.'
    report['algorithm_reason'] = reason
    check_local_shape = report['algorithm'] == 'local_cut_and_fill' and info['closed']
    shape_reference = mesh if report['algorithm'] == 'closed_openvdb_level_set' or check_local_shape else None
    del mesh
    report['steps'].append({'name': 'Восстановление поверхности', 'elapsed_seconds': time.monotonic()-t,
                            'algorithm': report['algorithm'], 'reason': reason})
    emit(reason)
    if repaired is None or not repaired.topology.numValidFaces():
        raise RuntimeError('Не удалось восстановить непустую поверхность при выбранном качестве.')
    tracker.update(66, 'Проверка восстановленной сетки')
    if after is None:
        after = diagnostics(repaired, mm, tracker.callback(66, 70, 'Проверка восстановленной сетки'))
    if not valid(after):
        raise RuntimeError(f"Результат не прошёл проверку: дыр {after['boundary_loops']}; пересечений {after['self_intersecting_faces']}; "
                           f"объём {after['signed_volume_mm3']:.6g} мм³. "
                           'Оставшиеся дефекты не удалось безопасно исправить. Файл не сохранён.')
    if (not settings.strict_tolerance and report['algorithm'] in
            {'surface_repair', 'solid_union', 'surface_solid_union', 'grouped_solid_union', 'local_cut_and_fill'}
            and report.get('surface_union', {}).get('method') not in {'verified_seams', 'contact_hull'}):
        from .surface_fit import remove_fins
        repaired, after = remove_fins(repaired, after, mm, settings.quality_mm, report)
    report['after'] = after
    # Retain valid native stages for a failed final STL round-trip, never disk copies.
    fallbacks = []
    if report['algorithm'] == 'sparse_openvdb_winding':
        repaired, cleaned_after, before_cavities = drop_cavities(repaired, after, mm, report, emit, settings.quality_mm)
        if before_cavities is not None:
            if array_output is None:
                fallbacks.append((before_cavities, after, 'cavities'))
            del before_cavities
            after = cleaned_after
            report['after'] = after
    if settings.remove_small_shells:
        report['removed_shells'] = _removed_before_final_cleanup(report)
    if settings.remove_small_shells and after['components'] > 1:
        tracker.update(71, 'Удаление мелких оболочек')
        from .inspection import shell_summary, small_shell_faces
        limit = 2*settings.quality_mm if settings.limit_shell_size else None
        small = small_shell_faces(repaired, mm, max_diagonal=limit)
        if protected and small.any():
            small = protected.keep_enclosing_shells(repaired, small, mm)
        if small.count() and small.count() < repaired.topology.numValidFaces():
            _, removed = shell_summary(repaired.cloneRegion(small), mm)
            report['removed_shells'].extend(removed)
            if array_output is None:
                fallbacks.append((repaired, after, 'small_shells'))
            repaired = repaired.cloneRegion(repaired.topology.getValidFaces()-small)
            after = dict(topology_info(repaired, mm), self_intersecting_faces=0)
            report['after'] = after
            emit(f'Удалено мелких оболочек: {len(removed)}.')
        elif small.count():
            report['warnings'].append('Все оболочки мелкие; удаление отменено, чтобы не получить пустой результат.')
    if report['algorithm'] == 'surface_solid_union':
        from .surface_union import contract_zero_edges
        repaired, after = contract_zero_edges(repaired, after, mm, report['surface_union'])
        report['after'] = after
    emit(f"После ремонта: {info['triangles']:,} → {after['triangles']:,} треугольников.")
    final = repaired
    reduction_settings = replace(settings, quality_mm=settings.quality_mm*settings.simplify_factor)
    if settings.collapse_coplanar or settings.simplify_curved:
        final = simplify_attempts(repaired, None, mm, reduction_settings, tracker, report, emit, folder, shape_reference)
        if guarded is None and report.get('simplification', {}).get('search_stop') == 'accepted_protected_surface':
            measured = measure_exterior(reference, repaired, mm, settings.quality_mm, report, 'before_reduction')
            if measured is None:
                final, report['after'] = repaired, after
                report['simplification'].update(accepted=False, reason='source_exterior_tolerance', after=after['triangles'])
            else:
                guarded = (repaired, after, measured)
        if final is not repaired and array_output is None:
            fallbacks.append((repaired, after, 'simplification'))
    else:
        count = mm.findDegenerateFaces(mm.MeshPart(final)).count()
        report['degenerate_faces_before_cleanup'] = count
        if count:
            final = cleanup_exported(repaired, None, mm, settings, tracker, report, folder, emit, shape_reference)
            if final is not repaired and array_output is None:
                fallbacks.append((repaired, after, 'cleanup'))
    skip_planar = final.topology.numValidFaces() > OUTPUT_FACE_BUDGET
    if settings.collapse_coplanar and skip_planar:
        report['planar_finish'] = {'accepted': False, 'reason': 'oversize_planar_pass',
                                   'before': final.topology.numValidFaces(), 'elapsed_seconds': 0.}
    if settings.collapse_coplanar and not skip_planar:
        before_planar, before_planar_info = final, report['after']
        final = finish_planar_faces(repaired, final, mm, reduction_settings, tracker, report, emit, shape_reference)
        if final is not before_planar and array_output is None:
            fallbacks.append((before_planar, before_planar_info, 'planar_finish'))
    if final is not repaired and report.get('relief_backing', {}).get('accepted'):
        from .relief import reduced_back_violation
        backing = report['relief_backing']
        try:
            violation = reduced_back_violation(repaired, final, backing['details'], settings.quality_mm, mm, report['acceleration'])
        except (ValueError, RuntimeError, MemoryError) as exc:
            violation = {'verification_error': str(exc)}
        if violation:
            backing['reduction_rejected'] = violation
            final, report['after'] = repaired, after
            fallbacks.clear()
            for name in ('simplification', 'planar_finish'):
                if report.get(name, {}).get('accepted'):
                    report[name].update(accepted=False, reason='back_plane_tilt', after=after['triangles'])
            emit('Сохранена проверенная сетка до упрощения, чтобы задняя поверхность осталась плоской.')
    measured_snapshot = None
    if report['algorithm'] == 'surface_solid_union' and final is not repaired:
        from .surface_union import surface_fidelity
        union_source = backing_reference if backing_reference is not None else reference
        if report['surface_union'].get('method') == 'verified_seams':
            from .surface_recovery import check_surface
            fidelity = {}
            try:
                check_surface(union_source, final, mm, settings.quality_mm, report['acceleration'], fidelity)
            except (ValueError, RuntimeError, MemoryError) as exc:
                fidelity.update(accepted=False, reason=str(exc))
        else:
            captured = {}
            fidelity = surface_fidelity(union_source, final, mm, settings.quality_mm, report['acceleration'], capture=captured)
            if union_source is reference and fidelity['accepted'] and captured and not protected:
                measured_snapshot = final, captured
            if fidelity['accepted'] and 'exterior' in union_references:
                from .surface_recovery import check_surface
                # Measure the entire change from the split solid, including
                # the repair itself. Do not renew the error budget at QEM.
                try:
                    fidelity['accepted'] = bool(not mm.findCloseVertices(final, 0.).any() and check_surface(
                        union_references['exterior'], final, mm, settings.quality_mm, report['acceleration'],
                        fidelity.setdefault('outer_hull', {})))
                except (ValueError, RuntimeError, MemoryError) as exc:
                    fidelity.update(accepted=False, reason=str(exc))
        report['surface_union']['after_reduction'] = fidelity
        if not fidelity['accepted']:
            final, report['after'] = repaired, after
            fallbacks.clear()
            for name in ('simplification', 'planar_finish'):
                if report.get(name, {}).get('accepted'):
                    report[name].update(accepted=False, reason='union_exterior_tolerance', after=after['triangles'])
            emit('Сохранена проверенная сетка до упрощения по допуску наружной поверхности.')
    # STL has no vertex indices. Even a direct Boolean or a repaired
    # single shell can contain distinct fans at one float32 coordinate.
    if not settings.strict_tolerance and not report.get('voxel_passes'):
        from .surface_union import stabilize_stl_contacts
        contact_base, contact_info = final, report['after']
        union_source = backing_reference if backing_reference is not None else reference
        final, report['after'] = stabilize_stl_contacts(union_source, final, contact_info, mm, settings, tracker, report, folder)
        if final is not contact_base and array_output is None:
            fallbacks.append((contact_base, contact_info, 'stl_contacts'))
        del contact_base
    if not report.get('voxel_passes'):
        # A degenerate face with its middle vertex on the neighbour's
        # long edge is also possible on otherwise valid single bodies.
        from .surface_union import retriangulate_collinear_seams
        before_seams, seam_info = final, report['after']
        final, report['after'] = retriangulate_collinear_seams(final, seam_info, mm, report.get('surface_union', report))
        if final is not before_seams and array_output is None:
            fallbacks.append((before_seams, seam_info, 'collinear_seams'))
        del before_seams
    if (report['algorithm'] == 'sparse_openvdb_winding' and not settings.strict_tolerance
            and final is not repaired and final.topology.numValidFaces() < DENSE_MESH_FACES
            and reference.topology.numValidFaces() < DENSE_MESH_FACES):
        from .deviation import recover_exterior_details
        from .seams import close_voxel_handle
        tracker.update(95, 'Проверка мелких наружных деталей')
        try:
            capped, checked = close_voxel_handle(final, info, report['after'], repaired, mm, settings.quality_mm, report)
            if capped is not final:
                if array_output is None:
                    fallbacks.append((final, report['after'], 'voxel_handle'))
                final, report['after'] = capped, checked
            del capped
        except (RuntimeError, MemoryError) as exc:
            report['voxel_handle'] = {'accepted': False, 'error': str(exc)}
        detail = report['exterior_recovery'] = {}
        try:
            fitted, verified = recover_exterior_details(reference, final, repaired, mm, settings.quality_mm,
                                                        report['acceleration'], detail)
            if verified is not None:
                if array_output is None:
                    fallbacks.append((final, report['after'], 'exterior_recovery'))
                final, report['after'] = fitted, verified
            del fitted
        except (RuntimeError, MemoryError) as exc:
            detail.update(accepted=False, reason='detail_check_failed', error=str(exc))
    # Nothing survives this job. Any later repair, fallback, or cavity
    # restoration invalidates the measurement by changing object identity.
    reusable = measured_snapshot is not None and measured_snapshot[0] is final
    final_measurement = measured_snapshot[1] if reusable else None
    if guarded is not None:
        baseline, base_info, final_measurement = guarded
        if final is not baseline:
            if reusable:
                measured = measured_snapshot[1]
                report.setdefault('adaptive_repair', {})['after_reduction'] = dict(accepted=True, reused=True,
                    max_deviation_mm=measured['max_deviation_mm'], limit_mm=settings.quality_mm)
            else:
                measured = measure_exterior(reference, final, mm, settings.quality_mm, report, 'after_reduction')
            if measured is None:
                final, report['after'] = baseline, base_info
                _revert_adaptive_reduction(report, base_info, 'source_exterior_tolerance')
                emit('По суммарному отклонению сохранена проверенная поверхность до упрощения.')
            else:
                final_measurement = measured
        # An STL fallback must itself have passed the cumulative source check.
        fallbacks.clear()
        if array_output is None and final is not baseline:
            fallbacks.append((baseline, base_info, 'adaptive_reduction'))
        del baseline
    # A reduced surface can pass the native test but overlap after rounding.
    # Only restore a checked surface that still meets the output budget.
    exact_baseline = None
    if not protected and final is not repaired and after['triangles'] <= OUTPUT_FACE_BUDGET:
        if guarded:
            exact_baseline = guarded[:2]
        elif report['algorithm'] in ('surface_repair', 'surface_solid_union', 'solid_union'):
            exact_baseline = (repaired, after)
    cavity_baseline = repaired if protected else None
    del repaired, shape_reference, guarded
    if settings.collapse_coplanar and not skip_planar:
        del before_planar
    return _deliver(reference, final, mm, settings, tracker, report, emit, folder, started,
                    array_output, fallbacks, final_measurement, protected=protected, cavity_baseline=cavity_baseline,
                    exact_baseline=exact_baseline)


def _deliver(reference, final, mm, settings, tracker, report, emit, folder, started,
             array_output, fallbacks, final_measurement, *, protected=None, cavity_baseline=None, exact_baseline=None):
    """Use the same validated Blender transfer and STL round trip for every route."""
    if protected:
        from .cavities import restore
        tracker.update(95, 'Контроль внутренних полостей')
        final = restore(protected, final, cavity_baseline, mm, report)
        # Exterior-only snapshots must never replace a hollow result at export.
        fallbacks.clear()
        reference = protected.source
        final_measurement = None
        del protected, cavity_baseline
    from .intersections import check, validate
    tracker.update(95, 'Контроль пересечений и наложений')
    captured = {}
    checked, checked_info = validate(reference, final, report['after'], mm, settings, report, capture=captured)
    if checked is None and exact_baseline is not None:
        baseline, base_info = exact_baseline
        audit = report['output_intersections']
        baseline.pack()
        if not len(check(baseline, audit.setdefault('before_reduction', {}))):
            checked, checked_info = baseline, base_info
            audit.update(accepted=True, pairs=0, restored=True)
            _revert_adaptive_reduction(report, checked_info, 'coplanar_intersections')
            report.get('surface_union', {}).pop('after_reduction', None)
            fallbacks.clear()
    if checked is None and array_output is not None and not settings.preserve_cavities:
        from .work import active
        alternate = active().best() if active() else None
        if alternate:
            checked, checked_info, review = alternate
            report.update(algorithm='surface_candidate', requires_confirmation=True, review=review)
            report['output_intersections'].update(accepted=True, pairs=0, restored=True, source='ledger')
            report['warnings'].append('После контроля пересечений выбран другой замкнутый вариант.')
            fallbacks.clear()
            captured.clear()
            _revert_adaptive_reduction(report, checked_info, 'coplanar_intersections')
    if checked is None:
        report['after'] = dict(report['after'], self_intersecting_faces=report['output_intersections']['initial']['faces'])
        count = report['output_intersections']['pairs']
        raise RuntimeError(f'Точная проверка выявила пересечения или наложения. Пар граней {count}. '
                           'Безопасная локальная правка не прошла контроль.')
    if checked is not final:
        final_measurement = captured or None
        final, report['after'] = checked, checked_info
    del exact_baseline, checked
    if (report['algorithm'] in ('surface_solid_union', 'solid_union', 'grouped_solid_union')
            and not settings.preserve_cavities and not settings.strict_tolerance
            and not report.get('relief_backing', {}).get('accepted')):
        from .folds import finish
        try:
            refitted = finish(reference, final, mm, settings.quality_mm, report)
        except (RuntimeError, ValueError, MemoryError) as exc:
            report.setdefault('final_folds', {})['reason'] = str(exc)
            refitted = None
        if refitted is not None:
            final, report['after'], final_measurement = refitted
        elif report.get('final_folds', {}).get('patches'):
            report['warnings'].append('Остались узкие складки. Их перестройка не прошла контроль формы или пересечений.')
    contacts = report.get('surface_union', report).get('stl_contacts', {})
    if (contacts.get('warning') in report['warnings'] and report['output_intersections'].get('repaired')
            and array_output is not None):
        from .surface_union import _stl_connectivity
        sizes = sorted(r.count() for r in mm.MeshComponents.getAllComponents(mm.MeshPart(final)))
        try:
            with tempfile.TemporaryDirectory(prefix='retry-stl-', dir=folder) as temp:
                stable, contacts['after_recovery'] = _stl_connectivity(
                    final, Path(temp)/'contacts.stl', mm, report['after'], sizes)
            if stable:
                report['warnings'].remove(contacts['warning'])
                contacts['resolved_after_recovery'] = True
        except (OSError, RuntimeError, ValueError, MemoryError) as exc:
            contacts['recheck_error'] = str(exc)
    t = time.monotonic()
    if array_output is None:
        tmp = folder/'result.stl'
        exported, final_info = _export_stl(final, tmp, mm, tracker, report, emit, fallbacks)
        artifacts = {'stl': str(tmp)}
        report['output'] = str(tmp)
        stage = 'Запись и повторная проверка итогового STL'
    else:
        from .transfer import write_indexed_mesh
        stage = 'Передача проверенной сетки в Blender'
        tracker.update(96, stage)
        exported, final_info = final, report['after']
        check_output_size(final, report, emit)
        report['serialization'] = write_indexed_mesh(exported, array_output, canonical=report['canonical'])
        artifacts = dict(zip(('vertices', 'faces'), map(str, array_output)))
        report['final_roundtrips'] = 0  # STL round-trips only.
    report['after'] = final_info
    if array_output is None:
        from .canonical import signature
        try:
            exported.pack()
            digest, grid = signature(exported)
            report['canonical'].update(sha256_out=digest, output_grid=grid)
        except MemoryError:
            report['canonical']['reason'] = 'hash_memory_budget'
    fallbacks.clear()
    del final
    report['steps'].append({'name': stage, 'elapsed_seconds': time.monotonic()-t})
    from .deviation import source_deviation
    # Blender's on-demand colour map reads the source and indexed vertices.
    # Only a standalone export needs the separate source-distance sidecar.
    map_tmp = folder/'deviation.npz' if array_output is None else None
    # Plane statistics use the same ordered source points and final face
    # indices. Retain just the nearest face IDs, including CUDA results.
    nearest = None
    t = time.monotonic()
    try:
        if final_measurement is not None and array_output is not None:
            nearest = final_measurement.pop('_nearest', None)
            report['source_deviation'] = final_measurement
        else:
            if (exported.topology.numValidFaces() <= 250_000 and
                    exported.topology.faceSize() == exported.topology.numValidFaces() and
                    reference.topology.numValidVerts() <= 2_000_000):
                nearest = np.empty(reference.topology.numValidVerts(), dtype=np.int32)
            report['source_deviation'] = source_deviation(reference, exported, mm, settings.quality_mm,
                map_tmp, report['acceleration'], tracker.callback(98, 99, 'Карта отклонения от исходника'), emit,
                allow_local=not job_audit.protected(report, settings) and final_measurement is None,
                collapsed_by_weld=report.get('orientation', {}).get('collapsed_by_weld', ()), nearest=nearest)
            if final_measurement is not None and report['source_deviation']['vertices_over_quality']:
                raise RuntimeError('После записи STL превышен допуск исходной поверхности.')
    except (RuntimeError, MemoryError) as exc:
        nearest = None
        if array_output is None:
            raise  # CLI explicitly requested a sidecar together with the STL.
        report['source_deviation'] = {'mode': 'unavailable', 'max_deviation_mm': None,
                                      'error': str(exc), 'elapsed_seconds': time.monotonic()-t}
        report['warnings'].append(f'Проверенная сетка сохранена. Не удалось измерить отклонение исходника: {exc}')
    if map_tmp is not None and report['source_deviation'].get('heatmap_error') is None and map_tmp.is_file():
        artifacts['deviation'] = str(map_tmp)
        report['source_deviation']['heatmap_file'] = str(map_tmp)
    from .planes import triangle_distribution
    tracker.update(99, 'Где остались треугольники')
    try:
        report['triangle_distribution'] = triangle_distribution(reference, exported, mm, settings.quality_mm,
                                                                 nearest=nearest)
    except (RuntimeError, MemoryError) as exc:
        report['warnings'].append(f'Не удалось рассчитать статистику плоскостей: {exc}')
    deviation = report['source_deviation']['max_deviation_mm']
    selected_stage = report.get('planar_finish', {})
    if not selected_stage.get('accepted'):
        selected_stage = report.get('simplification', {})
    if selected_stage.get('accepted'):
        allowance = (selected_stage['verification'].get('local_allowance') or
                     selected_stage.get('level_set_source_check', {}).get('local_allowance', {}))
        if allowance.get('accepted'):
            report['warnings'].append(f"При упрощении использован локальный допуск. Участков — {len(allowance['centers_mm'])}, "
                                      f"измеренный максимум {allowance['max_deviation_mm']:.6g} мм "
                                      f"при номинале {settings.quality_mm:g} мм.")
    allowance = report['source_deviation'].get('local_allowance', {})
    if allowance.get('accepted'):
        message = (f"Локальное превышение на исходной поверхности. Участков — {len(allowance['centers_mm'])}, "
                   f"максимум {deviation:.6g} мм, локальный предел {allowance['limit_mm']:.6g} мм.")
        report['warnings'].append(message)
        emit(message)
    elif (report['source_deviation'].get('welded_fragments', {}).get('remaining_vertices_over_quality') == 0
          and deviation > settings.quality_mm):
        fragments = report['source_deviation']['welded_fragments']
        report['warnings'].append(f"При склейке исчезло мелких фрагментов: {fragments['components']}. "
                                  f"Максимум на них {fragments['max_deviation_mm']:.6g} мм, "
                                  f"на оставшейся поверхности {fragments['remaining_surface_max_mm']:.6g} мм.")
    elif deviation is not None and (not math.isfinite(deviation) or deviation > settings.quality_mm):
        report['warnings'].append(f'Отклонение наружных вершин исходника {deviation:.6g} мм '
                                  f'превышает выбранный шаг {settings.quality_mm:g} мм. Проверьте места ремонта.')
    from .inspection import shell_summary
    cavities = report.get('cavities', {}).get('preserved', 0)
    geometry = {} if cavities else None
    summary, report['shells'] = shell_summary(exported, mm, component_count=final_info['components'], geometry=geometry)
    if cavities:
        from .cavities import signed_volumes
        negative = signed_volumes(exported, geometry['groups'], geometry['bounds']) < 0
        if int(negative.sum()) != cavities:
            raise RuntimeError('Контроль числа и направления стенок полостей не пройден.')
        for shell in report['shells']:
            if negative[shell['id']-1]:
                shell['kind'] = 'внутренняя полость'
        summary['internal_cavities'] = cavities
    report['after'].update(summary)
    count = report['after']['components'] - cavities
    if count > 1 and cavities:
        report['warnings'].append(f'После ремонта осталось отдельных тел {count}. Стенки полостей в это число не входят.')
    elif count > 1:
        report['warnings'].append(f'В файле {count} замкнутых оболочек. Раздельные детали сохранены; перемычки не добавлялись.')
    report.update(status='repaired' if count == 1 else 'repaired_multiple_shells',
                  artifacts=artifacts, work_directory=str(folder),
                  elapsed_seconds=time.monotonic()-started)
    emit(f"Карта отклонения: {report['source_deviation']['elapsed_seconds']:.2f} с; "
         f"проекции={','.join(report['acceleration'].get('projection_backends', []))}.")
    tracker.update(100, 'Готово')
    return report
