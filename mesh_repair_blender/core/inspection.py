"""Read-only inspection and preview export, isolated in the cancellable worker."""
from pathlib import Path
import time
import numpy as np
from .engine import Progress, Settings, diagnostics
from .compute import capabilities, component_ids
from .orientation import finite_vertices, prepare_orientation


def load(source, tracker):
    from meshlib import mrmeshpy as mm
    source = Path(source).resolve()
    if not source.is_file() or source.suffix.lower() not in {'.stl', '.obj', '.ply'}:
        raise ValueError('Выберите существующий STL, OBJ или PLY.')
    settings = mm.MeshLoadSettings()
    skipped, duplicated = mm.int_output(), mm.int_output()
    settings.skippedFaceCount, settings.duplicatedVertexCount = skipped, duplicated
    settings.callback = tracker.callback(0, 30, 'Загрузка сетки')
    mesh = mm.loadMesh(source, settings)
    from meshlib import mrmeshnumpy as mn
    finite_vertices(mn.getNumpyVerts(mesh))
    if not mesh.topology.numValidFaces():
        raise ValueError('Файл не содержит пригодных треугольников.')
    mesh.pack()
    return source, mesh, mm, {'skipped_faces': skipped.value, 'duplicated_vertices': duplicated.value}


def basic_info(mesh, mm):
    box = mesh.computeBoundingBox()
    size = box.size()
    return {'vertices': mesh.topology.numValidVerts(), 'triangles': mesh.topology.numValidFaces(),
            'components': mm.MeshComponents.getNumComponents(mm.MeshPart(mesh)),
            'closed': mesh.topology.isClosed(), 'dimensions_mm': [size.x, size.y, size.z]}


def small_shell_faces(mesh, mm, *, max_diagonal=None):
    from meshlib import mrmeshnumpy as mn
    labels, count = mm.MeshComponents.getAllComponentsMap(mm.MeshPart(mesh))
    ids = component_ids(labels)
    valid = (ids >= 0) & (ids < count)
    sizes = np.bincount(ids[valid], minlength=count)
    small = np.zeros(len(ids), bool)
    small[valid] = sizes[ids[valid]] < 50
    if max_diagonal is not None and small.any():
        # Count alone would treat a large box (12 triangles) as debris.
        # Use a single component map even for thousands of small shells.
        points = mn.getNumpyVerts(mesh)
        faces = mn.getNumpyFaces(mesh.topology)
        lo = np.full((count, 3), np.inf)
        hi = np.full((count, 3), -np.inf)
        rows = np.flatnonzero(small)
        for start in range(0, len(rows), 65536):
            part = rows[start:start+65536]
            triangles = points[faces[part]]
            np.minimum.at(lo, ids[part], triangles.min(axis=1))
            np.maximum.at(hi, ids[part], triangles.max(axis=1))
        eligible = np.linalg.norm(hi-lo, axis=1) <= max_diagonal
        small[rows] = eligible[ids[rows]]
    return mn.faceBitSetFromBools(small)


def shell_summary(mesh, mm, *, component_count=None, geometry=None):
    from meshlib import mrmeshnumpy as mn
    mesh.pack()
    count = component_count
    if count != 1:
        mapping, count = mm.MeshComponents.getAllComponentsMap(mm.MeshPart(mesh))
    boundary = mesh.topology.findLeftBdEdges()
    minimum, maximum = np.full((count, 3), np.inf), np.full((count, 3), -np.inf)
    if count == 1:
        sizes = np.array([mesh.topology.numValidFaces()])
        open_edges = np.array([boundary.count()])
        box = mesh.computeBoundingBox()
        minimum[0], maximum[0] = list(box.min), list(box.max)
    else:
        groups = component_ids(mapping)
        if geometry is not None:
            geometry["groups"] = groups
        sizes = np.bincount(groups, minlength=count)
        adjacent = np.fromiter((int(mesh.topology.right(e)) for e in boundary), dtype=np.int32, count=boundary.count())
        open_edges = np.bincount(groups[adjacent], minlength=count)
        verts, faces = mn.getNumpyVerts(mesh), mn.getNumpyFaces(mesh.topology)
        for start in range(0, len(faces), 131072):
            sl = slice(start, start+131072)
            tri = verts[faces[sl]]
            np.minimum.at(minimum, groups[sl], tri.min(axis=1))
            np.maximum.at(maximum, groups[sl], tri.max(axis=1))
        if geometry is not None:
            geometry.update(bounds=(minimum, maximum), closed_shells=open_edges == 0)
    order = np.argsort(-sizes)[:2000]
    largest = int(np.argmax(sizes))
    shells = [{'id': int(i)+1, 'triangles': int(sizes[i]), 'closed': bool(open_edges[i] == 0),
               'boundary_edges': int(open_edges[i]), 'bbox_mm': (maximum[i]-minimum[i]).tolist(),
               'bbox_min_mm': minimum[i].tolist(), 'bbox_max_mm': maximum[i].tolist(),
               'center_mm': ((minimum[i]+maximum[i])*.5).tolist(),
               'kind': 'основное тело' if i == largest else ('мелкий остров' if sizes[i] < 50 else 'оболочка')}
              for i in order]
    info = {'boundary_edges': int(open_edges.sum()), 'closed_components': int(np.count_nonzero(open_edges == 0)),
            'open_components': int(np.count_nonzero(open_edges)), 'small_components': int(np.count_nonzero(sizes < 50)),
            'largest_component_triangles': int(sizes[largest])}
    return info, shells


def describe_mesh(mesh, mm, callback=None, *, geometry=None):
    info = diagnostics(mesh, mm, callback, geometry=geometry)
    info.update(basic_info(mesh, mm))
    info['area_mm2'] = mesh.area()
    info['degenerate_faces'] = mm.findDegenerateFaces(mm.MeshPart(mesh)).count()
    summary, shells = shell_summary(mesh, mm, component_count=info['components'], geometry=geometry)
    info.update(summary)
    return info, shells


def inspect_mesh(source, emit=lambda message: None, progress=lambda event: None, *, settings=None, ready=None, on_valid=None,
                 measure_tolerance=True, trial_dir=None):
    from . import advice
    started = time.monotonic()
    tracker = Progress(progress)
    source, mesh, mm, loader = load(source, tracker)
    if settings is None:
        settings = Settings(collapse_coplanar=True, simplify_curved=True)
    settings.validate()
    geometry = {}
    info, shells = describe_mesh(mesh, mm, tracker.callback(30, 65, 'Диагностика исходника'), geometry=geometry)
    # Probe a working copy: Check does not replace the original mesh or file.
    oriented, orientation = prepare_orientation(mesh, mm, tracker.callback(65, 95, 'Проверка согласованности ориентации'))
    if oriented.topology.isClosed():
        from .folds import unfold
        unfold(oriented, mm, settings.quality_mm, info.setdefault('folds', {}))
    if not info['self_intersecting_faces'] and info['closed']:
        from .intersections import check
        hits = check(mesh, info.setdefault('exact', {}))
        if len(hits):
            from meshlib import mrmeshnumpy as mn
            mask = np.zeros(info['triangles'], dtype=bool)
            mask[hits] = True
            geometry['collisions'] = mn.faceBitSetFromBools(mask)
            info['self_intersecting_faces'] = len(hits)
    del oriented
    info.update(disoriented_edges=orientation['disoriented_edges'], non_finite_vertices=0,
                skipped_faces=loader['skipped_faces'])
    warnings = []
    if orientation.get('conflicting_faces'):
        warnings.append(f"Неориентируемых компонентов: {orientation['unoriented_components']}; граней пропущено при согласовании: {orientation['conflicting_faces']}. Остальные компоненты обработаны.")
    if loader['skipped_faces']:
        warnings.append(f"Загрузчик пропустил непригодные грани: {loader['skipped_faces']}. Проверьте исходную модель.")
    if orientation['disoriented_edges']:
        warnings.append(f"Есть несогласованные рёбра. После согласования: {orientation['components_before']} → {orientation['components_after']} связных частей. Нажмите «Исправить сетку».")
    if info['components'] > len(shells):
        warnings.append(f"В таблице {len(shells)} крупнейших частей; общие числа включают все.")
    emit(f"Проверка: {info['triangles']:,} треугольников; {info['components']} фрагментов; несогласованных рёбер {orientation['disoriented_edges']}.")
    report = {'operation': 'check', 'source': str(source), 'units': 'mm', 'checked': True,
            'info': info, 'shells': shells, 'loader': loader, 'warnings': warnings, 'orientation': orientation,
            'acceleration': capabilities(settings.disable_cuda), 'elapsed_seconds': time.monotonic()-started}
    from . import audit
    audit.begin(report, mesh, settings)
    if settings.preserve_cavities:
        from .cavities import identify
        identify(mesh, mm, report, geometry=geometry, shells=shells, check_only=True)
        report['elapsed_seconds'] = time.monotonic()-started
    if info['boundary_loops']:
        from .plane_repair import offer
        profile = offer(mesh, mm, settings)
        if profile and profile['warped_contours'] and info['boundary_loops'] > 1:
            report['plane_offer'] = profile
    if not measure_tolerance:
        report['tolerance_advice'] = dict(advice.fallback('worker_unavailable'), elapsed_seconds=0.)
        tracker.update(100, 'Проверка завершена')
        return report
    report['tolerance_advice'] = advice.fallback()
    tracker.update(96, 'Оценка допуска')
    if ready is not None:
        ready(report)
    def keep_tested(value):
        report['tolerance_advice'] = dict(value, trials=list(value['trials']))
        if on_valid is not None:
            on_valid(report['tolerance_advice'])

    began = time.monotonic()
    try:
        report['tolerance_advice'] = advice.recommend(
            mesh, mm, settings, info, geometry, began + advice.BUDGET_SECONDS - .30, keep_tested)
    except advice._BudgetExpired:
        report['tolerance_advice']['stop_reason'] = 'time_budget'
    except Exception as exc:
        hint = report['tolerance_advice']
        if hint['status'] in ('recommended', 'estimate_only'):
            hint.update(confidence='limited', stop_reason='measurement', diagnostic=str(exc))
        else:
            report['tolerance_advice'] = dict(advice.fallback('measurement'), diagnostic=str(exc))
    if trial_dir is not None:
        from .checked_repair import try_surface
        try:
            report['tolerance_advice'] = try_surface(source, info, report['tolerance_advice'], settings, trial_dir,
                                                    tracker, began + advice.BUDGET_SECONDS - .30, on_valid)
        except Exception as exc:
            report['tolerance_advice']['surface_trial'] = {'status': 'unavailable', 'reason': str(exc)}
    hint = report['tolerance_advice']
    if (info.get('self_intersecting_faces') and hint.get('curve') and not settings.strict_tolerance
            and hint.get('surface_trial', {}).get('status') != 'verified'):
        from .probe import survey, apply
        try:
            stop = min(time.monotonic()+2., began+advice.BUDGET_SECONDS-.30)
            data = survey(mesh, mm, geometry.get('collisions'), stop)
            report['tolerance_advice'] = apply(dict(hint), data, settings)
        except (RuntimeError, ValueError, MemoryError, TimeoutError, IndexError, TypeError) as exc:
            hint['repair_probe'] = dict(reason=str(exc), complete=False)
    report['tolerance_advice']['elapsed_seconds'] = round(time.monotonic()-began, 3)
    report['elapsed_seconds'] = time.monotonic()-started
    tracker.update(100, 'Проверка завершена')
    audit.advice(report)
    return report


def export_preview(source, destination, progress=lambda event: None):
    from meshlib import mrmeshnumpy as mn
    started = time.monotonic()
    tracker = Progress(progress)
    source, mesh, mm, loader = load(source, tracker)
    tracker.update(35, 'Подготовка предпросмотра')
    info = basic_info(mesh, mm)
    from .storage import check_space
    check_space(Path(destination).parent, info['triangles'])
    center = mesh.computeBoundingBox().center()
    # Translation only; keep every triangle and do not simplify the displayed mesh.
    mesh.transform(mm.AffineXf3f.translation(-center))
    vertices = mn.getNumpyVerts(mesh)
    faces = mn.getNumpyFaces(mesh.topology)
    tracker.update(65, 'Передача геометрии в 3D-окно')
    with open(destination, 'wb') as stream:
        np.savez(stream, vertices=vertices, faces=faces)
    tracker.update(100, 'Предпросмотр подготовлен')
    return {'operation': 'preview', 'source': str(source), 'preview': str(destination),
            'checked': False, 'info': info, 'loader': loader, 'acceleration': capabilities(),
            'center_mm': [center.x, center.y, center.z],
            'elapsed_seconds': time.monotonic() - started}
