"""Bounded surface trial for Check. Blender keeps at most one result in memory."""
from dataclasses import asdict, replace
import hashlib
import json
import time


MAX_TRIAL_FACES = 150_000
MAX_RESULT_BYTES = 16 * 1024**2
FILES = ('checked.json', 'checked-vertices.npy', 'checked-faces.npy')


def _digest(path):
    with path.open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()


def try_surface(source, info, hint, settings, folder, tracker, deadline, on_valid):
    """Use only the time left in the supervised advice worker, never a voxel pass."""
    from . import engine
    from .tolerance_curve import current_metrics, priced_advice
    import numpy as np

    from .work import limit
    face_budget = MAX_TRIAL_FACES + min(50000, 32*int(info['triangles']**.5))
    if info['triangles'] > face_budget:
        limit('check:whole_faces', info['triangles'], face_budget, 'regional_trials', hint)
        return hint
    if (hint['status'] != 'recommended' or not hint.get('curve', {}).get('complete')
            or not info['closed'] or not info['self_intersecting_faces'] or not info['topology_valid']
            or settings.strict_tolerance or settings.request_voxel_fallback):
        return hint
    step = hint['surface_mm']
    cost = current_metrics(hint, step)
    if (cost['estimated_voxel_faces'] <= engine.OUTPUT_FACE_BUDGET
            and cost['bbox_cells'] <= settings.voxel_max_cells):
        return hint
    manifest, vertices, faces = (folder / name for name in FILES)
    for attempt in range(2):
        if time.monotonic() >= deadline:
            return dict(hint, stop_reason='time_budget')
        q = float(np.float32(step))  # Same value Blender will store in the FloatProperty.
        tracker.update(97 + attempt, 'Проверка ремонта при ' + f'{step:g}'.replace('.', ',') + ' мм')
        if on_valid:
            on_valid(hint)
        try:
            result = engine.run(source, settings=replace(settings, quality_mm=q), work_dir=folder,
                                array_output=(vertices, faces), checked_advice=hint, surface_only=True)
        except engine.SurfaceUnavailable as exc:
            hint = dict(hint, surface_trial={'status': 'rejected', 'quality_mm': q, 'reason': str(exc)})
            # Only retry at a step already justified by a geometric measurement.
            # The price target for a voxel grid is never a candidate here.
            larger = exc.report.get('adaptive_repair', {}).get('tested_surface_mm')
            if not larger or not q < larger <= min(2*q, hint.get('detail_limit_mm') or .5):
                break
            step = larger
            continue
        measured = result['source_deviation']
        distance = measured.get('max_deviation_mm')
        if (not engine.valid(result['after']) or not result.get('verdict', {}).get('accepted')
                or result.get('requires_confirmation') or distance is None or not distance <= q
                or measured['vertices_over_quality'] or result.get('voxel_passes')):
            return dict(hint, surface_trial={'status': 'rejected', 'quality_mm': q, 'reason': 'verification'})
        result.pop('tolerance_advice', None)
        manifest.write_text(json.dumps(result, ensure_ascii=False, allow_nan=False), encoding='utf-8')
        files = (manifest, vertices, faces)
        if sum(p.stat().st_size for p in files) > MAX_RESULT_BYTES:
            return dict(hint, surface_trial={'status': 'unavailable', 'reason': 'result_size'})
        trial = dict(status='verified', quality_mm=q, algorithm=result['algorithm'],
                     triangles=result['after']['triangles'], max_deviation_mm=distance,
                     sha256=[_digest(p) for p in (source, *files)])
        if step != hint['surface_mm']:
            hint = dict(hint, detail_estimate_mm=hint['surface_mm'], reason='surface_trial',
                        label='Проверенный допуск поверхностного ремонта')
        return priced_advice(dict(hint, surface_mm=step, surface_trial=trial), q)
    return hint


def read_result(folder):
    """Copy the small checked result before the Check directory is removed."""
    paths = [folder / name for name in FILES]
    try:
        if sum(p.stat().st_size for p in paths) <= MAX_RESULT_BYTES:
            return tuple(p.read_bytes() for p in paths)
    except (OSError, MemoryError):
        pass
    return None


def reuse_result(source, settings, hint, folder, outputs):
    """Match the actual re-export and every engine setting, including manual overrides."""
    trial = (hint or {}).get('surface_trial', {})
    if trial.get('status') != 'verified' or trial['quality_mm'] != settings.quality_mm:
        return None
    manifest, vertices, faces = (folder / name for name in FILES)
    try:
        if not manifest.is_file() or [_digest(p) for p in (source, manifest, vertices, faces)] != trial['sha256']:
            return None
        result = json.loads(manifest.read_text(encoding='utf-8'))
        if (result['settings'] != asdict(settings) or result.get('requires_confirmation')
                or not result.get('verdict', {}).get('accepted')):
            return None
    except (OSError, ValueError, KeyError):
        return None
    if outputs[0] == outputs[1] or any(path.exists() for path in outputs):
        return None
    vertices.rename(outputs[0])
    faces.rename(outputs[1])
    result.update(reused_checked_surface=True, tolerance_advice=hint, source=str(source), work_directory=str(folder),
                  artifacts=dict(zip(('vertices', 'faces'), map(str, outputs))))
    return result
