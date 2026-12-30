"""Blender UI and cancellable process orchestration for MeshRepair."""
from __future__ import annotations

from collections import deque
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import textwrap
import time
import tomllib
import uuid

import bpy
from bpy.app.handlers import persistent
from bpy.props import BoolProperty, FloatProperty, IntProperty, PointerProperty, StringProperty
from bpy.types import Operator, Panel, PropertyGroup
from bpy_extras.io_utils import ExportHelper

from .bridge import create_mesh_object, write_result_stl, write_selected_stl
from . import heatmap
from .core import checked_repair
from .core.tolerance_curve import current_metrics, priced_advice, RATIO_TARGET


with Path(__file__).with_name("blender_manifest.toml").open("rb") as manifest:
    _ADDON_VERSION = tomllib.load(manifest)["version"]

_ACTIVE = None
_CACHED_JOB_DIR = None
_LAST_REPAIR = None

_ADVICE = None


def _selection_key(context):
    scene = context.scene
    settings = scene.mesh_repair_settings
    objects = sorted((o.session_uid, o.data.session_uid, tuple(v for row in o.matrix_world for v in row))
                     for o in context.selected_objects if o.type == "MESH")
    return (scene.session_uid, scene.frame_current_final, scene.unit_settings.scale_length, tuple(objects),
            settings.simplify_curved, settings.collapse_coplanar, settings.coplanar_angle_deg,
            settings.strict_tolerance, settings.remove_small_shells, settings.weld_close_vertices,
            settings.restore_sharp_edges, settings.production_resolution_mm, settings.disable_cuda,
            settings.extend_relief_base, settings.preserve_cavities, settings.local_voxel_patch, settings.offer_voxels)


def _current_advice(context):
    if _ADVICE is not None and context.mode == "OBJECT" and _ADVICE["key"] == _selection_key(context):
        return _ADVICE.get("report")
    return None


def _plane_offer(context):
    if _ADVICE is not None and context.mode == "OBJECT" and _ADVICE["key"] == _selection_key(context):
        return _ADVICE.get("plane")
    return None


@persistent
def _geometry_updated(scene, depsgraph):
    global _ADVICE
    if _ADVICE is None:
        return
    watched = _ADVICE["watched"]
    if any(u.is_updated_geometry and u.id.original.session_uid in watched for u in depsgraph.updates):
        _ADVICE = None


@persistent
def _forget_advice(*unused):
    global _ADVICE
    _ADVICE = None


def _quality_changed(settings, context):
    if context and hasattr(context.window_manager, "mesh_repair_runtime"):
        runtime = _runtime(context)
        if runtime.voxel_retry_available or runtime.retry_available:
            runtime.voxel_retry_available = runtime.voxelize_capped_relief = runtime.retry_available = False
            runtime.stage = "Допуск изменён"
            runtime.message = ""
            _redraw(context)


class MeshRepairSettings(PropertyGroup):
    quality_mm: FloatProperty(
        name="Допуск, мм", description="Шаг ремонта. При обычном упрощении единичные участки могут превысить допуск до 12%", default=0.02,
        min=0.0002, max=0.5, precision=4, update=_quality_changed,
    )
    production_resolution_mm: FloatProperty(
        name="Разрешение производства, мм", default=.010, min=0., soft_max=1., precision=3,
        description="При подборе допуска используется пятая часть разрешения. Ноль отключает этот ориентир",
    )
    collapse_coplanar: BoolProperty(name="Схлопывать плоскости", default=True)
    coplanar_angle_deg: FloatProperty(
        name="Угол плоскостей", description="Допустимый угол для схлопывания, градусы",
        default=1.0, min=0.0, max=45.0,
    )
    simplify_curved: BoolProperty(name="Упрощать всю поверхность", default=True)
    strict_tolerance: BoolProperty(
        name="Строго доказывать допуск", default=False,
        description="Проверять верхнюю границу отклонения упрощённой поверхности в пределах выбранного допуска",
    )
    weld_close_vertices: BoolProperty(
        name="Склеивать близкие вершины", default=True,
        description="Порог склейки равен 0,1 от выбранного допуска",
    )
    extend_relief_base: BoolProperty(
        name="Достроить низ рельефа", default=True,
        description="Продлить открытые края рельефа до нижней точки тела и закрыть общей плоскостью, "
                    "сохранив внутренние отверстия. Направление определяется по основанию",
    )
    restore_sharp_edges: BoolProperty(name="Восстанавливать острые рёбра", default=False)
    preserve_cavities: BoolProperty(
        name="Сохранять внутренние полости", default=False, update=_quality_changed,
        description="Сохранить замкнутые внутренние стенки с обратным направлением нормалей. "
                    "Стенки должны целиком находиться внутри замкнутого тела и не касаться других поверхностей",
    )
    remove_small_shells: BoolProperty(
        name="Удалять мелкие оболочки", default=True,
        description="При очистке отдельных тел удалять оболочки меньше 50 граней, "
                    "если диагональ их габаритов не превышает двух допусков",
    )
    disable_cuda: BoolProperty(name="Без CUDA", default=False)
    local_voxel_patch: BoolProperty(
        name="Воксели на стыках", default=False, update=_quality_changed,
        description="При превышении допуска на стыке попробовать локальную сетку с шагом в половину допуска. "
                    "Обрабатываются только проблемные точки, до 5% времени объединения",
    )
    offer_voxels: BoolProperty(
        name="Предлагать воксельный ремонт", default=False, update=_quality_changed,
        description="Если поверхность исправить не удалось, оценить воксельный расчёт. "
                    "Для запуска потребуется отдельное нажатие",
    )
    hide_sources: BoolProperty(name="Скрыть исходники после ремонта", default=True)
    temp_directory: StringProperty(
        name="Временная папка", subtype="DIR_PATH", default="",
        description="Пустое поле использует системную временную папку",
    )
    show_advanced: BoolProperty(name="Расширенные настройки", default=False)


class MeshRepairRuntime(PropertyGroup):
    busy: BoolProperty(default=False, options={"SKIP_SAVE"})
    progress: IntProperty(default=0, min=0, max=100, subtype="PERCENTAGE", options={"SKIP_SAVE"})
    stage: StringProperty(default="Готово", options={"SKIP_SAVE"})
    message: StringProperty(default="", options={"SKIP_SAVE"})
    last_log: StringProperty(default="", options={"SKIP_SAVE"})
    report_text: StringProperty(default="", options={"SKIP_SAVE"})
    result_object: PointerProperty(type=bpy.types.Object, options={"SKIP_SAVE"})
    operation: StringProperty(default="", options={"SKIP_SAVE"})
    retry_available: BoolProperty(default=False, options={"SKIP_SAVE"})
    voxel_retry_available: BoolProperty(default=False, options={"SKIP_SAVE"})
    voxelize_capped_relief: BoolProperty(default=False, options={"SKIP_SAVE"})
    has_result: BoolProperty(default=False, options={"SKIP_SAVE"})
    triangles_before: IntProperty(default=0, options={"SKIP_SAVE"})
    triangles_after: IntProperty(default=0, options={"SKIP_SAVE"})
    components: IntProperty(default=0, options={"SKIP_SAVE"})
    boundary_loops: IntProperty(default=0, options={"SKIP_SAVE"})
    back_contours: IntProperty(default=0, options={"SKIP_SAVE"})
    cavity_count: IntProperty(default=-1, options={"SKIP_SAVE"})
    intersections: IntProperty(default=0, options={"SKIP_SAVE"})
    folded_patches: IntProperty(default=0, options={"SKIP_SAVE"})
    warning_count: IntProperty(default=0, options={"SKIP_SAVE"})
    backend: StringProperty(default="", options={"SKIP_SAVE"})


def _runtime(context):
    return context.window_manager.mesh_repair_runtime


def _redraw(context):
    # PropertyGroup writes from a modal timer do not invalidate the N-panel.
    for window in context.window_manager.windows:
        for area in window.screen.areas:
            if area.type == "VIEW_3D":
                area.tag_redraw()


def _settings_dict(settings, force_no_sharp=False, request_voxels=False):
    return {
        "quality_mm": settings.quality_mm,
        "production_resolution_mm": settings.production_resolution_mm,
        "collapse_coplanar": settings.collapse_coplanar,
        "coplanar_angle_deg": settings.coplanar_angle_deg,
        "simplify_curved": settings.simplify_curved,
        "strict_tolerance": settings.strict_tolerance,
        "weld_close_vertices": settings.weld_close_vertices,
        "extend_relief_base": settings.extend_relief_base,
        "restore_sharp_edges": settings.restore_sharp_edges and not force_no_sharp,
        "remove_small_shells": settings.remove_small_shells,
        "limit_shell_size": True,
        "preserve_cavities": settings.preserve_cavities,
        "disable_cuda": settings.disable_cuda,
        "local_voxel_patch": settings.local_voxel_patch,
        "request_voxel_fallback": request_voxels and settings.offer_voxels,
        "voxel_policy": "manual" if settings.offer_voxels else "off",
        "temp_directory": "",
    }


def _python_prefix():
    explicit = os.environ.get("MESH_REPAIR_PYTHON")
    if explicit and Path(explicit).is_file():
        return [explicit]
    executable = Path(sys.executable)
    if executable.name.lower().startswith("python"):
        return [str(executable)]
    version = f"{sys.version_info.major}.{sys.version_info.minor}"
    blender_dir = Path(bpy.app.binary_path).resolve().parent
    names = ("python.exe", f"python{version}", f"python{sys.version_info.major}", "python")
    roots = (
        blender_dir / f"{bpy.app.version[0]}.{bpy.app.version[1]}" / "python" / "bin",
        Path(sys.prefix) / "bin",
    )
    for root in roots:
        for name in names:
            candidate = root / name
            if candidate.is_file():
                return [str(candidate)]
    return [bpy.app.binary_path, "--background", "--factory-startup", "--python",
            str(Path(__file__).with_name("worker.py")), "--"]


def _command(job, operation):
    worker = Path(__file__).with_name("worker.py")
    prefix = _python_prefix()
    if len(prefix) == 1:
        prefix.append(str(worker))
    command = prefix + [
        operation,
        "--source", str(job["source"]),
        "--settings", str(job["settings"]),
        "--job-dir", str(job["core_dir"]),
        "--progress-file", str(job["progress_file"]),
        "--result-file", str(job["result_file"]),
    ]
    if operation == "repair":
        command += ["--vertices", str(job["vertices"]), "--faces", str(job["faces"])]
    elif operation == "heatmap":
        command += ["--vertices", str(job["vertices"]), "--distances", str(job["distances"])]
    return command


def _read_progress(job, runtime):
    path = job["progress_file"]
    if not path.exists():
        return
    with path.open("rb") as stream:
        stream.seek(job["progress_offset"])
        data = stream.read()
        job["progress_offset"] = stream.tell()
    pending = job["progress_pending"] + data
    lines = pending.split(b"\n")
    job["progress_pending"] = lines.pop()
    for line in lines:
        if not line:
            continue
        try:
            event = json.loads(line.decode("utf-8", errors="replace"))
        except (ValueError, UnicodeDecodeError):
            continue
        if event.get("type") == "progress":
            value = event.get("value", {})
            job["last_worker_progress"] = value
            runtime.progress = max(runtime.progress, int(value.get("percent", 0)))
            runtime.stage = str(value.get("stage", runtime.stage))
        elif event.get("type") == "log":
            runtime.last_log = str(event.get("value", ""))[-1024:]
        elif event.get("type") == "diagnostic":
            job["diagnostics"].update(event["value"])
            continue
        job["event_tail"].append(event)


def _interrupted_report(job, runtime):
    path = job["directory"] / "worker.log"
    tail = ""
    if path.is_file():
        with path.open("rb") as stream:
            stream.seek(max(0, path.stat().st_size - 16_384))
            tail = stream.read().decode("utf-8", errors="replace")
    return {"operation": job["operation"], "settings": json.loads(job["settings"].read_text(encoding="utf-8")),
            "blender_source_objects": job["source_names"], "blender_mm_per_unit": job["mm_per_unit"],
            "elapsed_seconds": time.monotonic() - job["started"], "last_progress": job.get("last_worker_progress"),
            "last_log": runtime.last_log, "worker_diagnostics": job["diagnostics"],
            "events": list(job["event_tail"]), "worker_log_tail": tail}


def _store_report(name, report):
    report["blender_addon_version"] = _ADDON_VERSION
    base = f"MeshRepair Report - {name}"
    text = bpy.data.texts.new(base)
    text.write(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    return text


def _update_summary(runtime, report, operation):
    if operation == "check":
        before = after = report.get("info", {})
    else:
        before = report.get("before", {})
        after = report.get("after", report.get("reconstruction_validation", {}))
        if not after and report.get("status") == "voxel_fallback_available":
            before = after = report.get("after_hole_filling", before)
    runtime.triangles_before = int(before.get("triangles", 0) or 0)
    runtime.triangles_after = int(after.get("triangles", 0) or 0)
    runtime.components = int(after.get("components", 0) or 0)
    cavities = report.get("cavities", {})
    runtime.cavity_count = int(cavities.get("found" if operation == "check" else "preserved", -1))
    runtime.boundary_loops = int(after.get("boundary_loops", 0) or 0)
    runtime.back_contours = 0
    if operation == "repair" and report.get("after") and not report.get("voxel_passes"):
        if report.get("rim_capping", {}).get("accepted"):
            runtime.back_contours = report["rim_capping"]["loops"]
        elif report.get("relief_backing", {}).get("accepted"):
            runtime.back_contours = report.get("hole_filling", {}).get("filled", 0)
    runtime.intersections = int(after.get("self_intersecting_faces", 0) or 0)
    runtime.folded_patches = int(after.get("folds", {}).get("patches", 0))
    runtime.warning_count = len(report.get("warnings", []))
    acceleration = report.get("acceleration", {})
    devices = [str(report.get("compute_device", "")), *acceleration.get("projection_backends", [])]
    runtime.backend = "CPU + CUDA" if any("cuda" in value.lower() for value in devices) else "CPU"
    runtime.has_result = bool(before or after)


def _apply_checked_quality(context, job, report):
    hint = _current_advice(context)
    settings = context.scene.mesh_repair_settings
    q = _advised_quality(context, hint)
    if q is None or settings.strict_tolerance or settings.quality_mm != job["quality_mm"]:
        return
    settings.quality_mm = q
    hint = priced_advice(hint, settings.quality_mm)
    hint["applied_on_check"] = True
    _ADVICE["report"] = report["tolerance_advice"] = hint
    if hint.get("surface_trial", {}).get("status") == "verified":
        _ADVICE["prepared"] = checked_repair.read_result(job["core_dir"])


@persistent
def _forget_result(*unused):
    global _CACHED_JOB_DIR, _LAST_REPAIR
    _LAST_REPAIR = None
    if _CACHED_JOB_DIR is not None:
        shutil.rmtree(_CACHED_JOB_DIR, ignore_errors=True)
        _CACHED_JOB_DIR = None


def _cache_result(job, report):
    """One checked snapshot for import recovery, STL export and the deviation map."""
    global _CACHED_JOB_DIR, _LAST_REPAIR
    info = report.get("after", {})
    transfer = report.get("serialization", {})
    if not (report.get("status") in {"repaired", "repaired_multiple_shells"}
            and info.get("closed") and info.get("topology_valid")
            and info.get("boundary_loops") == info.get("self_intersecting_faces") == 0
            and transfer.get("exact_roundtrip") and transfer.get("triangles") == info.get("triangles")
            and job["vertices"].is_file() and job["faces"].is_file()):
        raise ValueError("Нет проверенной сетки для импорта.")
    _forget_result()
    job.update(pending=True, repair_status=report["status"], report_name="", regions=report.get("regions", []))
    _CACHED_JOB_DIR = job["directory"]
    _LAST_REPAIR = job


def _place_result(context, job, runtime):
    if context.scene.session_uid != job["scene_uid"]:
        raise ValueError("Вернитесь в исходную сцену и добавьте результат.")
    heatmap.hide()
    repaired = create_mesh_object(context, job["vertices"], job["faces"],
                                  job["result_name"], job["mm_per_unit"])
    job.update(result_object=repaired, pending=False)
    runtime.result_object = repaired
    repaired["mesh_repair_report"] = job["report_name"]
    repaired["mesh_repair_quality_mm"] = job["quality_mm"]
    # Hide only the actual inputs still present in this layer, never a
    # replacement object which inherited a source name while the worker ran.
    if job["hide_sources"]:
        for source in list(context.view_layer.objects):
            if source.session_uid in job["source_uids"]:
                try:
                    source.hide_set(True)
                except RuntimeError:
                    pass  # The result is already visible and usable.
    runtime.message = f"Создан объект {repaired.name}."
    runtime.progress, runtime.stage = 100, "Готово"


def _pending_result():
    return _LAST_REPAIR is not None and _LAST_REPAIR.get("pending", False)


def _finish_job(context, job):
    global _ACTIVE
    runtime = _runtime(context)
    _read_progress(job, runtime)
    job["log_stream"].close()
    result = None
    report = None
    retain_job = False
    try:
        if job["result_file"].is_file():
            result = json.loads(job["result_file"].read_text(encoding="utf-8"))
        if job.get("cancelled"):
            # The panel can already say Stop; retain the actual worker stage.
            cancelled = dict(_interrupted_report(job, runtime), status="cancelled")
            runtime.report_text = _store_report(job["result_name"], cancelled).name
            runtime.stage = "Остановлено"
            runtime.message = "Расчёт остановлен пользователем."
            return
        if not result:
            runtime.stage = "Ошибка"
            runtime.message = (f"Процесс завершился с кодом {job['process'].returncode}. "
                               "Подробности сохранены в JSON-отчёте.")
            report = dict(_interrupted_report(job, runtime), status="error", error=runtime.message,
                          returncode=job["process"].returncode)
            runtime.report_text = _store_report(job["result_name"], report).name
            return
        status = result.get("status")
        if job["operation"] == "heatmap":
            if status != "ok":
                raise RuntimeError(result.get("message", "Не удалось построить карту."))
            import numpy as np

            target = job["result_object"]
            _validate_map_geometry(job)
            heatmap.attach(target, np.load(job["distances"], allow_pickle=False), job["quality_mm"],
                           regions=job.get("regions", ()), mm_per_unit=job["mm_per_unit"])
            heatmap.show(context, target)
            runtime.progress, runtime.stage = 100, "Карта отклонений"
            return
        if result.get("report") and Path(result["report"]).is_file():
            report = json.loads(Path(result["report"]).read_text(encoding="utf-8"))
            report["blender_source_objects"] = job["source_names"]
            report["blender_mm_per_unit"] = job["mm_per_unit"]
            if _ADVICE is not None and _ADVICE["job_id"] == job["id"]:
                _ADVICE["report"] = report.get("tolerance_advice")
                _ADVICE["plane"] = report.get("plane_offer")
                if status == "ok" and job["operation"] == "check":
                    _apply_checked_quality(context, job, report)
            if status == "ok" and job["operation"] == "repair":
                _cache_result(job, report)
                retain_job = True
                runtime.result_object = None
            text = _store_report(job["result_name"], report)
            job["report_name"] = runtime.report_text = text.name
            if status in {"ok", "voxel_fallback_available", "retry_without_sharpening"}:
                _update_summary(runtime, report, job["operation"])
            elif report.get("reconstruction_validation"):
                _update_summary(runtime, report, job["operation"])
                runtime.has_result = False
        if status == "plane_closure_available":
            runtime.stage = "Открытый рельеф"
            runtime.message = result["message"]
            return
        if status in {"retry_without_sharpening", "voxel_fallback_available"}:
            runtime.retry_available = status == "retry_without_sharpening"
            runtime.voxel_retry_available = status == "voxel_fallback_available" or job.get("request_voxels", False)
            runtime.voxelize_capped_relief = bool((report or {}).get("voxel_preflight", {}).get("capped_relief"))
            runtime.stage = "Нужен повтор" if runtime.retry_available else "Воксельный ремонт"
            if not runtime.retry_available and report and report.get("voxel_preflight", {}).get("wide_open_rim"):
                runtime.stage = "Воксели для открытого контура"
            runtime.message = result["message"]
            return
        if status != "ok":
            runtime.stage = "Ошибка"
            runtime.message = result.get("message", "Неизвестная ошибка worker.")
            return
        if job["operation"] == "repair":
            if not retain_job:
                raise ValueError("Отсутствует отчёт проверки сетки.")
            if report.get("requires_confirmation"):
                peak = report["verdict"]["max_mm"]
                job.update(review_peak=peak, hide_sources=False)
                runtime.progress = 100
                runtime.stage = "Допуск не проверен" if peak is None else "Превышен допуск"
                runtime.message = "Сетка замкнута. Проверьте вариант перед использованием."
                return
            _place_result(context, job, runtime)
        else:
            runtime.message = "Проверка завершена."
            runtime.progress, runtime.stage = 100, "Готово"
    except Exception as exc:
        runtime.stage = "Ошибка импорта" if retain_job else "Ошибка"
        runtime.message = str(exc)
        if report is not None and runtime.report_text:
            report.update(status="import_error" if retain_job else "error", error=str(exc))
            if retain_job:
                report["verified_repair_status"] = job["repair_status"]
            text = bpy.data.texts[runtime.report_text]
            text.clear()
            text.write(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    finally:
        runtime.busy = False
        if job.get("timer") is not None:
            context.window_manager.event_timer_remove(job["timer"])
        if not retain_job:
            shutil.rmtree(job["directory"], ignore_errors=True)
        _ACTIVE = None
        _redraw(context)


def _begin(context, operation, operator, force_no_sharp=False, request_voxels=False, request_plane=False):
    global _ACTIVE, _ADVICE
    if _ACTIVE is not None:
        operator.report({"WARNING"}, "MeshRepair уже выполняет задачу.")
        return {"CANCELLED"}
    if request_plane and not _plane_offer(context):
        operator.report({"WARNING"}, "Выделение или настройки изменились. Проверьте сетку заново.")
        return {"CANCELLED"}
    if operation == "check":
        _ADVICE = None
    settings = context.scene.mesh_repair_settings
    runtime = _runtime(context)
    rebuild_back = request_voxels and runtime.voxel_retry_available and runtime.voxelize_capped_relief
    runtime.voxelize_capped_relief = False
    runtime.busy = True
    runtime.operation = operation
    runtime.progress = 0
    runtime.stage = "Подготовка геометрии"
    runtime.message = ""
    runtime.last_log = ""
    runtime.retry_available = False
    runtime.voxel_retry_available = False
    if operation != "heatmap":
        runtime.has_result = False
        runtime.report_text = ""
    _redraw(context)
    try:
        parent = None
        if settings.temp_directory:
            parent = Path(bpy.path.abspath(settings.temp_directory)).expanduser().resolve()
            parent.mkdir(parents=True, exist_ok=True)
        directory = Path(tempfile.mkdtemp(prefix="meshrepair-blender-", dir=parent))
        job = {
            "id": uuid.uuid4().hex,
            "started": time.monotonic(),
            "operation": operation,
            "directory": directory,
            "source": directory / "source.stl",
            "settings": directory / "settings.json",
            "core_dir": directory / "core-job",
            "progress_file": directory / "progress.jsonl",
            "result_file": directory / "result.json",
            "vertices": directory / "result-vertices.npy",
            "faces": directory / "result-faces.npy",
            "distances": directory / "distances.npy",
            "progress_offset": 0,
            "progress_pending": b"",
            "event_tail": deque(maxlen=120),
            "diagnostics": {},
            "source_names": [obj.name for obj in context.selected_objects if obj.type == "MESH"],
            "scene_uid": context.scene.session_uid,
            "source_uids": {obj.session_uid for obj in context.selected_objects if obj.type == "MESH"},
            "quality_mm": settings.quality_mm,
            "request_voxels": request_voxels,
            "hide_sources": settings.hide_sources,
        }
        active = context.view_layer.objects.active
        job["result_name"] = ((active.name if active and active.type == "MESH" else "Mesh") + "_repaired")[:63]
        if operation == "heatmap":
            if _LAST_REPAIR is None:
                raise ValueError("Сначала исправьте модель.")
            for key in ("source", "settings", "vertices", "result_object", "quality_mm", "mm_per_unit", "regions"):
                job[key] = _LAST_REPAIR[key]
            _validate_map_geometry(job)
        else:
            export = write_selected_stl(context, job["source"], "SCENE")
            job["mm_per_unit"] = export["mm_per_blender_unit"]
            plane_offered = operation == "repair" and bool(_plane_offer(context))
            previous = _current_advice(context) if operation == "repair" else None
            prepared = _ADVICE.get("prepared") if previous else None
            _ADVICE = {"key": _selection_key(context), "job_id": job["id"], "report": previous,
                       "watched": {uid for obj in context.selected_objects if obj.type == "MESH"
                                   for uid in (obj.session_uid, obj.data.session_uid)}}
            values = _settings_dict(settings, force_no_sharp, request_voxels)
            if request_plane:
                values["request_plane"] = True
            elif plane_offered:
                values["plane_already_offered"] = True
            elif previous and previous.get("origin") == "check" and previous.get("curve", {}).get("complete"):
                values["checked_advice"] = previous
                if (prepared and not request_voxels and not force_no_sharp
                        and previous["surface_trial"]["quality_mm"] == settings.quality_mm):
                    job["core_dir"].mkdir()
                    for name, data in zip(checked_repair.FILES, prepared):
                        (job["core_dir"] / name).write_bytes(data)
            if rebuild_back:
                values["voxelize_capped_relief"] = True
            job["settings"].write_text(json.dumps(values, indent=2), encoding="utf-8")
        log_stream = (directory / "worker.log").open("wb")
        job["log_stream"] = log_stream
        environment = os.environ.copy()
        environment["PYTHONNOUSERSITE"] = "1"
        environment["MESH_REPAIR_BLENDER_BINARY"] = bpy.app.binary_path
        flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        job["process"] = subprocess.Popen(_command(job, operation), stdout=log_stream, stderr=subprocess.STDOUT,
                                          env=environment, creationflags=flags)
        job["timer"] = context.window_manager.event_timer_add(0.2, window=context.window)
        operator._mesh_repair_job_id = job["id"]
        context.window_manager.modal_handler_add(operator)
        _ACTIVE = job
        runtime.stage = "Запуск MeshRepair"
        _redraw(context)
        return {"RUNNING_MODAL"}
    except Exception as exc:
        if "job" in locals():
            _ACTIVE = None
            if job.get("timer") is not None:
                context.window_manager.event_timer_remove(job["timer"])
            process = job.get("process")
            if process is not None and process.poll() is None:
                process.terminate()
            stream = job.get("log_stream")
            if stream is not None and not stream.closed:
                stream.close()
        runtime.busy = False
        runtime.stage = "Ошибка запуска"
        runtime.message = str(exc)
        if "directory" in locals():
            shutil.rmtree(directory, ignore_errors=True)
        operator.report({"ERROR"}, str(exc))
        _redraw(context)
        return {"CANCELLED"}


class _MeshRepairModal:
    _mesh_repair_job_id = ""

    def modal(self, context, event):
        job = _ACTIVE
        if job is None or job["id"] != self._mesh_repair_job_id:
            return {"CANCELLED"}
        if event.type == "ESC":
            job["cancelled"] = True
            job["process"].terminate()
        # Blender's Event exposes the type, not the timer that generated it.
        # Polling on another TIMER is harmless; the job id above owns this modal.
        if event.type == "TIMER":
            _read_progress(job, _runtime(context))
            _redraw(context)
            if job["process"].poll() is not None:
                _finish_job(context, job)
                return {"FINISHED"}
        return {"PASS_THROUGH"}


class MESH_REPAIR_OT_repair_selected(_MeshRepairModal, Operator):
    bl_idname = "mesh_repair.repair_selected"
    bl_label = "Исправить выбранное"
    bl_description = "Создать исправленный объект из выбранных mesh-объектов"
    bl_options = {"REGISTER"}

    force_no_sharp: BoolProperty(default=False, options={"SKIP_SAVE"})
    request_voxels: BoolProperty(default=False, options={"SKIP_SAVE", "HIDDEN"})

    @classmethod
    def poll(cls, context):
        return _ACTIVE is None and any(obj.type == "MESH" for obj in context.selected_objects)

    def execute(self, context):
        return _begin(context, "repair", self, self.force_no_sharp, self.request_voxels)


class MESH_REPAIR_OT_close_plane(_MeshRepairModal, Operator):
    bl_idname = "mesh_repair.close_plane"
    bl_label = "Закрыть плоскостью"
    bl_description = ("Соединить видимый рельеф с плоским дном. Поднутрения и скрытые углубления рельефа заполнятся. "
                      "Исходные объекты сохранятся")

    @classmethod
    def poll(cls, context):
        return _ACTIVE is None and bool(_plane_offer(context))

    def execute(self, context):
        return _begin(context, "repair", self, request_plane=True)


class MESH_REPAIR_OT_check_selected(_MeshRepairModal, Operator):
    bl_idname = "mesh_repair.check_selected"
    bl_label = "Проверить"
    bl_description = "Проверить сетку и подставить рекомендованный допуск. Геометрия останется без изменений"

    @classmethod
    def poll(cls, context):
        return _ACTIVE is None and any(obj.type == "MESH" for obj in context.selected_objects)

    def execute(self, context):
        return _begin(context, "check", self)


def _advised_quality(context, advice):
    if not advice or advice.get("status") != "recommended":
        return None
    if _runtime(context).voxel_retry_available:
        return advice.get("tested_surface_mm") or advice.get("voxel_mm")
    if advice.get("stop_reason") or advice.get("surface_trial", {}).get("status") in {"rejected", "unavailable"}:
        return None
    return advice.get("surface_mm")


class MESH_REPAIR_OT_apply_tolerance(Operator):
    bl_idname = "mesh_repair.apply_tolerance"
    bl_label = "Применить допуск"
    bl_description = "Подставить рекомендацию для текущего выделения в поле допуска"
    bl_options = {"INTERNAL"}

    @classmethod
    def poll(cls, context):
        return not _runtime(context).busy and _advised_quality(context, _current_advice(context)) is not None

    def execute(self, context):
        q = _advised_quality(context, _current_advice(context))
        if q is None:
            return {"CANCELLED"}
        context.scene.mesh_repair_settings.quality_mm = q
        _redraw(context)
        return {"FINISHED"}


class MESH_REPAIR_OT_choose_limit(Operator):
    bl_idname = "mesh_repair.choose_limit"
    bl_label = "Выбрать предел допуска"
    bl_description = "Изменить допуск вручную при конфликте толщины и разрешения производства"
    bl_options = {"INTERNAL"}
    geometry: BoolProperty(default=True)

    def execute(self, context):
        hint = _current_advice(context)
        if not hint or hint.get("reason") != "wall_floor_conflict" or _runtime(context).busy:
            return {"CANCELLED"}
        q = hint.get("detail_option_mm" if self.geometry else "production_option_mm")
        if q is None or not .0002 <= q <= .5:
            return {"CANCELLED"}
        context.scene.mesh_repair_settings.quality_mm = q
        self.report({"WARNING"}, "Шаг ниже производственного предела" if self.geometry else
                    "Проверьте сохранность тонких стенок")
        _redraw(context)
        return {"FINISHED"}


class MESH_REPAIR_OT_stop(Operator):
    bl_idname = "mesh_repair.stop"
    bl_label = "Остановить"
    bl_description = "Завершить отдельный процесс MeshRepair"

    @classmethod
    def poll(cls, context):
        return _ACTIVE is not None

    def execute(self, context):
        if _ACTIVE is not None:
            _ACTIVE["cancelled"] = True
            _ACTIVE["process"].terminate()
            runtime = _runtime(context)
            runtime.stage = "Остановка..."
            runtime.message = "Ожидание завершения процесса."
            _redraw(context)
        return {"FINISHED"}


class MESH_REPAIR_OT_retry_import(Operator):
    bl_idname = "mesh_repair.retry_import"
    bl_label = "Добавить в сцену"
    bl_description = "Добавить последнюю проверенную сетку без повторного ремонта"

    @classmethod
    def poll(cls, context):
        return (_ACTIVE is None and _pending_result() and context.mode == "OBJECT"
                and context.scene.session_uid == _LAST_REPAIR["scene_uid"])

    def execute(self, context):
        runtime = _runtime(context)
        job = _LAST_REPAIR
        try:
            _place_result(context, job, runtime)
        except Exception as exc:
            runtime.stage, runtime.message = "Ошибка импорта", str(exc)
            self.report({"WARNING"}, str(exc))
            return {"CANCELLED"}
        runtime.operation = "repair"
        runtime.retry_available = runtime.voxel_retry_available = False
        runtime.report_text = job["report_name"]
        text = bpy.data.texts.get(runtime.report_text)
        if text:
            report = json.loads(text.as_string())
            if "review_peak" in job:
                report.update(requires_confirmation=False, confirmed_by_user=True)
            else:
                report["previous_import_error"] = report.pop("error", "")
            report["status"] = job["repair_status"]
            text.clear()
            text.write(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
            _update_summary(runtime, report, "repair")
        _redraw(context)
        return {"FINISHED"}


class MESH_REPAIR_OT_save_result(Operator, ExportHelper):
    bl_idname = "mesh_repair.save_result"
    bl_label = "Сохранить STL"
    bl_description = "Сохранить результат ремонта в миллиметрах без последующих правок в сцене"
    filename_ext = ".stl"
    filter_glob: StringProperty(default="*.stl", options={"HIDDEN"})

    @classmethod
    def poll(cls, context):
        return (_ACTIVE is None and _LAST_REPAIR is not None and
                (_pending_result() or (_runtime(context).operation == "repair"
                 and _runtime(context).report_text == _LAST_REPAIR["report_name"])))

    def invoke(self, context, event):
        self.filepath = bpy.path.clean_name(_LAST_REPAIR["result_name"]) + ".stl"
        return ExportHelper.invoke(self, context, event)

    def execute(self, context):
        try:
            write_result_stl(_LAST_REPAIR["vertices"], _LAST_REPAIR["faces"], bpy.path.abspath(self.filepath))
        except (OSError, ValueError, OverflowError) as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        self.report({"INFO"}, f"STL сохранён в {self.filepath}")
        return {"FINISHED"}


class MESH_REPAIR_OT_save_report(Operator, ExportHelper):
    bl_idname = "mesh_repair.save_report"
    bl_label = "Сохранить JSON-отчёт"
    filename_ext = ".json"
    filter_glob: StringProperty(default="*.json", options={"HIDDEN"})

    @classmethod
    def poll(cls, context):
        name = _runtime(context).report_text
        return bool(name and bpy.data.texts.get(name))

    def execute(self, context):
        text = bpy.data.texts.get(_runtime(context).report_text)
        Path(self.filepath).write_text(text.as_string(), encoding="utf-8")
        self.report({"INFO"}, f"Отчёт сохранён: {self.filepath}")
        return {"FINISHED"}


def _map_target(context):
    obj = context.view_layer.objects.active
    return obj if heatmap.available(obj) else _runtime(context).result_object


def _validate_map_geometry(job):
    import numpy as np

    obj = job["result_object"]
    reference = np.load(job["vertices"], mmap_mode="r", allow_pickle=False)
    coordinates = np.empty((len(obj.data.vertices), 3), dtype=np.float32)
    obj.data.vertices.foreach_get("co", coordinates.ravel())
    if (obj.mode != "OBJECT" or obj.modifiers or not np.array_equal(np.asarray(obj.matrix_world), np.eye(4))
            or coordinates.shape != reference.shape
            or not np.array_equal(coordinates, np.asarray(reference) / float(job["mm_per_unit"]))):
        raise ValueError("Результат изменён после ремонта. Для точной карты выполните ремонт заново.")


class MESH_REPAIR_OT_view_deviation(_MeshRepairModal, Operator):
    bl_idname = "mesh_repair.view_deviation"
    bl_label = "Посмотреть отклонения"
    bl_description = "Расстояния вершин результата до исходной поверхности; синий — 0, зелёный — допуск, красный — 2 допуска, пурпурный — участок превышения"

    @classmethod
    def poll(cls, context):
        obj = _map_target(context)
        return _ACTIVE is None and (heatmap.available(obj) or (
            obj is not None and _LAST_REPAIR is not None and obj == _LAST_REPAIR.get("result_object")))

    def execute(self, context):
        obj = _map_target(context)
        if heatmap.active(obj):
            heatmap.hide()
            _runtime(context).stage = "Готово"
        elif heatmap.available(obj):
            heatmap.show(context, obj)
            _runtime(context).stage = "Карта отклонений"
        else:
            return _begin(context, "heatmap", self)
        _redraw(context)
        return {"FINISHED"}


class MESH_REPAIR_OT_details(Operator):
    bl_idname = "mesh_repair.details"
    bl_label = "Подробности"

    def invoke(self, context, event):
        return context.window_manager.invoke_popup(self, width=480)

    def draw(self, context):
        import textwrap

        for line in textwrap.wrap(_runtime(context).message, width=60):
            self.layout.label(text=line)

    def execute(self, context):
        return {"FINISHED"}


def _stage_label(runtime):
    if runtime.stage == "Ошибка импорта":
        return "Сетка не добавлена в сцену"
    if runtime.stage == "Ошибка" and runtime.operation == "repair":
        return "Ремонт не завершён"
    return runtime.stage


def _metric(layout, label, value):
    row = layout.row(align=True)
    row.label(text=label)
    row.alignment = "EXPAND"
    right = row.row()
    right.alignment = "RIGHT"
    right.label(text=str(value))


def _draw_advice(box, context, width):
    advice = _current_advice(context)
    if not advice:
        return
    runtime = _runtime(context)
    settings = context.scene.mesh_repair_settings
    line_width = max(12, int((width - 30) / 7))

    def note(message):
        for line in textwrap.wrap(message, width=line_width):
            box.label(text=line)

    def mm(value):
        return f"{value:.4f}".rstrip("0").rstrip(".").replace(".", ",") + " мм"

    if runtime.voxel_retry_available:
        faces = advice.get("preflight_faces")
        if faces:
            count = (f"{faces/1e9:.2f} млрд" if faces >= 1e9 else
                     f"{faces/1e6:.1f} млн" if faces >= 1e6 else
                     f"{faces/1e3:.0f} тыс." if faces >= 1e4 else str(faces))
            _metric(box, "Граней вокселей", "≈ " + count.replace(".", ","))
        if advice.get("tested_surface_mm") is not None:
            _metric(box, "Проба без вокселей", mm(advice["tested_surface_mm"]))
            if _advised_quality(context, advice) is not None:
                box.operator("mesh_repair.apply_tolerance", text="Применить допуск")
            else:
                note("Проверьте сохранность деталей")
            return
    metrics = current_metrics(advice, settings.quality_mm)
    lower_bound = metrics.get("voxel_ratio_lower_bound", advice.get("voxel_ratio_lower_bound"))
    if lower_bound is not None and runtime.voxel_retry_available:
        _metric(box, "Воксели / исходник", f"≈ {lower_bound:,.0f}×".replace(",", " "))
    if metrics:
        fraction = metrics["remaining_fraction"]
        if fraction is not None:
            _metric(box, "Грани после QEM", "< 1 %" if 0 < fraction < .01 else f"≈ {fraction:.0%}")
        threshold = advice["curve"]["q90"]
        if threshold["mm"] is not None:
            sign = {"below": "< ", "above": "> "}.get(threshold["bound"], "≈ ")
            _metric(box, "Порог 90 %", sign + mm(threshold["mm"]))
        ratio = metrics["voxel_ratio"]
        if ratio is not None and settings.offer_voxels:
            _metric(box, "Воксели / QEM", "< 1×" if ratio < 1 else f"≈ {ratio:,.0f}×".replace(",", " "))
        if metrics["below_useful_range"]:
            note("Для упрощения допуск излишне мал")
        if runtime.voxel_retry_available and ratio is not None and ratio > RATIO_TARGET:
            target = advice.get("cost_target_mm")
            if target is not None:
                if advice.get("voxel_mm") != target:
                    _metric(box, "Воксели ≤ 100×", mm(target))
                if advice.get("cost_target_exceeds_detail"):
                    note("Шаг превышает предел для сохранения деталей")
                elif advice.get("voxel_detail_limit_mm") is None:
                    note("Для этого шага проверьте толщину")
            elif advice["curve"]["complete"]:
                note("В диапазоне до 0,5 мм выше 100×")

    q = _advised_quality(context, advice)
    trial = advice.get("surface_trial", {}).get("status")
    if not runtime.voxel_retry_available and q is None and advice.get("status") == "recommended":
        _metric(box, "По деталям", mm(advice["surface_mm"]))
        note("Пробный ремонт не прошёл проверку" if trial == "rejected" else "Проверка допуска не завершена")
        return
    probe = advice.get("repair_probe", {})
    if probe.get("samples"):
        rate = sum(s["required_mm"] is not None and s["required_mm"] <= settings.quality_mm for s in probe["samples"])
        _metric(box, "Проба участков", f"{rate} / {len(probe['samples'])}")
    if advice.get("status") == "estimate_only":
        if not runtime.voxel_retry_available and advice["surface_mm"] is not None:
            _metric(box, "По кривой QEM", mm(advice["surface_mm"]))
        note("Проверка деталей не завершена")
        return
    if (runtime.voxel_retry_available and advice.get("status") == "recommended"
            and (metrics.get("voxel_ratio") or 0) > RATIO_TARGET and q is None
            and advice.get("voxel_detail_limit_mm") is not None):
        _metric(box, "Для деталей ≤", mm(advice["voxel_detail_limit_mm"]))
        return
    if q is None:
        if advice.get("reason") == "wall_floor_conflict":
            _metric(box, "Размер детали", mm(advice["limiting"]["size_mm"]))
            _metric(box, "Для геометрии ≤", mm(advice["detail_limit_mm"]))
            _metric(box, "Для печати ≥", mm(advice["physical_floor_mm"]))
            if advice.get("detail_option_mm") is not None:
                button = box.operator("mesh_repair.choose_limit", text="Деталь " + mm(advice["detail_option_mm"]))
                button.geometry = True
            if advice.get("production_option_mm") is not None:
                button = box.operator("mesh_repair.choose_limit", text="Печать " + mm(advice["production_option_mm"]))
                button.geometry = False
        message = {
            "time_budget": "Недостаточно измерений за отведённое время",
            "wall_floor_conflict": "Проверьте толщину стенки перед печатью",
            "repair_floor_conflict": "Локальные пробы не подтвердили допуск. Доступен ремонт всей сборки",
            "measured_detail_conflict": "На минимальном шаге теряется измеренная деталь",
            "flat": "Плоская поверхность без толщины",
            "precision": "Нижняя граница выше диапазона допуска",
        }.get(advice.get("reason"), "Допуск оценить не удалось")
        if runtime.voxel_retry_available and advice.get("status") == "recommended":
            message = ("Шаг для деталей ниже допустимого" if advice.get("voxel_below_minimum")
                       else "Толщина для вокселей не подтверждена")
        note(message)
        return
    label = "Рекомендуется"
    if runtime.voxel_retry_available:
        label = "Воксели ≤ 100×" if q == advice.get("cost_target_mm") else "Для вокселей"
    elif trial == "verified":
        label = "Проверен ремонт"
    _metric(box, label, mm(q))
    if advice.get("confidence") == "limited" and (trial != "verified" or runtime.voxel_retry_available):
        box.label(text="Оценка ограничена")
    if abs(settings.quality_mm - q) > .00001:
        title = "Задать шаг вокселей" if runtime.voxel_retry_available else "Применить допуск"
        box.operator("mesh_repair.apply_tolerance", text=title)


class MESHREPAIR_PT_panel(Panel):
    bl_label = "Mesh Repair"
    bl_idname = "MESHREPAIR_PT_panel"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Mesh Repair"

    def draw(self, context):
        layout = self.layout
        settings = context.scene.mesh_repair_settings
        runtime = _runtime(context)
        selected = sum(1 for obj in context.selected_objects if obj.type == "MESH")
        layout.operator_context = "INVOKE_DEFAULT"
        layout.operator("mesh_repair.check_selected", icon="VIEWZOOM")
        box = layout.box()
        _metric(box, "Выбрано", selected)
        width = getattr(context.region, "width", 220) / max(1., context.preferences.system.ui_scale)
        for line in textwrap.wrap(_stage_label(runtime), width=max(12, int((width - 30) / 7))):
            box.label(text=line)
        if runtime.busy:
            elapsed = int(time.monotonic() - _ACTIVE["started"]) if _ACTIVE else 0
            box.progress(factor=runtime.progress / 100, type="BAR",
                         text=f"{runtime.progress}%   {elapsed//60}:{elapsed%60:02}")
            box.operator("mesh_repair.stop", icon="CANCEL")
        if runtime.has_result and not runtime.voxel_retry_available:
            _metric(box, "Грани до", f"{runtime.triangles_before:,}")
            if runtime.triangles_after != runtime.triangles_before:
                _metric(box, "Грани после", f"{runtime.triangles_after:,}")
            _metric(box, "Оболочки", runtime.components)
            if runtime.cavity_count >= 0:
                label = "Найдено полостей" if runtime.operation == "check" else "Сохранено полостей"
                _metric(box, label, runtime.cavity_count)
            _metric(box, "Дыры", runtime.boundary_loops)
            if runtime.back_contours:
                _metric(box, "Тыл закрыт · контуров", runtime.back_contours)
            _metric(box, "Пересечения", f"{runtime.intersections:,}")
            if runtime.folded_patches:
                _metric(box, "Складки", runtime.folded_patches)
            _metric(box, "Вычисления", runtime.backend)
            if runtime.warning_count:
                _metric(box, "Предупреждения", runtime.warning_count)
        if runtime.voxel_retry_available and not runtime.retry_available:
            for line in textwrap.wrap(runtime.message, width=max(12, int((width - 30) / 7))):
                box.label(text=line)
        elif runtime.message and (runtime.stage.startswith("Ошибка") or runtime.retry_available):
            if runtime.stage == "Ошибка" and runtime.operation == "repair":
                for line in textwrap.wrap(runtime.message.split(". ")[0][:110], width=max(12, int((width - 30) / 7))):
                    box.label(text=line)
            box.operator("mesh_repair.details", icon="INFO")
        if not runtime.busy and _pending_result():
            box.label(text=_LAST_REPAIR["result_name"], icon="MESH_DATA")
            if "review_peak" in _LAST_REPAIR:
                _metric(box, "Задано, мм", f"{_LAST_REPAIR['quality_mm']:.5g}")
                measured = _LAST_REPAIR["review_peak"]
                _metric(box, "Измерено, мм", "Нет данных" if measured is None else f"{measured:.5g}")
                regions = [p for p in _LAST_REPAIR.get("regions", ()) if "point_mm" in p and "distance_mm" in p]
                if regions:
                    peak = max(regions, key=lambda p: p["distance_mm"])
                    for axis, value in zip("XYZ", peak["point_mm"]):
                        _metric(box, axis + ", мм", f"{value:.6g}")
                box.operator("mesh_repair.retry_import", text="Принять вариант", icon="ADD")
            else:
                box.operator("mesh_repair.retry_import", icon="ADD")
            box.operator("mesh_repair.save_result", icon="EXPORT")
        if not runtime.busy and (runtime.operation == "check" or runtime.voxel_retry_available):
            _draw_advice(box, context, width)
        column = layout.column()
        column.enabled = not runtime.busy
        column.prop(settings, "quality_mm")
        plane = None if runtime.busy else _plane_offer(context)
        if plane:
            option = column.box()
            normal = plane["normal"]
            axis = max(range(3), key=lambda i: abs(normal[i]))
            side = ("+" if normal[axis] > 0 else "−") + "XYZ"[axis]
            option.label(text="Рельеф со стороны " + side)
            for line in textwrap.wrap("Поднутрения и скрытые углубления рельефа заполнятся.", width=max(12, int((width-30)/7))):
                option.label(text=line)
            minimum = plane["minimum_quality_mm"]
            if settings.quality_mm + 1e-8 < minimum:
                _metric(option, "Допуск от", f"{minimum:g} мм".replace(".", ","))
            action = option.row()
            action.enabled = settings.quality_mm + 1e-8 >= minimum
            action.operator("mesh_repair.close_plane", icon="MESH_PLANE")
        row = column.row()
        row.scale_y = 1.7
        row.operator("mesh_repair.repair_selected", icon="MOD_REMESH")
        if runtime.retry_available or runtime.voxel_retry_available:
            label = "Повтор без острых рёбер" if runtime.retry_available else "Запустить воксельный ремонт"
            retry = column.operator("mesh_repair.repair_selected", text=label, icon="FILE_REFRESH")
            retry.force_no_sharp = runtime.retry_available
            retry.request_voxels = runtime.voxel_retry_available
        target = _map_target(context)
        if target is not None:
            column.operator("mesh_repair.view_deviation", text="Скрыть отклонения" if heatmap.active(target)
                            else "Посмотреть отклонения", icon="SHADING_RENDERED")
        if heatmap.active(target) and target is not None:
            legend = layout.box()
            quality = target.get("mesh_repair_map_quality_mm", .02)
            legend.label(text="Результат → исходник")
            _metric(legend, "Синий", "0 мм")
            _metric(legend, "Зелёный", f"{quality:g} мм")
            _metric(legend, "Красный ≥", f"{2 * quality:g} мм")
            _metric(legend, "Максимум", f"{target.get('mesh_repair_map_max_mm', 0):.4g} мм")
        layout.prop(settings, "show_advanced", text="Расширенные настройки",
                    icon="TRIA_DOWN" if settings.show_advanced else "TRIA_RIGHT", emboss=False)
        if settings.show_advanced:
            advanced = layout.box().column()
            advanced.enabled = not runtime.busy
            advanced.label(text="Разрешение производства")
            advanced.prop(settings, "production_resolution_mm", text="мм")
            advanced.prop(settings, "extend_relief_base")
            advanced.prop(settings, "restore_sharp_edges")
            advanced.prop(settings, "collapse_coplanar")
            if settings.collapse_coplanar:
                advanced.prop(settings, "coplanar_angle_deg")
            advanced.prop(settings, "simplify_curved")
            advanced.prop(settings, "strict_tolerance")
            advanced.prop(settings, "weld_close_vertices")
            advanced.prop(settings, "preserve_cavities")
            advanced.prop(settings, "remove_small_shells")
            advanced.prop(settings, "disable_cuda")
            advanced.prop(settings, "local_voxel_patch")
            advanced.prop(settings, "offer_voxels")
            advanced.prop(settings, "hide_sources")
            advanced.label(text="Временная папка")
            advanced.prop(settings, "temp_directory", text="")
            if not _pending_result() and MESH_REPAIR_OT_save_result.poll(context):
                advanced.operator("mesh_repair.save_result", icon="EXPORT")
            if runtime.report_text:
                advanced.separator()
                advanced.label(text="Отчёт", icon="TEXT")
                advanced.operator("mesh_repair.save_report", text="Сохранить JSON", icon="EXPORT")


_CLASSES = (
    MeshRepairSettings,
    MeshRepairRuntime,
    MESH_REPAIR_OT_repair_selected,
    MESH_REPAIR_OT_close_plane,
    MESH_REPAIR_OT_check_selected,
    MESH_REPAIR_OT_apply_tolerance,
    MESH_REPAIR_OT_choose_limit,
    MESH_REPAIR_OT_stop,
    MESH_REPAIR_OT_save_report,
    MESH_REPAIR_OT_retry_import,
    MESH_REPAIR_OT_save_result,
    MESH_REPAIR_OT_view_deviation,
    MESH_REPAIR_OT_details,
    MESHREPAIR_PT_panel,
)


def register():
    for cls in _CLASSES:
        bpy.utils.register_class(cls)
    bpy.app.handlers.depsgraph_update_post.append(_geometry_updated)
    bpy.app.handlers.load_post.append(_forget_advice)
    bpy.app.handlers.load_post.append(_forget_result)
    bpy.app.handlers.undo_post.append(_forget_advice)
    bpy.types.Scene.mesh_repair_settings = PointerProperty(type=MeshRepairSettings)
    bpy.types.WindowManager.mesh_repair_runtime = PointerProperty(type=MeshRepairRuntime)


def unregister():
    global _ACTIVE
    bpy.app.handlers.depsgraph_update_post.remove(_geometry_updated)
    bpy.app.handlers.load_post.remove(_forget_advice)
    bpy.app.handlers.load_post.remove(_forget_result)
    bpy.app.handlers.undo_post.remove(_forget_advice)
    _forget_advice()
    heatmap.hide()
    _forget_result()
    if _ACTIVE is not None:
        try:
            _ACTIVE["process"].terminate()
            _ACTIVE["log_stream"].close()
            shutil.rmtree(_ACTIVE["directory"], ignore_errors=True)
        except Exception:
            pass
        _ACTIVE = None
    if hasattr(bpy.types.WindowManager, "mesh_repair_runtime"):
        del bpy.types.WindowManager.mesh_repair_runtime
    if hasattr(bpy.types.Scene, "mesh_repair_settings"):
        del bpy.types.Scene.mesh_repair_settings
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)
