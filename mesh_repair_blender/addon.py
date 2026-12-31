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
from bpy.props import EnumProperty, BoolProperty, FloatProperty, IntProperty, PointerProperty, StringProperty
from bpy.types import Operator, Panel, PropertyGroup
from bpy_extras.io_utils import ExportHelper

from .bridge import create_mesh_object, write_result_stl, write_selected_stl
from . import heatmap
from .core import checked_repair
from .core.tolerance_curve import priced_advice


with Path(__file__).with_name("blender_manifest.toml").open("rb") as manifest:
    _ADDON_VERSION = tomllib.load(manifest)["version"]

_ACTIVE = None
_CACHED_JOB_DIR = None
_LAST_REPAIR = None

_SCENES = {}


def _selection_key(context):
    scene = context.scene
    settings = scene.mesh_repair_settings
    objects = sorted((o.session_uid, o.data.session_uid, tuple(v for row in o.matrix_world for v in row))
                     for o in context.selected_objects if o.type == "MESH")
    return (scene.session_uid, scene.frame_current_final, scene.unit_settings.scale_length, tuple(objects),
            settings.simplify_curved, settings.collapse_coplanar, settings.coplanar_angle_deg,
            settings.remove_small_shells, settings.weld_close_vertices,
            settings.restore_sharp_edges, settings.production_resolution_mm, settings.quality_mm,
            settings.extend_relief_base, settings.preserve_cavities, settings.voxel_mode,
            settings.purpose, settings.simplify_factor)


def _checked(context):
    current = _SCENES.get(context.scene.session_uid)
    if current and context.mode == "OBJECT" and current["key"] == _selection_key(context):
        return current
    return {}


def _current_advice(context):
    return _checked(context).get("report")


def _plane_offer(context):
    return _checked(context).get("plane")


@persistent
def _geometry_updated(scene, depsgraph):
    if not _SCENES:
        return
    changed = {u.id.original.session_uid for u in depsgraph.updates if u.is_updated_geometry}
    for uid, entry in tuple(_SCENES.items()):
        if not changed.isdisjoint(entry["watched"]):
            _SCENES.pop(uid, None)


@persistent
def _forget_advice(*unused):
    _SCENES.clear()


def _quality_changed(settings, context):
    if context and hasattr(context.window_manager, "mesh_repair_runtime"):
        runtime = _runtime(context)
        if runtime.voxel_retry_available or runtime.retry_available:
            runtime.voxel_retry_available = runtime.voxelize_capped_relief = runtime.retry_available = False
            runtime.message = ""
            _redraw(context)


def _set_purpose(settings, context):
    settings.simplify_curved = True
    settings.simplify_factor = {"print": 1., "detail": .5, "relief": .75}[settings.purpose]
    settings.voxel_mode = "off" if settings.purpose == "detail" else "manual"
    _quality_changed(settings, context)


class MeshRepairSettings(PropertyGroup):
    purpose: EnumProperty(name="Назначение", default="print", update=_set_purpose, items=(
        ("print", "Печать", "Учитывать детализацию и разрешение печати"),
        ("detail", "Деталь", "Бережное упрощение, тонкие стенки, без вокселей"),
        ("relief", "Рельеф / скан", "Учитывать детализацию рельефа и открытые контуры"),
    ))
    use_suggestion: BoolProperty(name="Допуск проверки", default=True,
        description="Применять рекомендацию только к проверенному выделению")
    simplify_factor: FloatProperty(name="Степень", default=1., min=.25, max=1., precision=2,
        description="Доля допуска для упрощения. Чем меньше, тем больше деталей сохраняется")
    voxel_mode: EnumProperty(name="Если поверхность не восстановлена", default="manual", update=_quality_changed,
        items=(("manual", "Спросить", "Оценить время и запросить подтверждение"),
               ("auto", "Воксели", "Разрешить воксельный ремонт в пределах бюджета после поверхностного"),
               ("off", "Никогда", "Использовать только поверхностные операции")))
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
    components_before: IntProperty(default=0, options={"SKIP_SAVE"})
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
        "collapse_coplanar": settings.simplify_curved and settings.collapse_coplanar,
        "coplanar_angle_deg": settings.coplanar_angle_deg,
        "simplify_curved": settings.simplify_curved,
        "purpose": settings.purpose,
        "simplify_factor": settings.simplify_factor,
        "weld_close_vertices": settings.weld_close_vertices,
        "extend_relief_base": settings.extend_relief_base,
        "restore_sharp_edges": settings.restore_sharp_edges and not force_no_sharp,
        "remove_small_shells": settings.remove_small_shells,
        "limit_shell_size": True,
        "preserve_cavities": settings.preserve_cavities,
        "local_voxel_patch": settings.voxel_mode == "auto" or (request_voxels and settings.voxel_mode == "manual"),
        "request_voxel_fallback": request_voxels and settings.voxel_mode != "off",
        "voxel_policy": settings.voxel_mode,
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
    runtime.components_before = int(before.get("components", 0) or 0)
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


def _remember_suggestion(context, job, report, state):
    # The recommendation belongs to this selection, not to every future mesh.
    # Store its exact float32 value so a checked result can be used verbatim.
    import numpy as np
    hint = _current_advice(context)
    q = _advised_quality(context, hint)
    if q is None or not .00019999 <= q <= .5 or state is not _checked(context):
        return
    value = float(np.float32(q))
    hint = priced_advice(hint, value)
    hint["use_on_repair"] = value
    state["report"] = report["tolerance_advice"] = hint
    if hint.get("surface_trial", {}).get("status") == "verified":
        state["prepared"] = checked_repair.read_result(job["core_dir"])


@persistent
def _forget_result(*unused):
    global _CACHED_JOB_DIR, _LAST_REPAIR
    if heatmap.previewing():
        heatmap.hide()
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
    job.update(verdict=report.get("verdict", {}), input_over=report.get("source_deviation", {}).get("vertices_over_quality"),
               fragments=report.get("deleted", {}).get("welded_fragments"), requires_confirmation=bool(report.get("requires_confirmation")))
    job.update(pending=True, repair_status=report["status"], report_name="", regions=report.get("regions", []))
    _CACHED_JOB_DIR = job["directory"]
    _LAST_REPAIR = job


def _place_result(context, job, runtime):
    if context.scene.session_uid != job["scene_uid"]:
        raise ValueError("Вернитесь в исходную сцену и добавьте результат.")
    heatmap.hide()
    repaired = create_mesh_object(context, job["vertices"], job["faces"],
                                  job["result_name"], job["mm_per_unit"])
    if job.get('attributes'):
        from .attributes import apply
        try:
            apply(repaired.data, job['attributes'], job['directory'])
        except Exception as exc:
            runtime.warning_count += 1
            job['attribute_error'] = str(exc)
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
    if job.get('attribute_error'):
        runtime.message += ' Не удалось перенести атрибуты. '+job['attribute_error']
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

            if job.get("preview"):
                heatmap.preview(context, _LAST_REPAIR, np.load(job["distances"], allow_pickle=False))
                runtime.progress, runtime.stage = 100, "Карта отклонений"
                return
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
            state = _SCENES.get(job["scene_uid"])
            if state and state["job_id"] == job["id"]:
                state["report"] = report.get("tolerance_advice")
                state["plane"] = report.get("plane_offer")
                if status == "ok" and job["operation"] == "check":
                    _remember_suggestion(context, job, report, state)
            if status == "ok" and job["operation"] == "repair":
                if (job.get("attributes") or {}).get("error"):
                    report.setdefault("warnings", []).append("Атрибуты пропущены. "+job["attributes"]["error"])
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
        if job["operation"] == "heatmap" and _LAST_REPAIR:
            runtime.operation = "repair"
        if job.get("timer") is not None:
            context.window_manager.event_timer_remove(job["timer"])
        if not retain_job:
            shutil.rmtree(job["directory"], ignore_errors=True)
        _ACTIVE = None
        _redraw(context)


def _begin(context, operation, operator, force_no_sharp=False, request_voxels=False, request_plane=False):
    global _ACTIVE
    if _ACTIVE is not None:
        operator.report({"WARNING"}, "MeshRepair уже выполняет задачу.")
        return {"CANCELLED"}
    if request_plane and not _plane_offer(context):
        operator.report({"WARNING"}, "Выделение или настройки изменились. Проверьте сетку заново.")
        return {"CANCELLED"}
    if operation != "heatmap" and heatmap.previewing():
        heatmap.hide()
    if operation == "check":
        _SCENES.pop(context.scene.session_uid, None)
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
            for key in ("source", "settings", "vertices", "quality_mm", "mm_per_unit", "regions"):
                job[key] = _LAST_REPAIR[key]
            if _LAST_REPAIR.get("pending"):
                job["preview"] = True
            else:
                job["result_object"] = _LAST_REPAIR["result_object"]
                _validate_map_geometry(job)
        else:
            attrs = job["attributes"] = {} if operation == "repair" else None
            export = write_selected_stl(context, job["source"], "SCENE", attributes=attrs)
            job["mm_per_unit"] = export["mm_per_blender_unit"]
            plane_offered = operation == "repair" and bool(_plane_offer(context))
            previous = _current_advice(context) if operation == "repair" else None
            prepared = _checked(context).get("prepared") if previous else None
            # Bound in-memory trial arrays even when many scenes have been checked.
            for entry in _SCENES.values():
                entry.pop("prepared", None)
            _SCENES[context.scene.session_uid] = {"key": _selection_key(context), "job_id": job["id"], "report": previous,
                       "watched": {uid for obj in context.selected_objects if obj.type == "MESH"
                                   for uid in (obj.session_uid, obj.data.session_uid)}}
            values = _settings_dict(settings, force_no_sharp, request_voxels)
            if (operation == "repair" and not (request_voxels or request_plane or force_no_sharp)
                    and settings.use_suggestion and previous and previous.get("use_on_repair")):
                job["quality_mm"] = values["quality_mm"] = previous["use_on_repair"]
            if request_plane:
                values["request_plane"] = True
            elif plane_offered:
                values["plane_already_offered"] = True
            elif previous and previous.get("origin") == "check" and previous.get("curve", {}).get("complete"):
                values["checked_advice"] = previous
                if (prepared and not request_voxels and not force_no_sharp
                        and previous["surface_trial"]["quality_mm"] == values["quality_mm"]):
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
        return advice.get("tested_surface_mm")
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


class _PlaceSnapshot:
    review = False

    @classmethod
    def poll(cls, context):
        return (_ACTIVE is None and _pending_result() and context.mode == "OBJECT"
                and context.scene.session_uid == _LAST_REPAIR["scene_uid"]
                and bool(_LAST_REPAIR.get("requires_confirmation")) == cls.review)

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
            if self.review:
                job["requires_confirmation"] = False
                report.update(requires_confirmation=False, confirmed_by_user=True)
            else:
                report["previous_import_error"] = report.pop("error", "")
            report["status"] = job["repair_status"]
            text.clear()
            text.write(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
            _update_summary(runtime, report, "repair")
        _redraw(context)
        return {"FINISHED"}


class MESH_REPAIR_OT_accept_result(_PlaceSnapshot, Operator):
    bl_idname = "mesh_repair.accept_result"
    bl_label = "Принять вариант"
    bl_description = "Добавить проверенный на пересечения вариант с указанным отклонением, сохранив исходники"
    review = True


class MESH_REPAIR_OT_add_to_scene(_PlaceSnapshot, Operator):
    bl_idname = "mesh_repair.add_to_scene"
    bl_label = "Добавить в сцену"
    bl_description = "Повторить импорт проверенной сетки без нового ремонта"


class MESH_REPAIR_OT_export_stl(Operator, ExportHelper):
    bl_idname = "mesh_repair.export_stl"
    bl_label = "Сохранить STL"
    bl_description = "Сохранить результат ремонта в миллиметрах без последующих правок в сцене"
    filename_ext = ".stl"
    filter_glob: StringProperty(default="*.stl", options={"HIDDEN"})

    @classmethod
    def poll(cls, context):
        return (_ACTIVE is None and _LAST_REPAIR is not None and context.scene.session_uid == _LAST_REPAIR["scene_uid"] and
                (_pending_result() or (_runtime(context).operation in {"repair", "heatmap"}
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
    if _pending_result():
        return None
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
        if _pending_result():
            return not bpy.app.background and MESH_REPAIR_OT_export_stl.poll(context)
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

        runtime = _runtime(context)
        content = [runtime.message]
        text = bpy.data.texts.get(runtime.report_text)
        if text:
            try:
                content.extend(json.loads(text.as_string()).get("warnings", [])[:12])
            except (ValueError, TypeError):
                pass
        for message in content:
            for line in textwrap.wrap(str(message), width=60):
                self.layout.label(text=line)

    def execute(self, context):
        return {"FINISHED"}


def _metric(layout, label, value):
    row = layout.row(align=True)
    row.label(text=label)
    row.alignment = "EXPAND"
    right = row.row()
    right.alignment = "RIGHT"
    right.label(text=str(value))


def _mm(value):
    return f"{value:.5g}".replace(".", ",") + " мм"


def _lines(box, text, width):
    for line in textwrap.wrap(text, width=max(14, int((width - 32) / 7))):
        box.label(text=line)


def _draw_advice(box, context, width):
    hint = _current_advice(context)
    if not hint:
        return
    if hint.get("reason") == "wall_floor_conflict":
        _lines(box, "Тонкая стенка требует меньшего допуска, чем задано для печати.", width)
        for key, label in (("detail", "Стенка"), ("production", "Печать")):
            q = hint.get(key + "_option_mm")
            if q:
                box.operator("mesh_repair.choose_limit", text=label + " · " + _mm(q)).geometry = key == "detail"
    elif hint.get("reason") == "repair_floor_conflict":
        _lines(box, "Пробный ремонт не уложился в допуск для сохранения деталей.", width)
    else:
        value = _advised_quality(context, hint)
        if value is not None:
            checked = hint.get("surface_trial", {}).get("status") == "verified"
            box.label(text="Проверен ремонт" if checked else "Оценка по модели")
            _metric(box, "Допуск", _mm(value))
            if not hint.get("use_on_repair"):
                box.operator("mesh_repair.apply_tolerance")
        elif hint.get("surface_trial", {}).get("status") == "rejected":
            _lines(box, "Проба не прошла проверку. Сохранён ручной допуск.", width)
        elif hint.get("stop_reason") or hint.get("status") == "unavailable":
            _lines(box, "Оценка неполная. Сохранён ручной допуск.", width)
    samples = hint.get("repair_probe", {}).get("options", ())
    for row in samples:
        _metric(box, _mm(row["q"]), f'{row["solved"]} из {row["solved"]+row["unresolved"]} мест')


def _result_state(runtime, job):
    if job and job.get("pending"):
        return "Результат не принят"
    if job:
        return "Результат готов"
    return "Расчёт не дал сетки"


def _outcome(layout, context, runtime, width, job):
    box = layout.box()
    box.label(text=_result_state(runtime, job))
    if not job:
        if runtime.retry_available:
            _lines(box, "Острые грани не восстановлены. Повторите без этой настройки.", width)
        elif runtime.voxel_retry_available:
            _lines(box, "Открытый контур." if "контура" in runtime.stage else "Поверхностный ремонт не прошёл проверку.", width)
            _lines(box, runtime.message, width)
            _draw_advice(box, context, width)
        elif _plane_offer(context):
            _lines(box, "Открытый тыл рельефа.", width)
        else:
            _lines(box, runtime.message[:190] or "Проверьте масштаб, координаты и исходный файл.", width)
        if runtime.message:
            box.operator("mesh_repair.details", icon="INFO")
        return
    verdict = job["verdict"]
    grade = verdict.get("class", "C")
    peak = verdict.get("max_mm")
    _metric(box, "Класс " + grade, {"A": "Доказано", "M": "Измерено", "B": "Локально",
                                    "C": "С оговоркой"}.get(grade, ""))
    _metric(box, "Допуск", _mm(job["quality_mm"]))
    if peak is not None:
        _metric(box, "Отклонение", _mm(peak))
    if grade == "B" and peak is not None:
        _metric(box, "Локально выше", f"{100*(peak/job['quality_mm']-1):.1f} %".replace(".", ","))
    if job.get("fragments"):
        _metric(box, "Склеено фрагментов", job["fragments"]["components"])
    if job["requires_confirmation"]:
        why = verdict.get("why")
        if why in {"volume_changed", "occupancy_changed"}:
            reason = "Объём или заполнение отличаются от исходника."
        elif peak is None:
            reason = ("Не хватило вычислительного бюджета для измерения." if why == "budget_spent"
                      else "Измерить отклонение не удалось.")
        elif peak > job["quality_mm"]:
            reason = "Превышение на " + _mm(peak-job["quality_mm"]) + "."
        else:
            reason = "Проверка формы не завершена."
        _lines(box, reason + " Проверьте сетку перед принятием.", width)
    if job.get("regions") and grade in {"B", "C"}:
        _metric(box, "Точек в отчёте", len(job["regions"]))
    if runtime.has_result:
        _metric(box, "Грани до", f"{runtime.triangles_before:,}")
        _metric(box, "Грани после", f"{runtime.triangles_after:,}")
        _metric(box, "Тела", f"{runtime.components_before} → {runtime.components}")
        _metric(box, "Дыры", runtime.boundary_loops)
        _metric(box, "Пересечения", runtime.intersections)
        _metric(box, "Вычисления", runtime.backend)
    if job.get("pending"):
        if job["requires_confirmation"]:
            box.operator("mesh_repair.accept_result", text="Принять вариант", icon="ADD")
        else:
            _lines(box, "Импорт не завершён. Сетка сохранена.", width)
            box.operator("mesh_repair.add_to_scene", icon="ADD")
            box.operator("mesh_repair.details", icon="INFO")
    if MESH_REPAIR_OT_view_deviation.poll(context):
        box.operator("mesh_repair.view_deviation", text="Скрыть карту" if heatmap.active(_map_target(context))
                     else "Карта отклонений", icon="SHADING_RENDERED")
    box.operator("mesh_repair.export_stl", icon="EXPORT")
    if runtime.warning_count:
        _metric(box, "Предупреждения", runtime.warning_count)
        box.operator("mesh_repair.details", icon="INFO")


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
        layout.operator_context = "INVOKE_DEFAULT"
        width = getattr(context.region, "width", 220) / max(1., context.preferences.system.ui_scale)
        if runtime.busy:
            box = layout.box()
            _lines(box, runtime.stage, width)
            elapsed = int(time.monotonic() - _ACTIVE["started"]) if _ACTIVE else 0
            box.progress(factor=runtime.progress / 100, type="BAR",
                         text=f"{runtime.progress}%   {elapsed//60}:{elapsed%60:02}")
            box.operator("mesh_repair.stop", icon="CANCEL")
            return

        layout.prop(settings, "purpose", text="" if width < 260 else "Назначение", expand=width >= 340)
        hint = _current_advice(context)
        suggested = (hint or {}).get("use_on_repair")
        proposed = suggested if settings.use_suggestion else None
        if suggested:
            layout.prop(settings, "use_suggestion", text="По проверке · " + _mm(suggested))
        q = proposed or settings.quality_mm
        layout.prop(settings, "quality_mm", text="Вручную, мм" if proposed else "Допуск, мм")
        row = layout.row(align=True)
        row.prop(settings, "simplify_curved", text="Упрощать")
        if settings.simplify_curved:
            row.prop(settings, "simplify_factor", text="")
            _metric(layout, "Цель", _mm(.95*q*settings.simplify_factor))
        layout.operator("mesh_repair.check_selected", icon="VIEWZOOM")
        if runtime.operation == "check" and _checked(context):
            box = layout.box()
            if runtime.has_result:
                _metric(box, "Грани", f"{runtime.triangles_before:,}")
                _metric(box, "Тела", runtime.components)
                _metric(box, "Дыры", runtime.boundary_loops)
                _metric(box, "Пересечения", runtime.intersections)
                _draw_advice(box, context, width)
            elif runtime.message:
                _lines(box, runtime.message[:190], width)
        button = layout.row()
        button.scale_y = 1.55
        retry = runtime.retry_available and bool(_checked(context))
        text = "Без острых граней" if retry else "Исправить выбранное"
        button.operator("mesh_repair.repair_selected", text=text, icon="MOD_TRIANGULATE").force_no_sharp = retry
        if _plane_offer(context):
            normal = _plane_offer(context).get("normal")
            if normal:
                axis = max(range(3), key=lambda i: abs(normal[i]))
                _metric(layout, "Лицевая сторона", ("+" if normal[axis] > 0 else "−") + "XYZ"[axis])
            _lines(layout, "Закрытие плоскостью заполнит скрытые углубления.", width)
            layout.operator("mesh_repair.close_plane", icon="MESH_PLANE")
        job = _LAST_REPAIR if MESH_REPAIR_OT_export_stl.poll(context) else None
        if job or (runtime.operation == "repair" and runtime.report_text and _checked(context)):
            _outcome(layout, context, runtime, width, job)
        if runtime.voxel_retry_available and settings.voxel_mode != "off" and _checked(context):
            layout.operator("mesh_repair.repair_selected", text="Запустить воксели").request_voxels = True
        layout.prop(settings, "show_advanced", text="Дополнительно",
                    icon="TRIA_DOWN" if settings.show_advanced else "TRIA_RIGHT", emboss=False)
        if settings.show_advanced:
            advanced = layout.box()
            advanced.prop(settings, "preserve_cavities", text="Сохранять полости")
            advanced.prop(settings, "restore_sharp_edges", text="Сохранять острые грани")
            advanced.prop(settings, "remove_small_shells", text="Удалять мусор < " + _mm(2*q))
            _lines(advanced, "Если ремонт поверхности не удался", width)
            advanced.prop(settings, "voxel_mode", text="")
            advanced.label(text="Временная папка")
            advanced.prop(settings, "temp_directory", text="")
            if runtime.report_text:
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
    MESH_REPAIR_OT_add_to_scene,
    MESH_REPAIR_OT_accept_result,
    MESH_REPAIR_OT_export_stl,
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
