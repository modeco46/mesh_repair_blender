"""Exercise panel layout and modal completion in Blender without a GUI event loop."""
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import bpy


class ContextProxy:
    def __init__(self):
        self.window_manager = WindowManagerProxy()

    def __getattr__(self, name):
        return getattr(bpy.context, name)


class WindowManagerProxy:
    def modal_handler_add(self, operator):
        pass  # Background Blender has no UI event loop; TIMER is delivered below.

    def __getattr__(self, name):
        return getattr(bpy.context.window_manager, name)


class Layout:
    def __init__(self, events):
        self.events = events

    def __getattr__(self, name):
        def record(*args, **kwargs):
            self.events.append((name, args, kwargs))
            return Layout(self.events)
        return record


def check_crossed_tube(addon, context, operator):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from crossing_fixture import crossed_tube

    bpy.ops.object.select_all(action="DESELECT")
    vertices, faces = crossed_tube()
    mesh = bpy.data.meshes.new("tube")
    mesh.from_pydata(vertices.tolist(), [], faces.tolist())
    source = bpy.data.objects.new("tube", mesh)
    context.collection.objects.link(source)
    source.select_set(True)
    context.view_layer.objects.active = source
    context.view_layer.update()
    settings = context.scene.mesh_repair_settings
    settings.quality_mm = .02
    for operation in ("check", "repair"):
        assert addon._begin(context, operation, operator) == {"RUNNING_MODAL"}
        job = addon._ACTIVE
        assert job["process"].wait(timeout=60) == 0
        modal = addon._MeshRepairModal()
        modal._mesh_repair_job_id = job["id"]
        assert modal.modal(context, SimpleNamespace(type="TIMER")) == {"FINISHED"}
        runtime = context.window_manager.mesh_repair_runtime
        assert runtime.stage == "Готово" and not runtime.voxel_retry_available, runtime.message
        report = json.loads(bpy.data.texts[runtime.report_text].as_string())
        if operation == "check":
            assert not job["directory"].exists() and not source.hide_get()
            hint = report["tolerance_advice"]
            assert hint["surface_trial"]["status"] == "verified", hint
            assert abs(settings.quality_mm-.02) < 1e-7 and hint["use_on_repair"] < .02
            events = []
            addon.MESHREPAIR_PT_panel.draw(SimpleNamespace(layout=Layout(events)), context)
            assert "Проверен ремонт" in [kw.get("text") for op, _, kw in events if op == "label"]
        else:
            assert report["reused_checked_surface"] and "voxel_passes" not in report
            assert report["source_deviation"]["max_deviation_mm"] <= hint["use_on_repair"] == report["settings"]["quality_mm"]
            assert report["after"]["self_intersecting_faces"] == report["after"]["boundary_loops"] == 0
            assert source.hide_get() and len(runtime.result_object.data.polygons) == report["after"]["triangles"]
            print("CHECKED_REPAIR_OK", settings.quality_mm, report["after"]["triangles"])


def check_review(addon, context, operator, *, unknown=False):
    bpy.ops.mesh.primitive_cube_add(size=1.)
    original = context.active_object
    runtime = context.window_manager.mesh_repair_runtime
    assert addon._begin(context, "repair", operator) == {"RUNNING_MODAL"}
    job = addon._ACTIVE
    assert job["process"].wait(timeout=60) == 0
    path = Path(json.loads(job["result_file"].read_text(encoding="utf-8"))["report"])
    report = json.loads(path.read_text(encoding="utf-8"))
    report.update(requires_confirmation=True, verdict=dict(level="OVER", max_mm=.055),
                  regions=[dict(point_mm=[0., 0., .5], distance_mm=.055)])
    if unknown:
        report.update(verdict=dict(level="UNKNOWN", max_mm=None), regions=[])
    path.write_text(json.dumps(report), encoding="utf-8")
    objects = len(bpy.data.objects)
    addon._finish_job(context, job)
    assert runtime.stage == ("Допуск не проверен" if unknown else "Превышен допуск") and addon._pending_result()
    assert len(bpy.data.objects) == objects and not original.hide_get()
    events = []
    addon.MESHREPAIR_PT_panel.draw(SimpleNamespace(layout=Layout(events)), context)
    assert any(kw.get("text") == "Принять вариант" for _, _, kw in events)
    assert not bpy.ops.mesh_repair.add_to_scene.poll()
    assert bpy.ops.mesh_repair.export_stl(filepath=str(job["directory"]/"candidate.stl")) == {"FINISHED"}
    assert addon._pending_result() and len(bpy.data.objects) == objects
    assert bpy.ops.mesh_repair.accept_result() == {"FINISHED"}
    assert runtime.result_object is not None and not original.hide_get()
    assert json.loads(bpy.data.texts[runtime.report_text].as_string())["confirmed_by_user"]
    if unknown:
        return
    from mesh_repair_blender import heatmap
    import numpy as np
    obj = runtime.result_object
    heatmap.attach(obj, np.zeros(len(obj.data.vertices)), .02, regions=report["regions"])
    assert obj["mesh_repair_map_max_mm"] == 0
    assert any(c.color[0] > .95 for c in obj.data.color_attributes[heatmap.COLOR].data)


def check_result_recovery(addon, context, operator):
    import tempfile
    from unittest.mock import patch

    bridge = sys.modules[addon.create_mesh_object.__module__]
    bpy.ops.mesh.primitive_cube_add(size=3)
    src = context.active_object
    runtime = context.window_manager.mesh_repair_runtime
    assert addon._begin(context, "repair", operator) == {"RUNNING_MODAL"}
    job = addon._ACTIVE
    assert job["process"].wait(timeout=60) == 0
    modal = addon._MeshRepairModal()
    modal._mesh_repair_job_id = job["id"]
    objects, meshes = len(bpy.data.objects), len(bpy.data.meshes)
    # Simulate a layer change just after Blender linked the object.
    place = bridge._place

    def interrupted(*args):
        place(*args)
        raise RuntimeError("simulated import error")

    with patch.object(bridge, "_place", interrupted):
        assert modal.modal(context, SimpleNamespace(type="TIMER")) == {"FINISHED"}
    assert (len(bpy.data.objects), len(bpy.data.meshes)) == (objects, meshes)
    assert runtime.stage == "Ошибка импорта" and not runtime.busy
    assert src.select_get() and not src.hide_get() and context.active_object == src
    assert job["directory"].is_dir() and addon._pending_result()
    assert json.loads(bpy.data.texts[runtime.report_text].as_string())["status"] == "import_error"
    events = []
    addon.MESHREPAIR_PT_panel.draw(SimpleNamespace(layout=Layout(events)), context)
    actions = [args[0] for name, args, _ in events if name == "operator"]
    assert "mesh_repair.add_to_scene" in actions and "mesh_repair.export_stl" in actions
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp)/"result.stl"
        src.select_set(False)
        assert bpy.ops.mesh_repair.export_stl(filepath=str(path)) == {"FINISHED"}
        assert path.stat().st_size == 84 + 50*12
        assert bpy.ops.wm.stl_import(filepath=str(path)) == {"FINISHED"}
        obj = context.active_object
        assert len(obj.data.polygons) == 12 and abs(obj.dimensions.x - 3) < 1e-5
        bpy.data.objects.remove(obj, do_unlink=True)

    # A non-selectable collection must not make the object disappear.
    layer = context.view_layer
    blocked = bpy.data.collections.new("locked")
    context.scene.collection.children.link(blocked)
    blocked.hide_select = True
    layer.update()
    layer.active_layer_collection = layer.layer_collection.children[blocked.name]
    src.select_set(True)
    with patch.object(addon.subprocess, "Popen", side_effect=AssertionError("unexpected recalculation")):
        assert bpy.ops.mesh_repair.add_to_scene() == {"FINISHED"}
    layer.update()
    result = runtime.result_object
    assert result and result.select_get() and result.visible_get() and result == context.active_object
    assert src.hide_get() and not addon._pending_result() and runtime.stage == "Готово"
    assert len(result.data.polygons) == 12 and result.name not in blocked.objects
    assert json.loads(bpy.data.texts[runtime.report_text].as_string())["status"] == "repaired"
    assert not bpy.ops.mesh_repair.add_to_scene.poll()
    bpy.data.collections.remove(blocked)
    print("CHECKED_RESULT_RECOVERY_OK")


def main():
    root = Path(os.environ.get("MESH_REPAIR_ADDON_ROOT", Path(__file__).resolve().parents[1]))
    sys.path.insert(0, str(root))
    import mesh_repair_blender
    from mesh_repair_blender import addon, heatmap

    mesh_repair_blender.register()
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    bpy.context.scene.unit_settings.scale_length = .001
    bpy.ops.mesh.primitive_cube_add(size=2)
    source = bpy.context.active_object
    settings = bpy.context.scene.mesh_repair_settings
    settings.purpose = "detail"
    assert settings.voxel_mode == "off" and settings.simplify_factor == .5
    assert not addon._settings_dict(settings, request_voxels=True)["request_voxel_fallback"]
    settings.purpose = "relief"
    assert settings.voxel_mode == "manual" and settings.simplify_factor == .75
    settings.purpose = "print"
    assert settings.simplify_factor == 1.
    source.data.materials.append(bpy.data.materials.new("Copper"))
    source.data.materials.append(bpy.data.materials.new("Silver"))
    source.data.polygons[0].material_index = 1
    source.data.uv_layers.active.data[0].uv = (.161, .253)
    source.data.color_attributes.new(name="Tint", type="FLOAT_COLOR", domain="POINT").data[0].color = (.1,.2,.3,1.)
    source.scale.x = -1.
    bpy.context.view_layer.update()
    context = ContextProxy()
    operator = SimpleNamespace(report=lambda *args: print(args))
    for operation in ("check", "repair", "heatmap"):
        assert addon._begin(context, operation, operator) == {"RUNNING_MODAL"}
        job = addon._ACTIVE
        assert job["process"].wait(timeout=60) == 0
        modal = addon._MeshRepairModal()
        modal._mesh_repair_job_id = job["id"]
        # A real Blender Event does not expose the originating timer.
        assert modal.modal(context, SimpleNamespace(type="TIMER")) == {"FINISHED"}
        runtime = context.window_manager.mesh_repair_runtime
        assert not runtime.busy and not runtime.stage.startswith("Ошибка"), runtime.message
        if operation == "check":
            settings = context.scene.mesh_repair_settings
            hint = addon._current_advice(context)
            assert hint and hint["surface_mm"] == .04, hint
            assert abs(settings.quality_mm-.02) < 1e-7 and abs(hint["use_on_repair"]-.04) < 1e-7
            events = []
            addon.MESHREPAIR_PT_panel.draw(SimpleNamespace(layout=Layout(events)), context)
            assert not any(name == "operator" and args[0] == "mesh_repair.apply_tolerance" for name, args, _ in events)
            labels = [kw.get("text", "") for op, args, kw in events if op == "label"]
            assert not {"Грани после QEM", "Порог 90 %", "Воксели / QEM"}.intersection(labels)
            assert settings.voxel_mode == "manual"
            assert addon._settings_dict(settings, request_voxels=True)["request_voxel_fallback"]
            from mesh_repair_blender.core.tolerance_curve import current_metrics
            initial = current_metrics(hint, settings.quality_mm)
            settings.quality_mm = .001
            assert addon._current_advice(context) is None
            updated = current_metrics(hint, settings.quality_mm)
            assert updated["below_useful_range"] and updated["voxel_ratio"] > initial["voxel_ratio"]
            settings.quality_mm = .02
            assert abs(settings.production_resolution_mm - .01) < 1e-7
            settings.production_resolution_mm = .025
            assert not bpy.ops.mesh_repair.apply_tolerance.poll()
            settings.production_resolution_mm = .01
            assert settings.extend_relief_base and addon._settings_dict(settings)["extend_relief_base"]
            settings.extend_relief_base = False
            assert not addon._settings_dict(settings)["extend_relief_base"]
            assert not bpy.ops.mesh_repair.apply_tolerance.poll()
            settings.extend_relief_base = True
            source.select_set(False)
            assert not bpy.ops.mesh_repair.apply_tolerance.poll()
            source.select_set(True)
            assert bpy.ops.mesh_repair.apply_tolerance() == {"FINISHED"}
            assert abs(settings.quality_mm-.04) < 1e-7 and not runtime.busy
            settings.quality_mm = .02
            settings.simplify_curved = False
            assert not bpy.ops.mesh_repair.apply_tolerance.poll()
            settings.simplify_curved = True
            # Stale voxel ETA must require a fresh repair preflight after applying a new value.
            runtime.voxel_retry_available = True
            assert not bpy.ops.mesh_repair.apply_tolerance.poll()  # A price estimate is not a repair.
            settings.quality_mm = .02
            hint.update(preflight_faces=3_400_000_000, tested_surface_mm=.024)
            runtime.voxel_retry_available = True
            events.clear()
            addon.MESHREPAIR_PT_panel.draw(SimpleNamespace(layout=Layout(events)), context)
            labels = [kw.get("text", "") for op, args, kw in events if op == "label"]
            assert "≈ 3,40 млрд" not in labels and "0,024 мм" in labels
            assert abs(settings.quality_mm-.02) < 1e-7
            assert bpy.ops.mesh_repair.apply_tolerance() == {"FINISHED"} and not runtime.voxel_retry_available
            assert abs(settings.quality_mm-.024) < 1e-7 and not runtime.busy
            settings.quality_mm = .02
            source.data.vertices[0].co.x += .125
            source.data.update()
            context.view_layer.update()
            assert not bpy.ops.mesh_repair.apply_tolerance.poll()
            source.data.vertices[0].co.x -= .125
            source.data.update()
            context.view_layer.update()
            assert bpy.ops.mesh_repair.check_selected("INVOKE_DEFAULT") == {"RUNNING_MODAL"}
            checked = addon._ACTIVE
            assert checked["process"].wait(timeout=60) == 0
            settings.quality_mm = .03  # Never overwrite an edit made while Check was running.
            modal._mesh_repair_job_id = checked["id"]
            assert modal.modal(context, SimpleNamespace(type="TIMER")) == {"FINISHED"}
            assert abs(settings.quality_mm-.03) < 1e-7
        elif operation == "repair":
            report = json.loads(bpy.data.texts[runtime.report_text].as_string())
            assert abs(report["settings"]["quality_mm"] - .03) < 1e-6
            assert not report.get("reused_checked_surface")
            assert report["attribute_transfer"]["exact"] + report["attribute_transfer"]["projected"] == 12
            assert len(runtime.result_object.material_slots) == 2
            assert sum(p.material_index for p in runtime.result_object.data.polygons) == 2
            assert "Tint" in runtime.result_object.data.color_attributes
            assert any(abs(d.uv.x-.161) < 1e-5 for d in runtime.result_object.data.uv_layers.active.data)
    result = runtime.result_object
    assert result != source and source.hide_get()
    assert not any(face.use_smooth for face in result.data.polygons)
    assert heatmap.available(result) and heatmap.active(result)
    assert abs(result.dimensions.x - 2) < 1e-5
    events = []
    addon.MESHREPAIR_PT_panel.draw(SimpleNamespace(layout=Layout(events)), context)
    properties = [args[1] for name, args, _ in events if name == "prop"]
    assert properties == ["purpose", "quality_mm", "simplify_curved", "simplify_factor", "show_advanced"], properties
    operators = [args[0] for name, args, _ in events if name == "operator"]
    assert operators[0] == "mesh_repair.check_selected"
    assert "mesh_repair.save_report" not in operators
    assert operators.index("mesh_repair.repair_selected") > 0
    context.scene.mesh_repair_settings.show_advanced = True
    events.clear()
    addon.MESHREPAIR_PT_panel.draw(SimpleNamespace(layout=Layout(events)), context)
    operators = [args[0] for name, args, _ in events if name == "operator"]
    assert operators[-1] == "mesh_repair.save_report"
    props = {args[1] for name, args, _ in events if name == "prop"}
    assert not props.intersection({"disable_cuda", "strict_tolerance", "local_voxel_patch", "offer_voxels"})
    assert {"preserve_cavities", "restore_sharp_edges", "remove_small_shells", "voxel_mode", "temp_directory"} <= props
    assert "preserve_cavities" in [args[1] for name, args, _ in events if name == "prop"]
    assert not addon._settings_dict(context.scene.mesh_repair_settings)["preserve_cavities"]
    assert not bpy.ops.mesh_repair.accept_result.poll()
    # Refuse a stale snapshot after manual geometry edits.
    result.data.vertices[0].co.x += 1
    try:
        addon._validate_map_geometry(addon._LAST_REPAIR)
    except ValueError:
        pass
    else:
        raise AssertionError("Edited geometry must not accept the old snapshot")
    check_review(addon, context, operator)
    check_review(addon, context, operator, unknown=True)
    check_result_recovery(addon, context, operator)
    previous = addon._CACHED_JOB_DIR
    check_crossed_tube(addon, context, operator)
    assert not previous.exists()
    # A genuine worker failure must replace the previous successful report.
    bpy.ops.object.select_all(action="DESELECT")
    bad_mesh = bpy.data.meshes.new("degenerate")
    bad_mesh.from_pydata([(0, 0, 0)]*3, [], [(0, 1, 2)])
    bad_object = bpy.data.objects.new("degenerate", bad_mesh)
    context.collection.objects.link(bad_object)
    bad_object.select_set(True)
    context.view_layer.objects.active = bad_object
    for missing_result in (False, True):
        old_report = runtime.report_text
        assert old_report
        assert addon._begin(context, "repair", operator) == {"RUNNING_MODAL"}
        assert runtime.report_text == ""
        job = addon._ACTIVE
        assert job["process"].wait(timeout=60) != 0
        if missing_result:
            # A native crash may not leave a structured result file at all.
            job["result_file"].unlink()
            job["log_stream"].write(b"native failure diagnostic\n")
        modal = addon._MeshRepairModal()
        modal._mesh_repair_job_id = job["id"]
        assert modal.modal(context, SimpleNamespace(type="TIMER")) == {"FINISHED"}
        assert runtime.stage == "Ошибка" and runtime.report_text != old_report
        failure = json.loads(bpy.data.texts[runtime.report_text].as_string())
        assert not bpy.ops.mesh_repair.export_stl.poll() and not bpy.ops.mesh_repair.add_to_scene.poll()
        assert failure["status"] == "error" and failure["settings"]["quality_mm"] > 0
        assert not job["directory"].exists()  # Report survives temporary-directory cleanup.
        if missing_result:
            assert "native failure diagnostic" in failure["worker_log_tail"]
        else:
            assert failure["traceback"]
    mesh_repair_blender.unregister()
    print("MESH_REPAIR_UI_SMOKE_OK")


if __name__ == "__main__":
    main()
