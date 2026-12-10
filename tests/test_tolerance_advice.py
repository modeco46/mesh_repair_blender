import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np
import pytest
from meshlib import mrmeshpy as mm, mrmeshnumpy as mn

from mesh_repair_blender.core import advice
from mesh_repair_blender.core.engine import Settings
from mesh_repair_blender.core.inspection import inspect_mesh
from mesh_repair_blender.worker import _supervise_check


def groove(depth, refine=1):
    """One open engraved plate. Retriangulation keeps exactly the same profile."""
    x = np.array([-4.0, -0.24, -0.12, 0.12, 0.24, 4.0])
    heights = np.array([1.0, 1.0, 1 - depth, 1 - depth, 1.0, 1.0])
    grid = np.r_[
        np.concatenate([np.linspace(left, right, refine, endpoint=False) for left, right in zip(x[:-1], x[1:])]), x[-1]
    ]
    xx, yy = np.meshgrid(grid, np.linspace(-2, 2, 5 * refine))
    vertices = np.stack((xx, yy, np.interp(xx, x, heights)), axis=-1).reshape(-1, 3)
    a = np.arange(xx.size).reshape(xx.shape)[:-1, :-1].ravel()
    b, c, d = a + 1, a + 1 + len(grid), a + len(grid)
    faces = np.vstack((np.column_stack((a, b, c)), np.column_stack((a, c, d))))
    return mn.meshFromFacesVerts(faces.astype(np.int32), vertices.astype(np.float32))


def inspect(tmp_path, mesh, **settings):
    path = tmp_path / "model.stl"
    mm.saveMesh(mesh, path)
    original = path.read_bytes()
    opts = Settings(collapse_coplanar=True, simplify_curved=True, disable_cuda=True, **settings)
    result = inspect_mesh(path, settings=opts)
    assert result["checked"] and path.read_bytes() == original
    value = result["tolerance_advice"]
    assert json.loads(json.dumps(value, allow_nan=False)) == value
    return value


def test_engraving_changes_with_depth_not_coplanar_density(tmp_path):
    shallow, deep, subdivided = (inspect(tmp_path, groove(d, n)) for d, n in ((0.04, 1), (0.08, 1), (0.04, 4)))
    assert all(x["reason"] == "relief" for x in (shallow, deep, subdivided)), (shallow, deep, subdivided)
    assert 1.5 <= deep["surface_mm"] / shallow["surface_mm"] <= 2.5
    assert subdivided["surface_mm"] == shallow["surface_mm"]
    assert shallow["limiting"]["size_mm"] == pytest.approx(0.04, rel=0.02)
    assert all(x["status"] == "recommended" and x["trials"][-1]["passed"] for x in (shallow, deep, subdivided))


def test_thin_wall_and_gap_on_two_separate_bodies(tmp_path):
    plate = mm.makeCube(mm.Vector3f(4, 4, 0.09), mm.Vector3f())
    wall = inspect(tmp_path, plate)
    plate.addMesh(mm.makeCube(mm.Vector3f(4, 4, 0.09), mm.Vector3f(0, 0, 0.114)))
    gap = inspect(tmp_path, plate)
    assert (wall["reason"], wall["surface_mm"], wall["voxel_mm"]) == ("wall", 0.03, 0.015)
    assert gap["body_count"] == 2 and gap["reason"] == "gap"
    assert gap["surface_mm"] == 0.008 and gap["voxel_mm"] == 0.004


def test_sharp_cube_is_not_a_micro_fillet_and_hint_is_independent_of_current_setting(tmp_path):
    mesh = mm.makeCube(mm.Vector3f(2, 2, 2), mm.Vector3f())
    assert inspect(tmp_path, mesh, quality_mm=0.001)["surface_mm"] == 0.04
    assert inspect(tmp_path, mesh, quality_mm=0.5)["surface_mm"] == 0.04


def test_unresolvable_thickness_has_no_actionable_hint(tmp_path):
    mesh = mm.makeCube(mm.Vector3f(4, 4, 0.002), mm.Vector3f())
    hint = inspect(tmp_path, mesh)
    assert hint["reason"] == "below_minimum" and hint["surface_mm"] is None


def test_flat_stl_keeps_normal_inspection(tmp_path):
    plate = groove(0.0)
    hint = inspect(tmp_path, plate)
    assert hint["reason"] == "flat" and hint["surface_mm"] is None


@pytest.mark.parametrize("crash", [False, True])
def test_blocked_or_crashed_native_measurement_preserves_completed_check(tmp_path, crash):
    report = {
        "info": {"triangles": 123},
        "checked": True,
        "elapsed_seconds": 11.0,
        "tolerance_advice": advice.fallback(),
    }
    args = SimpleNamespace(
        job_dir=tmp_path / "job", result_file=tmp_path / "result.json", progress_file=tmp_path / "events"
    )
    args.job_dir.mkdir()
    (args.job_dir / "inspection.json").write_text(json.dumps(report))
    marker = args.job_dir / "advice-start.json"
    # The timestamp is written by the worker, after ordinary diagnosis.
    child = (
        "import json,os,sys,time; from pathlib import Path; "
        'p=Path(sys.argv[1]); a=p.with_suffix(".part"); '
        "a.write_text(json.dumps(dict(start=time.monotonic(),budget=.20))); a.replace(p); "
        + ("os._exit(17)" if crash else "time.sleep(15)")
    )
    start = time.monotonic()
    assert _supervise_check([sys.executable, "-c", child, str(marker)], args) == 0
    assert time.monotonic() - start < 4
    result = json.loads(args.result_file.read_text())
    saved = json.loads(Path(result["report"]).read_text(encoding="utf-8"))
    assert result["status"] == "ok" and saved["info"] == report["info"] and saved["checked"]
    hint = saved["tolerance_advice"]
    assert hint["reason"] == ("measurement" if crash else "time_budget") and hint["surface_mm"] is None


def test_small_round_opening_on_a_much_larger_body(tmp_path):
    # An open-backed annulus built without voxelization. Its 0.1 mm bore
    # occupies a negligible fraction of the surface of the 20 mm plate.
    n = 32
    angle = 2 * np.pi * np.arange(n) / n
    layers = [(10.0, 0.0), (10.0, 0.8), (0.05, 0.8), (0.05, 0.0)]
    vertices = np.vstack([np.column_stack((r * np.cos(angle), r * np.sin(angle), np.full(n, z))) for r, z in layers])
    faces = []
    for level in range(3):
        a = np.arange(n) + level * n
        b = np.roll(a, -1)
        faces.extend(np.vstack((np.column_stack((a, b, b + n)), np.column_stack((a, b + n, a + n)))))
    mesh = mn.meshFromFacesVerts(np.array(faces, dtype=np.int32), vertices.astype(np.float32))
    hint = inspect(tmp_path, mesh)
    assert hint["status"] == "recommended" and hint["surface_mm"] <= 0.012
    assert hint["voxel_mm"] <= 0.0167


def test_timeout_keeps_an_already_tested_value(tmp_path):
    args = SimpleNamespace(
        job_dir=tmp_path / "job", result_file=tmp_path / "result.json", progress_file=tmp_path / "events"
    )
    args.job_dir.mkdir()
    report = {"checked": True, "elapsed_seconds": 0.3, "tolerance_advice": advice.fallback()}
    (args.job_dir / "inspection.json").write_text(json.dumps(report))
    script = """import json, sys, time
from pathlib import Path
job = Path(sys.argv[1])
def write(name, data):
    temp = job / 'next.part'
    temp.write_text(json.dumps(data))
    temp.replace(job / name)
write('advice-start.json', dict(start=time.monotonic(), budget=.25))
write('advice-best.json', dict(status='recommended', surface_mm=.004, voxel_mm=.003))
time.sleep(15)
"""
    assert _supervise_check([sys.executable, "-c", script, str(args.job_dir)], args) == 0
    saved = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
    hint = saved["tolerance_advice"]
    assert hint["status"] == "recommended" and hint["surface_mm"] == 0.004 and hint["voxel_mm"] == 0.003
    assert hint["confidence"] == "limited" and hint["stop_reason"] == "time_budget"


def test_strict_setting_uses_bidirectional_bound_on_local_candidates(tmp_path, monkeypatch):
    calls = []
    native = advice.verify_surface_bound

    def checked(*args, **kwargs):
        calls.append(args[2])
        return native(*args, **kwargs)

    monkeypatch.setattr(advice, "verify_surface_bound", checked)
    hint = inspect(tmp_path, groove(0.04, 4), strict_tolerance=True)
    assert calls and hint["surface_mm"] > 0 and hint["status"] == "recommended"


def test_error_in_second_trial_keeps_first_verified_value(tmp_path, monkeypatch):
    def native_error(mesh, mm, settings, info, geometry, deadline, keep):
        keep(
            dict(
                status="recommended",
                confidence="limited",
                surface_mm=0.006,
                voxel_mm=0.004,
                trials=[dict(quality_mm=0.006, passed=True)],
            )
        )
        raise ValueError("projection failed")

    monkeypatch.setattr(advice, "recommend", native_error)
    hint = inspect(tmp_path, mm.makeCube())
    assert hint["surface_mm"] == 0.006 and hint["confidence"] == "limited" and hint["stop_reason"] == "measurement"
