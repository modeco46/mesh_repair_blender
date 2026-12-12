import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np
import pytest
from meshlib import mrmeshpy as mm, mrmeshnumpy as mn

from mesh_repair_blender.core import advice, tolerance_curve as tc
from mesh_repair_blender.core.engine import Settings
from mesh_repair_blender.core.inspection import basic_info, inspect_mesh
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
    assert (wall["reason"], wall["surface_mm"], wall["voxel_mm"]) == ("wall", 0.015, 0.015)
    assert gap["body_count"] == 2 and gap["reason"] == "gap"
    assert gap["surface_mm"] == gap["voxel_mm"] == 0.004


def test_sharp_cube_is_not_a_micro_fillet_and_hint_is_independent_of_current_setting(tmp_path):
    mesh = mm.makeCube(mm.Vector3f(2, 2, 2), mm.Vector3f())
    assert inspect(tmp_path, mesh, quality_mm=0.001)["surface_mm"] == 0.04
    assert inspect(tmp_path, mesh, quality_mm=0.5)["surface_mm"] == 0.04


def test_unresolvable_thickness_has_no_actionable_hint(tmp_path):
    mesh = mm.makeCube(mm.Vector3f(4, 4, 0.002), mm.Vector3f())
    hint = inspect(tmp_path, mesh)
    assert hint["reason"] == "wall_floor_conflict" and hint["surface_mm"] is None
    assert hint["voxel_mm"] is None and hint["detail_limit_mm"] == pytest.approx(0.002 / 6)
    assert hint["current"]["voxel_ratio"] > 100 and hint["cost_target_exceeds_detail"]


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


def test_retention_interpolates_only_between_measured_values():
    points = [[0.001, 0.8], [0.004, 0.2]]
    assert tc.threshold(points, 0.90) == {"bound": "below", "mm": 0.001}
    assert tc.threshold(points, 0.20) == {"bound": "measured", "mm": 0.004}
    assert tc.threshold(points, 0.50)["mm"] == pytest.approx(0.002)
    assert tc.threshold(points, 0.10) == {"bound": "above", "mm": 0.004}
    assert tc.retained_fraction(points, 0.002) == pytest.approx(0.5)
    assert tc.retained_fraction(points, 0.005) is None
    assert tc.threshold([], 0.50) == {"bound": "unknown", "mm": None}
    curve = dict(
        points=points,
        source_area_mm2=5,
        source_faces=1000,
        dimensions_mm=[1, 1, 1],
        q90={"bound": "interpolated", "mm": 0.006},
    )
    hint = dict(curve=curve, surface_mm=0.007, physical_floor_mm=0.002)
    assert tc.current_metrics(hint, 0.003)["below_useful_range"]
    assert not tc.current_metrics(hint, 0.004)["below_useful_range"]


def test_cost_target_recalculates_retention_and_separates_unsafe_steps():
    # At .002 the source shrinks tenfold. Reusing the .001 denominator
    # would underestimate the first affordable step by a factor of three.
    curve = dict(
        points=[[0.001, 1.0], [0.002, 0.1], [0.5, 0.1]],
        source_faces=1000,
        dimensions_mm=[1, 2, 3],
        source_area_mm2=0.18,
        q90={"bound": "interpolated", "mm": 0.0011},
    )
    start, finer = tc.cost_at(curve, 0.002), tc.cost_at(curve, 0.001)
    assert start["estimated_voxel_faces"] * 4 == finer["estimated_voxel_faces"]
    assert finer["bbox_cells"] == 1002 * 2002 * 3002
    assert start["voxel_ratio"] > finer["voxel_ratio"] > 100
    hint = dict(
        status="recommended", surface_mm=0.003, physical_floor_mm=0.001, curve=curve, voxel_detail_limit_mm=0.004
    )
    priced = tc.priced_advice(hint, 0.001)
    assert priced["cost_target_mm"] == 0.006 and priced["cost_target_exceeds_detail"]
    assert priced["voxel_mm"] <= 0.004
    assert tc.cost_at(curve, priced["cost_target_mm"])["voxel_ratio"] == 100
    unsafe = tc.priced_advice(priced, 0.001, preflight=dict(estimated_surface_faces=360000, grid_cells=8), grid=[2] * 3)
    assert unsafe["cost_target_exceeds_detail"] and unsafe["voxel_mm"] is None
    hint["voxel_detail_limit_mm"] = 0.02
    priced = tc.priced_advice(hint, 0.001)
    assert priced["voxel_mm"] == 0.006
    preflight = dict(estimated_surface_faces=1_440_000, grid_cells=500)
    prepared = tc.priced_advice(priced, 0.001, preflight=preflight, grid=[10, 10, 5])
    assert prepared["voxel_mm"] == 0.012 and prepared["current"]["bbox_cells"] == 500
    assert tc.current_metrics(prepared, 0.002)["voxel_ratio"] == start["voxel_ratio"]
    assert tc.priced_advice(prepared, 0.001) == priced
    assert tc.current_metrics(dict(hint, curve=dict(curve, points=[])), 0.001)["voxel_ratio_lower_bound"] == 360


def test_retention_matches_fresh_qem_and_spatial_sample_preserves_source():
    mesh = mm.makeUVSphere(1, 180, 160)
    info = dict(basic_info(mesh, mm), area_mm2=mesh.area())
    original = mn.getNumpyFaces(mesh.topology).copy()
    timer = advice._TrialProgress(time.monotonic() + 30)
    full = tc.measure(mesh, mm, info, timer)
    subset = tc.measure(mesh, mm, info, timer, whole_mesh_limit=50000)
    assert full["scope"] == "source" and full["complete"] and subset["complete"]
    assert subset["scope"] == "spatial_sample" and subset["counted_faces"] < subset["trial_faces"] < len(original)
    assert len(full["points"]) >= 13
    for q in (0.002, 0.005, 0.02):
        independent = mm.Mesh(mesh)
        opts = mm.DecimateSettings()
        opts.maxError = q * full["error_scale"]
        opts.angleWeightedDistToPlane = True
        opts.stabilizer = 1e-6
        opts.maxAngleChange = -1
        opts.tinyEdgeLength = 0
        opts.touchBdVerts = False
        mm.decimateMesh(independent, opts)
        ratio = independent.topology.numValidFaces() / len(original)
        assert tc.retained_fraction(full["points"], q) == pytest.approx(ratio, abs=0.015)
        assert tc.retained_fraction(subset["points"], q) == pytest.approx(ratio, abs=0.05)
    assert np.array_equal(mn.getNumpyFaces(mesh.topology), original)


def test_manufacturing_and_world_coordinate_floors(tmp_path):
    sphere = mm.makeUVSphere(1, 48, 48)
    fine = inspect(tmp_path, sphere, quality_mm=0.001, production_resolution_mm=0)
    assert fine["surface_mm"] == round(fine["curve"]["q50"]["mm"] / 2, 3)
    process = inspect(tmp_path, sphere, quality_mm=0.001, production_resolution_mm=float(np.float32(0.025)))
    assert process["surface_mm"] == 0.005 and process["current"]["below_useful_range"]
    assert not tc.current_metrics(process, 0.005)["below_useful_range"]
    sphere.transform(mm.AffineXf3f.translation(mm.Vector3f(8192, 0, 0)))
    distant = inspect(tmp_path, sphere, production_resolution_mm=0)
    assert distant["numeric_floor_mm"] == 8 * np.spacing(np.float32(8192))
    assert distant["surface_mm"] >= distant["numeric_floor_mm"]
    for invalid in (-1, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            Settings(production_resolution_mm=invalid).validate()


def test_single_sub_resolution_profile_does_not_veto_the_model(tmp_path):
    hint = inspect(tmp_path, groove(0.0006))
    assert hint["status"] == "recommended" and hint["surface_mm"] >= 0.002
    assert hint["sub_resolution_profiles"] > 0


def test_open_torn_mesh_keeps_curve_even_if_trial_topology_changes(tmp_path, monkeypatch):
    sphere = mm.makeUVSphere(1, 72, 80)
    faces = mn.getNumpyFaces(sphere.topology)
    sphere.topology.deleteFaces(mn.faceBitSetFromBools(np.arange(len(faces)) % 43 == 0))
    pair = mn.meshFromFacesVerts(
        np.array([[0, 1, 2], [2, 1, 3]], dtype=np.int32),
        np.array([[2, 0, 0], [2, 0.001, 0], [2, 0, 0.001], [2, 0.001, 0.001]], dtype=np.float32),
    )
    sphere.addMesh(pair)
    # Force the same local failure on every crop. The independent curve still exists.
    monkeypatch.setattr(advice, "propose_reduction", lambda *a, **kw: (mm.makeCube(), []))
    hint = inspect(tmp_path, sphere)
    assert hint["body_count"] > hint["sampled_bodies"] >= 1
    assert hint["curve"]["source_faces"] == sphere.topology.numValidFaces()
    assert hint["curve"]["complete"] and hint["surface_mm"] >= 0.002
    assert hint["confidence"] == "limited" and hint["trials"][0]["reason"] == "patch_topology"


def test_local_failure_cannot_erase_qem_or_offer_a_failed_step(tmp_path, monkeypatch):
    def unavailable(*args):
        raise RuntimeError("bad local crop")

    monkeypatch.setattr(advice, "_detail_evidence", unavailable)
    hint = inspect(tmp_path, mm.makeCube())
    assert hint["status"] == "estimate_only" and hint["curve"]["complete"]
    assert hint["surface_mm"] and hint["stop_reason"] == "measurement"
    monkeypatch.undo()
    monkeypatch.setattr(advice, "_trial", lambda *args: dict(passed=False, reason="feature_loss"))
    hint = inspect(tmp_path, mm.makeCube())
    assert hint["surface_mm"] is None and hint["voxel_mm"] is None and hint["curve"]["complete"]
    assert hint["reason"] == "measured_detail_conflict"
