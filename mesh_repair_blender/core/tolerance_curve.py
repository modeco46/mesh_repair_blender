"""QEM retention on the source and geometric cost estimates for a hypothetical voxel grid."""

import bisect
import math
import time

PROBE_MM = (
    0.0002,
    0.00032,
    0.0005,
    0.0008,
    0.00125,
    0.002,
    0.0032,
    0.005,
    0.008,
    0.0125,
    0.02,
    0.04,
    0.08,
    0.16,
    0.32,
    0.5,
)
RATIO_TARGET = 100
MIN_QUALITY = 0.001
MAX_QUALITY = 0.5


def threshold(points, fraction):
    """Keep censored thresholds as bounds. Interpolate only between actual observations."""
    if not points:
        return {"bound": "unknown", "mm": None}
    first = points[0]
    if first[1] < fraction:
        return {"bound": "below", "mm": first[0]}
    previous = first
    for q, retained in points:
        if retained == fraction:
            return {"bound": "measured", "mm": q}
        if retained < fraction:
            last_q, last_retained = previous
            t = (last_retained - fraction) / (last_retained - retained)
            return {"bound": "interpolated", "mm": last_q * (q / last_q) ** t}
        previous = q, retained
    return {"bound": "above", "mm": points[-1][0]}


def retained_fraction(points, q):
    if not points:
        return None
    i = bisect.bisect_left(points, q, key=lambda point: point[0])
    if i < len(points) and math.isclose(q, points[i][0], rel_tol=1e-6):
        return points[i][1]
    if i and math.isclose(q, points[i - 1][0], rel_tol=1e-6):
        return points[i - 1][1]
    if i == 0 or i == len(points):
        return None
    left, right = points[i - 1], points[i]
    t = math.log(q / left[0]) / math.log(right[0] / left[0])
    return left[1] + t * (right[1] - left[1])


def cost_at(curve, q, area=None):
    remaining = retained_fraction(curve["points"], q)
    count = None if remaining is None else round(curve["source_faces"] * remaining)
    if area is None:
        area = curve["source_area_mm2"]
    voxel_faces = max(1, round(2 * area / q**2))
    return {
        "quality_mm": q,
        "remaining_fraction": remaining,
        "remaining_faces": count,
        "estimated_voxel_faces": voxel_faces,
        "bbox_cells": math.prod(math.ceil(size / q) + 2 for size in curve["dimensions_mm"]),
        "voxel_ratio": voxel_faces / count if count else None,
    }


def minimum_step(physical):
    # Blender stores millimetres as float32, so .025 may be just above .025.
    return max(MIN_QUALITY, math.ceil(1000 * physical * (1 - 1e-7)) / 1000)


def maximum_step(limit):
    return min(MAX_QUALITY, math.floor(1000 * limit * (1 + 2e-6)) / 1000)


def cost_step(curve, lower, area=None):
    # N(q) also changes with q. Check the actual UI steps inside the measured range.
    for microns in range(round(1000 * minimum_step(lower)), round(1000 * MAX_QUALITY) + 1):
        candidate = microns / 1000
        ratio = cost_at(curve, candidate, area)["voxel_ratio"]
        if ratio is not None and ratio <= RATIO_TARGET:
            return candidate
    return None


def current_metrics(hint, q):
    curve = hint.get("curve")
    if not curve:
        return {}
    prepared = hint.get("prepared_grid")
    if prepared and math.isclose(q, prepared["quality_mm"], rel_tol=1e-7):
        metrics = cost_at(curve, q, prepared["area_mm2"])
        metrics.update(bbox_cells=prepared["cells"], grid=prepared["grid"])
    else:
        metrics = cost_at(curve, q)
    q90 = curve["q90"]
    # If the original never gets simpler (e.g. 12 triangles on a cube),
    # there is no measured transition from which to infer a useful step.
    below_q90 = q90["bound"] in ("measured", "interpolated") and q < q90["mm"] / 1.5
    # A verified detail can justify a step finer than the density heuristic.
    recommended = hint.get("surface_mm")
    metrics["below_q90_range"] = below_q90
    metrics["below_useful_range"] = q < hint["physical_floor_mm"] * (1 - 1e-7) or (
        below_q90 and (recommended is None or q < recommended * (1 - 1e-7))
    )
    if metrics["voxel_ratio"] is None:
        metrics["voxel_ratio_lower_bound"] = metrics["estimated_voxel_faces"] / curve["source_faces"]
    return metrics


def priced_advice(hint, q, *, preflight=None, grid=None):
    """Keep the <100x cost target separate from any step supported by measured geometry."""
    result = dict(hint)
    result.pop("prepared_grid", None)
    # These values describe only the last attempted repair, never a later selection.
    result.pop("tested_surface_mm", None)
    result.pop("preflight_faces", None)
    area = None
    if preflight and grid:
        area = preflight["estimated_surface_faces"] * 0.5 * q**2
        result["prepared_grid"] = dict(quality_mm=q, area_mm2=area, cells=preflight["grid_cells"], grid=list(grid))
    result["current"] = current_metrics(result, q)
    ratio = result["current"]["voxel_ratio"]
    expensive = ratio is not None and ratio > RATIO_TARGET
    minimum = minimum_step(result["physical_floor_mm"])
    target = cost_step(result["curve"], max(minimum, q), area) if expensive else None
    result["cost_target_mm"] = target
    limit = result.get("voxel_detail_limit_mm")
    maximum = maximum_step(limit) if limit is not None else None
    result["cost_target_exceeds_detail"] = bool(target and maximum is not None and target > maximum)
    result["voxel_below_minimum"] = maximum is not None and maximum < minimum
    result["voxel_mm"] = None
    if maximum is not None and maximum >= minimum and result["status"] == "recommended":
        if expensive:
            # At a real voxel prompt, expose only a compatible cost target.
            if target and target <= maximum:
                result["voxel_mm"] = target
            elif not preflight:
                result["voxel_mm"] = min(max(q, minimum), maximum)
        else:
            result["voxel_mm"] = min(result["surface_mm"], maximum)
    return result


def _spatial_sample(mesh, mm, mn, n, timer):
    """Equal-face-count strata in spatial order, with a halo excluded from the counters."""
    import numpy as np
    from .compute import component_ids

    verts, faces = mn.getNumpyVerts(mesh), mn.getNumpyFaces(mesh.topology)
    box = mesh.computeBoundingBox()
    origin = np.array(list(box.min))
    factor = 1023 / np.maximum(np.array(list(box.size())), 1e-20)
    codes = np.empty(n, np.uint32)

    # Interleave ten coordinate bits. Each contiguous interval is spatially local.
    def spread(bits):
        bits = (bits | bits << 16) & 0x030000FF
        bits = (bits | bits << 8) & 0x0300F00F
        bits = (bits | bits << 4) & 0x030C30C3
        return (bits | bits << 2) & 0x09249249

    for i in range(0, n, 65536):
        timer.update()
        block = slice(i, i + 65536)
        center = verts[faces[block]].mean(axis=1, dtype=np.float64)
        x, y, z = np.clip((center - origin) * factor, 0, 1023).astype(np.uint32).T
        codes[block] = spread(x) | (spread(y) << 1) | (spread(z) << 2)
    order = np.argsort(codes, kind="stable")
    core = np.zeros(n, bool)
    for i in range(16):
        a, b = i * n // 16, (i + 1) * n // 16
        count = min(1536, b - a)
        offset = int(((0.5 + i * 0.61803398875) % 1) * (b - a - count))
        core[order[a + offset : a + offset + count]] = True
    timer.update()
    region = mn.faceBitSetFromBools(core)
    mm.expand(mesh.topology, region, 2)
    face_map = mm.FaceMapOrHashMap.createMap()
    mapping = mm.PartMapping()
    mapping.tgt2srcFaces = face_map
    sample = mesh.cloneRegion(region, False, mapping)
    source_ids = component_ids(face_map.getMap())
    if len(source_ids) != sample.topology.numValidFaces() or not np.all((source_ids >= 0) & (source_ids < n)):
        raise ValueError("Некорректные номера граней выборки.")
    if np.count_nonzero(core[source_ids]) != np.count_nonzero(core):
        raise ValueError("Не удалось сопоставить выборку с исходными гранями.")
    return sample, mn.faceBitSetFromBools(core[source_ids])


def measure(mesh, mm, info, timer, *, whole_mesh_limit=500000):
    from meshlib import mrmeshnumpy as mn
    from .reduction import SURFACE_SEED_SCALE

    started = time.monotonic()
    n = info["triangles"]
    if n <= whole_mesh_limit:
        work, core = mm.Mesh(mesh), None
    else:
        work, core = _spatial_sample(mesh, mm, mn, n, timer)
    total = core.count() if core is not None else n
    curve = {
        "scope": "spatial_sample" if core is not None else "source",
        "source_faces": n,
        "source_area_mm2": info["area_mm2"],
        "dimensions_mm": info["dimensions_mm"],
        "counted_faces": total,
        "trial_faces": work.topology.numValidFaces(),
        "error_scale": SURFACE_SEED_SCALE,
        "points": [],
    }
    if core is not None:
        from .work import limit
        limit('curve:source_faces', n, whole_mesh_limit, 'spatial_sample', curve)
    # Reuse accumulated quadrics. Reinitializing them on each progressively
    # coarser surface would forget the original geometry and bias every later point.
    forms = mm.Vector_QuadraticForm3f_VertId()
    params = mm.DecimateSettings()
    params.vertForms = forms
    params.angleWeightedDistToPlane = True
    params.stabilizer = 1e-6
    params.tinyEdgeLength = 0
    params.maxAngleChange = -1
    params.touchBdVerts = False
    params.packMesh = False  # stable face ids for core-only counts
    params.progressCallback = timer.callback()
    for q in PROBE_MM:
        if time.monotonic() >= timer.deadline:
            break
        params.maxError = q * SURFACE_SEED_SCALE
        if mm.decimateMesh(work, params).cancelled:
            break
        surviving = (
            (work.topology.getValidFaces() & core).count() if core is not None else work.topology.numValidFaces()
        )
        curve["points"].append([q, surviving / total])
    for level in (90, 50, 20):
        curve[f"q{level}"] = threshold(curve["points"], level / 100)
    curve["complete"] = len(curve["points"]) == len(PROBE_MM)
    curve["elapsed_seconds"] = round(time.monotonic() - started, 3)
    return curve
