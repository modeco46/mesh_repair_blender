"""Measured, read-only tolerance advice for the current selection, in millimetres."""

from dataclasses import replace
import math
import time

import numpy as np

from .reduction import measured_distance, propose_reduction, verify_surface_bound, vertex_displacement_bound


BUDGET_SECONDS = 5.0
STEPS = (
    np.array([1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30, 40, 50, 60, 80, 100, 125, 150, 200, 250, 300, 400, 500])
    / 1000.0
)
REASONS = {
    "size": "Размер детали",
    "relief": "Глубина рельефа",
    "curve": "Кривизна поверхности",
    "rim": "Диаметр круглой кромки",
    "wall": "Тонкая стенка",
    "gap": "Узкий зазор",
    "trial": "Потеря формы при упрощении",
}


class _BudgetExpired(Exception):
    pass


class _TrialProgress:
    def __init__(self, deadline):
        self.deadline = deadline

    def update(self, *unused):
        if time.monotonic() >= self.deadline:
            raise _BudgetExpired()
        return True

    def callback(self, *unused):
        return lambda _: time.monotonic() < self.deadline


def fallback(reason="time_budget"):
    return {
        "status": "unavailable",
        "reason": reason,
        "surface_mm": None,
        "voxel_mm": None,
        "confidence": "insufficient",
        "budget_seconds": BUDGET_SECONDS,
    }


def _step(limit):
    eligible = STEPS[STEPS <= limit * (1 + 2e-6)]
    return float(eligible[-1]) if len(eligible) else None


def _mask(values, size, mn):
    bits = mn.getNumpyBitSet(values)
    if len(bits) < size:
        bits = np.pad(bits, (0, size - len(bits)))
    return bits[:size]


def _pick(ids, weights, count):
    if len(ids) <= count:
        return ids
    cumulative = np.cumsum(weights[ids], dtype=float)
    targets = (np.arange(count) + 0.5) * cumulative[-1] / count
    return np.unique(ids[np.searchsorted(cumulative, targets)])


def _survey(mesh, mm, mn, labels, collisions, info, timer):
    """Stratify by body, area, normal changes and physical location of creases."""
    n = info["triangles"]
    verts, faces = mn.getNumpyVerts(mesh), mn.getNumpyFaces(mesh.topology)
    timer.update()
    valid = ~_mask(collisions, n, mn)
    area = np.empty(n, np.float32)
    for offset in range(0, n, 32768):
        timer.update()
        block = slice(offset, offset + 32768)
        tri = verts[faces[block]]
        area[block] = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    valid &= area > 0
    bands = np.zeros(n, np.uint8)
    for level, degrees in ((1, 0.6), (2, 25.0)):
        timer.update()
        edges = mm.findCreaseEdges(mesh.topology, mesh.points, math.radians(degrees))
        bands[_mask(mm.getIncidentFaces(mesh.topology, edges), n, mn)] = level
    if info["boundary_loops"]:
        bands[_mask(mesh.topology.findBdFaces(), n, mn) & (bands == 0)] = 3
    body_count = info["components"]
    if labels is not None:
        order = np.argsort(labels, kind="stable")
        offsets = np.r_[0, np.cumsum(np.bincount(labels, minlength=body_count))]
        groups = (order[start:end] for start, end in zip(offsets[:-1], offsets[1:]))
    else:
        groups = (np.arange(n, dtype=np.int32),)
    surveys = []
    for body, group in enumerate(groups):
        timer.update()
        scale = math.sqrt(float(area[group].sum(dtype=float)))
        ids = group[valid[group]]
        if not len(ids) or scale == 0:
            return None
        # Seed every body, even when its contribution to global area is tiny.
        general = _pick(ids, area, min(48, 8 + 160 // body_count))
        features = []
        for level in (1, 2, 3):
            pool = ids[bands[ids] == level]
            if not len(pool):
                continue
            reps = _pick(pool, area, 128)
            # A tiny isolated inscription can share a dihedral band with the
            # perimeter. Give occupied spatial cells their own representative.
            sample = pool if len(pool) <= 32000 else pool[np.linspace(0, len(pool) - 1, 32000, dtype=int)]
            centers = verts[faces[sample]].mean(axis=1)
            cells = np.floor((centers - centers.min(axis=0)) / max(scale / 12.0, 1e-12)).astype(np.int64)
            _, first, frequency = np.unique(cells, axis=0, return_index=True, return_counts=True)
            isolated = sample[first[np.argsort(frequency, kind="stable")[:12]]]
            features.extend(np.r_[isolated, reps[np.linspace(0, len(reps) - 1, min(18, len(reps)), dtype=int)]])
        features = list(dict.fromkeys(map(int, features)))
        surveys.append({"body": body, "scale": scale, "area_ids": general, "feature_ids": features})
    return verts, faces, valid, surveys


def _opposing_sides(mesh, mm, mn, verts, faces, valid, labels, surveys, precision, timer):
    """Three separated rays on a face must reach a consistent, opposing sheet."""
    hits = []
    part = mm.MeshPart(mesh)
    for s in surveys:
        ids = np.unique(np.r_[s["area_ids"], np.asarray(s["feature_ids"], dtype=int)])
        tri = verts[faces[ids]].astype(float)
        c = tri.mean(axis=1)
        points = (0.52 * tri + 0.48 * c[:, None]).reshape(-1, 3)
        cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        normals = cross / np.linalg.norm(cross, axis=1)[:, None]
        for sign, kind in ((-1, "wall"), (1, "gap")):
            timer.update()
            orig = mn.fromNumpyArray(np.ascontiguousarray(points, dtype=np.float32))
            dirs = mn.fromNumpyArray(np.ascontiguousarray(np.repeat(sign * normals, 3, axis=0), dtype=np.float32))
            result = mm.MultiRayMeshIntersectResult()
            distances, targets = mm.std_vector_float(), mm.std_vector_Id_FaceTag()
            result.rayDistances, result.isectFaces = distances, targets
            mm.multiRayMeshIntersect(part, orig, dirs, result, precision, 3.1)
            target = np.fromiter(map(int, targets), int, count=len(points)).reshape(-1, 3)
            dist = np.asarray(list(distances)).reshape(-1, 3)
            safe = np.all((target >= 0) & (target != ids[:, None]) & valid[np.maximum(target, 0)], axis=1)
            good = np.flatnonzero(safe & np.all(np.isfinite(dist) & (dist > 2 * precision), axis=1))
            if not len(good):
                continue
            target_tri = verts[faces[target[good]]].astype(float)
            opposed = np.cross(target_tri[:, :, 1] - target_tri[:, :, 0], target_tri[:, :, 2] - target_tri[:, :, 0])
            dot = np.einsum("ijk,ik->ij", opposed, normals[good])
            consistent = np.all(dot < -0.85 * np.linalg.norm(opposed, axis=2), axis=1)
            if labels is not None:
                bodies = labels[target[good]]
                consistent &= np.all(bodies == bodies[:, :1], axis=1)
                if sign < 0:
                    consistent &= bodies[:, 0] == s["body"]
            consistent &= dist[good].max(axis=1) <= 1.18 * dist[good].min(axis=1)
            candidates = good[consistent]
            medians = np.median(dist[candidates], axis=1)
            for index in np.argsort(medians):
                i, width = candidates[index], float(medians[index])
                # A lone tiny facet grazing another sheet cannot establish a wall.
                span = np.max(np.linalg.norm(points[3 * i : 3 * i + 3] - c[i], axis=1))
                nearby = np.linalg.norm(c[candidates] - c[i], axis=1)
                support = (nearby > 0.22 * width) & (nearby < 8 * width) & (np.abs(medians - width) <= 0.15 * width)
                if span < 0.22 * width and not support.any():
                    continue
                ray = int(np.argsort(dist[i])[1])
                start = points[3 * i + ray]
                direction = sign * normals[i]
                hits.append(
                    {
                        "kind": kind,
                        "size_mm": width,
                        "face": int(ids[i]),
                        "body": s["body"],
                        "center_mm": c[i].tolist(),
                        "surface_limit_mm": width / 3.0,
                        "witness": (np.array([start, start + direction * width]), direction, width),
                    }
                )
                break
    return hits


def _round_rims(mesh, mm, valid, labels, precision, timer):
    """A coherent circular boundary can identify a bore even on an open-backed relief."""
    tightest = {}
    for edge in mesh.topology.findHoleRepresentiveEdges():
        timer.update()
        loop = mm.trackRightBoundaryLoop(mesh.topology, edge)
        if len(loop) < 8:
            continue
        edges = [loop[int(i)] for i in np.linspace(0, len(loop), min(64, len(loop)), endpoint=False)]
        ids = [int(mesh.topology.right(e)) for e in edges]
        if min(ids) < 0 or not valid[ids].all():
            continue
        points = np.array([list(mesh.orgPnt(e)) for e in edges])
        centered = points - points.mean(axis=0)
        _, _, axes = np.linalg.svd(centered, full_matrices=False)
        xy = centered @ axes[:2].T
        design = np.column_stack((2 * xy, np.ones(len(xy))))
        cx, cy, offset = np.linalg.lstsq(design, np.sum(xy * xy, axis=1), rcond=None)[0]
        radius = math.sqrt(max(0.0, offset + cx * cx + cy * cy))
        if radius < 4 * precision or radius > 2.1:
            continue
        vectors = xy - [cx, cy]
        angles = np.sort(np.arctan2(vectors[:, 1], vectors[:, 0]))
        if (
            np.max(np.diff(np.r_[angles, angles[0] + 2 * np.pi])) > 0.85
            or np.max(np.abs(np.linalg.norm(vectors, axis=1) - radius)) > 0.045 * radius
            or np.max(np.abs(centered @ axes[2])) > 0.04 * radius
        ):
            continue
        body = int(labels[ids[0]]) if labels is not None else 0
        if body in tightest and tightest[body]["size_mm"] <= 2 * radius:
            continue
        end = points[np.argmax(np.linalg.norm(points - points[0], axis=1))]
        span = float(np.linalg.norm(end - points[0]))
        tightest[body] = {
            "body": body,
            "kind": "rim",
            "size_mm": 2 * radius,
            "face": ids[0],
            "center_mm": (points.mean(axis=0) + np.array([cx, cy]) @ axes[:2]).tolist(),
            "surface_limit_mm": radius * 0.25,
            "witness": (np.array([points[0], end]), (end - points[0]) / span, span),
        }
    return list(tightest.values())


def _section(mesh, mm, face, center, direction, radius):
    """Follow one connected surface across a fold, including open and tilted bodies."""
    start = mesh.toTriPoint(face, mm.Vector3f(*center))
    paths = []
    for sign in (-1, 1):
        end = mm.MeshTriPoint()
        path = mm.trackSection(mm.MeshPart(mesh), start, end, mm.Vector3f(*direction), sign * radius)
        if len(path) > 2048 or not end.e.valid():
            return None
        from meshlib import mrmeshnumpy as mn

        pts = mn.toNumpyArray(mm.surfacePathToContour3f(mesh, path))
        paths.append(np.vstack((pts.reshape(-1, 3), list(mesh.triPoint(end)))))
    return np.vstack((paths[0][::-1], center, paths[1]))


def _profile(points, reach, precision):
    """A groove has shoulders at two scales. A circular fillet has a stable radius instead."""
    if points is None or len(points) < 4:
        return {}
    length = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    keep = np.r_[True, np.diff(length) > precision * 0.1]
    points, length = points[keep], length[keep]
    if len(points) < 4 or length[-1] < 12 * precision:
        return {}
    # Include actual corners as well as regularly spaced physical positions.
    tangent = np.diff(points, axis=0) / np.diff(length)[:, None]
    turns = np.arccos(np.clip(np.einsum("ij,ij->i", tangent[:-1], tangent[1:]), -1, 1))
    # A polygon corner can fit a circle through any three samples. Require
    # several distinct, moderate turns on the measured arc for a fillet.
    turns_at = length[1:-1]
    gentle = turns_at[(turns > 0.008) & (turns < 0.5)]
    abrupt = turns_at[turns >= 0.5]
    centers = np.unique(
        np.r_[length[np.linspace(0, len(length) - 1, min(96, len(length)), dtype=int)], np.linspace(0, length[-1], 49)]
    )

    def at(t):
        return np.stack([np.interp(t, length, points[:, k]) for k in range(3)], axis=-1)

    found = {}
    for radius in reach * np.array([1 / 96, 1 / 48, 1 / 24, 1 / 12, 1 / 6, 1 / 3, 0.58]):
        t = centers[(centers >= 1.55 * radius) & (centers + 1.55 * radius <= length[-1])]
        if not len(t):
            continue
        center = at(t)

        def chord(factor):
            left, right = at(t - factor * radius), at(t + factor * radius)
            delta = right - left
            width = np.linalg.norm(delta, axis=1)
            tangent = delta / np.maximum(width[:, None], 1e-20)
            offset = center - 0.5 * (left + right)
            perp = offset - np.einsum("ij,ij->i", offset, tangent)[:, None] * tangent
            return left, right, width, perp

        left, right, width, perp = chord(1.0)
        far_l, far_r, wide, far_perp = chord(1.55)
        height = np.linalg.norm(perp, axis=1)
        far_h = np.linalg.norm(far_perp, axis=1)
        axis = perp / np.maximum(height[:, None], 1e-20)
        sound = (height > precision) & (width > 1.25 * radius) & (wide > 1.9 * radius)
        # Exclude points on a flank, which would measure an arbitrary fraction
        # of the height of a larger feature.
        flank = np.maximum(
            np.einsum("ij,ij->i", at(t + 0.35 * radius) - center, axis),
            np.einsum("ij,ij->i", at(t - 0.35 * radius) - center, axis),
        )
        shoulder = np.maximum(
            abs(np.einsum("ij,ij->i", far_l - left, axis)), abs(np.einsum("ij,ij->i", far_r - right, axis))
        )
        relief = sound & (flank <= 0.025 * height) & (shoulder <= 0.09 * height) & (height < 0.45 * width)
        r1 = width**2 / (8 * np.maximum(height, 1e-20)) + height * 0.5
        r2 = wide**2 / (8 * np.maximum(far_h, 1e-20)) + far_h * 0.5
        smooth_arc = (np.searchsorted(gentle, t + radius) - np.searchsorted(gentle, t - radius) >= 3) & (
            np.searchsorted(abrupt, t + radius) == np.searchsorted(abrupt, t - radius)
        )
        curve = smooth_arc & sound & (height > 0.055 * width) & (height < 0.25 * width) & (abs(r2 - r1) < 0.07 * r1)
        for kind, use, sizes in (("relief", relief, height), ("curve", curve, r1)):
            if use.any():
                ids = np.flatnonzero(use)
                i = ids[np.argmin(sizes[ids])]
                middle = center[i]
                value = float(sizes[i])
                depth = float(height[i])
                if kind == "relief":
                    # Locate the actual crest/floor between the shoulders. On
                    # a coarse facet the section seed can lie on its flank.
                    nearby = points[(length >= t[i] - 0.7 * radius) & (length <= t[i] + 0.7 * radius)]
                    if len(nearby):
                        rise = (nearby - middle) @ axis[i]
                        j = int(np.argmax(rise))
                        if rise[j] > 0:
                            middle = nearby[j]
                            value = depth = depth + float(rise[j])
                if kind in found and value >= found[kind][0]:
                    continue
                half_width = None
                if kind == "relief":
                    # Width at half the measured height is independent of the
                    # spacing between section samples and of the shoulder span.
                    interval = np.r_[
                        t[i] - radius, length[(length > t[i] - radius) & (length < t[i] + radius)], t[i] + radius
                    ]
                    line = at(interval)
                    level = (line - middle) @ axis[i] + 0.5 * depth
                    peak = np.argmin(np.linalg.norm(line - middle, axis=1))
                    before = np.flatnonzero(level[:peak] <= 0)
                    after = np.flatnonzero(level[peak + 1 :] <= 0)
                    if not len(before) or not len(after):
                        continue
                    ends = []
                    for j in (before[-1], peak + after[0]):
                        weight = level[j] / (level[j] - level[j + 1])
                        ends.append(line[j] + weight * (line[j + 1] - line[j]))
                    half_width = float(np.linalg.norm(ends[1] - ends[0]))
                    if not half_width > precision:
                        continue
                found[kind] = (value, np.array([left[i], middle, right[i]]), axis[i], depth, half_width)
    return found


def _profiles(mesh, mm, verts, faces, face_id, scale, precision):
    fid = mm.FaceId(face_id)
    topology = mesh.topology
    edges = list(topology.getLeftRing(topology.edgeWithLeft(fid)))
    edge = min(edges, key=lambda e: mesh.dihedralAngleCos(e) if topology.right(e).valid() else 1.0)
    a, b = np.array(list(mesh.orgPnt(edge))), np.array(list(mesh.destPnt(edge)))
    normal = np.array(list(mesh.normal(fid)))
    across = np.cross(b - a, normal)
    norm = np.linalg.norm(across)
    if norm <= precision:
        return []
    reach = min(0.22 * scale, 12.0)
    center = verts[faces[face_id]].mean(axis=0)
    results = []
    for fraction in (0.35, 0.65):
        origin = 0.12 * center + 0.88 * ((1 - fraction) * a + fraction * b)
        section = _section(mesh, mm, fid, origin, across / norm, reach)
        results.append(_profile(section, reach, precision))
    features = []
    for kind in ("relief", "curve"):
        if kind not in results[0] or kind not in results[1]:
            continue
        size, witness, axis, height, width = results[0][kind]
        size2, other, _, _, width2 = results[1][kind]
        if min(size, size2) < 0.74 * max(size, size2) or np.linalg.norm(witness[1] - other[1]) > reach * 0.75:
            continue
        size = max(size, size2)
        if width is not None:
            if min(width, width2) < 0.7 * max(width, width2):
                continue
            width = min(width, width2)
        limit = min(0.2 * size, width / 3) if width is not None else 0.08 * size
        feature_face = int(mm.findProjection(mm.Vector3f(*witness[1]), mm.MeshPart(mesh)).proj.face)
        features.append(
            {
                "kind": kind,
                "size_mm": size,
                "face": feature_face,
                "center_mm": witness[1].tolist(),
                "surface_limit_mm": limit,
                "width_at_half_height_mm": width,
                "witness": (witness, axis, height),
            }
        )
    return features


def _local_patch(mesh, mm, face, small):
    if small:
        return mesh
    region = mm.expand(mesh.topology, mm.FaceId(face), 4)
    for _ in range(5):
        if region.count() >= 420:
            break
        old = region.count()
        mm.expand(mesh.topology, region, 1)
        if old == region.count():
            break
    # A star of extremely high valence is a poor bounded local trial.
    if region.count() > 1400:
        return None
    return mesh.cloneRegion(region)


def _project(points, patch, mm):
    part = mm.MeshPart(patch)
    return np.array([list(mm.findProjection(mm.Vector3f(*p), part).proj.point) for p in points])


def _shape_signature(mesh, mm):
    topo = mesh.topology
    return (
        topo.findNumHoles(),
        topo.numValidVerts() - topo.computeNotLoneUndirectedEdges() + topo.numValidFaces(),
        mm.MeshComponents.getNumComponents(mm.MeshPart(mesh)),
    )


def _trial(patches, mm, settings, q, timer, precision):
    record = {"quality_mm": q, "patches": 0, "peak_distance_mm": 0.0, "max_profile_change": 0.0, "passed": False}
    for patch, signature, crossings, witnesses in patches:
        timer.update()
        candidate, _ = propose_reduction(
            patch,
            mm,
            replace(settings, quality_mm=q),
            timer,
            error_scale=0.475,
            preserve_planar_corners=True,
            single_pass=True,
        )
        if _shape_signature(candidate, mm) != signature:
            return record
        # A patch that already intersects another part of the model can still
        # support a geometric sample. Never accept newly intersecting clean patches.
        if mm.findSelfCollidingTrianglesBS(mm.MeshPart(candidate)).count() > crossings:
            return record
        peak = measured_distance(patch, candidate, mm)
        record["peak_distance_mm"] = max(record["peak_distance_mm"], peak)
        if not math.isfinite(peak) or peak > q:
            return record
        if settings.strict_tolerance and not vertex_displacement_bound(patch, candidate, q)["verified"]:
            proof = verify_surface_bound(
                patch, candidate, q, progress=timer.update, max_checks=120000, acceleration={"cuda_disabled": True}
            )
            if not proof["verified"]:
                return record
        for points, axis, height, inside in witnesses:
            # Vertices outside this cropped trial retain their exact original position.
            delta = np.zeros_like(points)
            delta[inside] = _project(points[inside], candidate, mm) - points[inside]
            if len(points) == 2:
                shift = delta[1] - delta[0]
                fraction = 0.10 if inside.all() else 0.05
            else:
                shift = delta[1] - (delta[0] + delta[2]) * 0.5
                fraction = 0.10
            loss = abs(np.dot(shift, axis))
            record["max_profile_change"] = max(record["max_profile_change"], float(loss / height))
            if loss > fraction * height + precision:
                return record
        record["patches"] += 1
    record["passed"] = True
    return record


def _trial_patches(mesh, mm, surveys, constraints, info, timer, precision):
    patches = []
    small = info["triangles"] <= 1200
    for s in surveys:
        features = sorted((c for c in constraints if c["body"] == s["body"]), key=lambda c: c["surface_limit_mm"])
        # On a disconnected selection the smallest sampled body also needs a trial.
        seeds = list(
            dict.fromkeys(
                [c["face"] for c in features[:3]] + s["feature_ids"][:2] + [int(s["area_ids"][len(s["area_ids"]) // 2])]
            )
        )
        for face in seeds[: max(1, 8 // len(surveys))]:
            timer.update()
            patch = _local_patch(mesh, mm, face, small)
            if patch is None:
                return []
            witnesses = []
            for c in constraints if small else features:
                if "witness" in c:
                    points = c["witness"][0]
                    inside = (
                        np.ones(len(points), dtype=bool)
                        if small
                        else np.linalg.norm(_project(points, patch, mm) - points, axis=1) <= precision
                    )
                    if inside.any():
                        witnesses.append((*c["witness"], inside))
            patches.append(
                (
                    patch,
                    _shape_signature(patch, mm),
                    (
                        mm.findSelfCollidingTrianglesBS(mm.MeshPart(patch)).count()
                        if info["self_intersecting_faces"]
                        else 0
                    ),
                    witnesses,
                )
            )
            if small:
                return patches
    return patches


def recommend(mesh, mm, settings, info, geometry, deadline, on_valid=None):
    from meshlib import mrmeshnumpy as mn
    from .orientation import is_flat_input

    timer = _TrialProgress(deadline)
    if not info["components"] or not info["topology_valid"]:
        return fallback("coverage")
    found = _survey(mesh, mm, mn, geometry.get("groups"), geometry["collisions"], info, timer)
    if found is None:
        return fallback("coverage")
    verts, faces, valid, surveys = found
    if info["boundary_loops"] and is_flat_input(verts, faces):
        return fallback("flat")
    # STL and MeshLib coordinates are float32. A numerical contact at the
    # precision of these world coordinates cannot establish a physical gap.
    precision = max(2e-6, 4 * float(np.spacing(np.float32(np.max(np.abs(verts))))))
    constraints = _opposing_sides(mesh, mm, mn, verts, faces, valid, geometry.get("groups"), surveys, precision, timer)
    if info["boundary_loops"]:
        constraints.extend(_round_rims(mesh, mm, valid, geometry.get("groups"), precision, timer))
    assembly_limit = 0.01 * max(s["scale"] for s in surveys)
    sections = 0
    for s in surveys:
        per_kind = {}
        seeds = list(
            dict.fromkeys(s["feature_ids"] + list(map(int, s["area_ids"][:: max(1, len(s["area_ids"]) // 4)])))
        )
        count = min(len(seeds), max(1, 24 // len(surveys)))
        for i in np.linspace(0, len(seeds) - 1, count, dtype=int):
            timer.update()
            sections += 1
            for feature in _profiles(mesh, mm, verts, faces, seeds[i], s["scale"], precision):
                fid = feature["face"]
                labels = geometry.get("groups")
                if not valid[fid] or (labels is not None and labels[fid] != s["body"]):
                    continue
                key = feature["kind"]
                if key not in per_kind or feature["surface_limit_mm"] < per_kind[key]["surface_limit_mm"]:
                    per_kind[key] = dict(feature, body=s["body"])
        constraints.extend(per_kind.values())
        constraints.append(
            {
                "body": s["body"],
                "kind": "size",
                "size_mm": s["scale"],
                "surface_limit_mm": min(assembly_limit, s["scale"] * 0.10),
                "face": int(s["area_ids"][0]),
            }
        )
    limiting = min(constraints, key=lambda c: c["surface_limit_mm"])
    ceiling = _step(min(0.5, limiting["surface_limit_mm"]))
    public_limit = {k: v for k, v in limiting.items() if k != "witness"}
    if ceiling is None or precision > ceiling * 0.25:
        return dict(fallback("below_minimum" if ceiling is None else "precision"), limiting=public_limit)
    patches = _trial_patches(mesh, mm, surveys, constraints, info, timer, precision)
    if not patches:
        return fallback("coverage")
    widths = [c["size_mm"] for c in constraints if c["kind"] in ("wall", "gap", "rim")]
    widths.extend(c["width_at_half_height_mm"] for c in constraints if c["kind"] == "relief")

    def recommendation(accepted, tries, partial):
        voxel = _step(min(accepted, min(widths) / 6)) if widths else None
        rejected_larger = any(t["quality_mm"] > accepted and not t["passed"] for t in tries)
        reason = "trial" if rejected_larger else limiting["kind"]
        return {
            "status": "recommended",
            "scope": "sampled",
            "confidence": "limited"
            if partial or info["self_intersecting_faces"] or info["disoriented_edges"]
            else "sampled",
            "surface_mm": accepted,
            "voxel_mm": voxel,
            "voxel_below_minimum": bool(widths and voxel is None),
            "reason": reason,
            "label": REASONS[reason],
            "limiting": public_limit,
            "body_count": len(surveys),
            "sections": sections,
            "patches": len(patches),
            "trials": tries,
            "budget_seconds": BUDGET_SECONDS,
        }

    choices = STEPS[STEPS <= ceiling].tolist()
    # Start one step below the geometric ceiling. Only fully tested values survive a timeout.
    order = ([choices[-2], choices[-1]] if len(choices) > 1 else choices) + list(reversed(choices[:-2]))
    tries, accepted, stopped = [], None, None
    try:
        for q in order:
            item = _trial(patches, mm, settings, q, timer, precision)
            tries.append(item)
            if item["passed"]:
                accepted = max(q, accepted or 0.0)
                if on_valid is not None and q != ceiling:
                    on_valid(recommendation(accepted, tries, True))
            if accepted and (q == ceiling or len(tries) >= 2):
                break
    except _BudgetExpired:
        stopped = "time_budget"
    except RuntimeError:
        if accepted is None and time.monotonic() < deadline:
            raise
        stopped = "time_budget" if time.monotonic() >= deadline else "measurement"
    if accepted is None:
        return dict(fallback(stopped or "trial"), trials=tries, limiting=public_limit)
    result = recommendation(accepted, tries, bool(stopped))
    if stopped:
        result["stop_reason"] = stopped
    return result
