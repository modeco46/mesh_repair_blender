"""Close extruded reliefs at their actual rims before a volume reconstruction."""
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
import time
from typing import NamedTuple

import numpy as np
from scipy.sparse.csgraph import connected_components

from .height_field import back_clearance, extend_rims
from .holes import fill_planar_group, patch_collisions
from .layered_relief import check_exposed_join, close_layer, projected_cap, separate_contact_backs, shared_back_planes
from .surface_union import _arrangement, _condition_operand, _exact, run_solver, surface_fidelity


class _Rim(NamedTuple):
    edge: object
    vertices: list
    points: np.ndarray
    normals: np.ndarray
    adjacent_vertices: np.ndarray


class _UnresolvedSeam(ValueError):
    def __init__(self, sites):
        super().__init__('У объединённых оснований после локального ремонта остались пересечения.')
        self.sites = sites


def _rims(part, mm, edge_budget):
    rings = []
    for edge in part.topology.findHoleRepresentiveEdges():
        loop = mm.trackRightBoundaryLoop(part.topology, edge)
        if not 3 <= len(loop) <= min(8192, edge_budget):
            raise ValueError('Контур выходит за бюджет триангуляции основания.')
        edge_budget -= len(loop)
        ids = [part.topology.org(e) for e in loop]
        if len(set(map(int, ids))) != len(ids):
            raise ValueError('Контур основания касается сам себя.')
        points = np.array([list(part.points[v]) for v in ids])
        walls = np.array([list(part.normal(part.topology.right(e))) for e in loop])
        # The previous half-edge in the origin ring leads to the third vertex
        # of the triangle on the right of a boundary edge.
        adjacent = np.fromiter((int(part.topology.dest(part.topology.prev(e))) for e in loop),
                               dtype=np.int32, count=len(loop))
        rings.append(_Rim(edge, ids, points, walls, adjacent))
    return rings


def _supporting_plane(part, rings, q):
    from meshlib import mrmeshnumpy as mn
    points = np.concatenate([r.points for r in rings])
    origin = points.mean(axis=0)
    centered = points-origin
    _, singular, axes = np.linalg.svd(centered, full_matrices=False)
    normal = axes[-1]
    # Handle float32 export and arbitrary rotations without flattening a bent rim.
    precision = min(.02*q, 8*np.finfo(np.float32).eps*max(1., float(np.abs(points).max())))
    error = float(np.max(np.abs(centered @ normal)))
    near_planar = error > precision
    if singular[1] <= precision or error > max(precision, .25*q):
        return None
    vertices = mn.getNumpyVerts(part)
    height = (vertices-origin) @ normal
    if height.max() < -height.min():
        normal, height = -normal, -height
    if height.min() < -max(precision, error)-np.finfo(float).eps or height.max() <= 2*max(precision, error):
        return None
    segments = [np.roll(r.points, -1, axis=0)-r.points for r in rings]
    signed_area = sum(.5*np.cross(r.points-origin, edges).sum(axis=0) @ normal for r, edges in zip(rings, segments))
    if abs(signed_area) <= precision**2:
        return None
    all_walls = all_supported = True
    for ring, edges in zip(rings, segments):
        lengths = np.linalg.norm(edges, axis=1)
        cosines = ring.normals @ normal
        walls = np.abs(cosines) <= math.sin(math.radians(15))
        # Faces of an existing back must actually lie in its plane and point
        # in the same direction as the cap. A mere tangent is insufficient.
        back = (np.abs(height[ring.adjacent_vertices]) <= precision) & (cosines*np.sign(signed_area) > .999)
        required = .9*lengths.sum()
        all_walls &= lengths[walls].sum() >= required
        all_supported &= lengths[walls | back].sum() >= required
    offset = 0.
    if near_planar:
        if not all_walls:
            return None
        kind = 'near_planar_walls'
    elif all_supported:
        if not all_walls and len(rings) == 1 and len(rings[0].vertices) == 3:
            # A single missing triangle of an existing plane is an ordinary
            # puncture. Leave it to the standard hole and orientation repair.
            return None
        kind = 'extrusion_walls' if all_walls else 'existing_planar_back'
    else:
        kind = 'height_field'
        offset = back_clearance(part, rings, vertices, height, normal, signed_area, precision, q)
        if offset is None:
            return None
    return {'normal': normal.tolist(), 'point_mm': origin.tolist(), 'rim_error_mm': error,
            'projected_area_mm2': float(abs(signed_area)), 'recognition': kind, 'back_offset_mm': offset}


def _blender_caps(bodies, mm, folder, deadline, audit):
    # Send only triangles immediately adjacent to simple rims; startup is paid
    # once for the whole assembly. The user's scene is never put into Edit Mode.
    binary = os.environ.get('MESH_REPAIR_BLENDER_BINARY')
    if not binary or not Path(binary).is_file():
        return {}
    packets, indices = [], []
    for i, (part, rings, plane) in enumerate(bodies):
        if len(rings) != 1 or plane and plane['recognition'] in ('near_planar_walls', 'relief_envelope'):
            continue
        ring = rings[0]
        loop = mm.trackRightBoundaryLoop(part.topology, ring.edge)
        face_ids = sorted({int(part.topology.right(e)) for e in loop})
        faces = [list(map(int, part.topology.getTriVerts(mm.FaceId(f)))) for f in face_ids]
        used = sorted({v for face in faces for v in face})
        packets.append({'faces': faces, 'rim': list(map(int, ring.vertices)),
                        'vertices': [(v, list(part.points[mm.VertId(v)])) for v in used]})
        indices.append(i)
    if not packets:
        return {}
    helper = Path(__file__).resolve().parents[1]/'blender_caps.py'
    try:
        with tempfile.TemporaryDirectory(prefix='bmesh-caps-', dir=folder) as temp:
            root = Path(temp)
            (root/'rims.json').write_text(json.dumps(packets), encoding='utf-8')
            cmd = [binary, '--background', '--factory-startup', '--disable-autoexec', '--python-exit-code', '1',
                   '--python', str(helper), '--', str(root)]
            run_solver(cmd, root, min(deadline, time.monotonic()+20.))
            patches = json.loads((root/'caps.json').read_text(encoding='utf-8'))
            return dict(zip(indices, patches, strict=True))
    except (OSError, RuntimeError, ValueError, subprocess.TimeoutExpired) as exc:
        audit['blender_fill_error'] = str(exc)
        return {}


def _project_rims(part, rings, plane, q, mm):
    """Move only the boundary to the fitted plane, bounded after float32 conversion."""
    normal, origin = np.asarray(plane['normal']), np.asarray(plane['point_mm'])
    from meshlib import mrmeshnumpy as mn
    projected = mm.Mesh(part)
    vertices = mm.VertBitSet()
    maximum = 0.
    for ring in rings:
        points = (ring.points-((ring.points-origin) @ normal)[:, None]*normal).astype(np.float32)
        maximum = max(maximum, float(np.linalg.norm(points-ring.points, axis=1).max()))
        if maximum > .25*q:
            raise ValueError('Проекция кромки на заднюю плоскость превышает четверть допуска.')
        for vertex, point in zip(ring.vertices, points):
            projected.points[vertex] = mm.Vector3f(*point)
            vertices.autoResizeSet(vertex)
    projected.invalidateCaches()
    incident = mm.getIncidentFaces(part.topology, vertices)
    face_ids = np.fromiter(map(int, incident), dtype=np.int32, count=incident.count())
    faces = mn.getNumpyFaces(part.topology)[face_ids]
    normals = []
    for operand in (part, projected):
        corners = mn.getNumpyVerts(operand)[faces].astype(float)
        normals.append(np.cross(corners[:, 1]-corners[:, 0], corners[:, 2]-corners[:, 0]))
    if np.any(np.einsum('ij,ij->i', *normals) <= 0):
        raise ValueError('Проекция кромки развернула или схлопнула грань стенки.')
    return projected, maximum


def _cap_tilt(mesh, faces, normal):
    from meshlib import mrmeshnumpy as mn
    indices = np.fromiter(map(int, faces), dtype=np.int32, count=faces.count())
    tri = mn.getNumpyVerts(mesh)[mn.getNumpyFaces(mesh.topology)[indices]].astype(float)
    cross = np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0])
    lengths = np.linalg.norm(cross, axis=1)
    if not len(lengths) or lengths.min() == 0:
        return 90.
    return math.degrees(math.acos(np.clip(np.min(np.abs(cross @ normal)/lengths), 0., 1.)))


def reduced_back_violation(reference, candidate, details, q, mm, acceleration):
    """Identify a tilted reduced facet supported by the original flat lid, including rotated lids with bores."""
    from meshlib import mrmeshnumpy as mn
    from .compute import Projector
    from .reduction import projection_arrays

    from .relief_envelope import check_base
    for detail in details:
        if detail.get('verify_base') and not check_base(candidate, detail, mm):
            return {'body': detail['body'], 'reason': 'base_geometry_changed'}
    planes = [d for d in details if 'cap_max_tilt_deg' in d]
    if not planes:
        return None
    source_v, source_f = mn.getNumpyVerts(reference), mn.getNumpyFaces(reference.topology)
    verts, faces = mn.getNumpyVerts(candidate), mn.getNumpyFaces(candidate.topology)
    projector = None
    cosine = math.cos(math.radians(.5))
    for d in planes:
        normal = np.array(d['normal'])
        origin = np.array(d['point_mm']) - d['back_offset_mm']*normal
        low, high = np.asarray(d['rim_bounds_mm'])
        rounding = 8*np.finfo(np.float32).eps*max(1., np.maximum(abs(low), abs(high)) @ abs(normal))
        for start in range(0, len(faces), 32768):
            block = faces[start:start+32768]
            tri = verts[block[np.all(block >= 0, axis=1)]].astype(float)
            centers = tri.mean(axis=1)
            nearby = np.all((centers >= low-q) & (centers <= high+q), axis=1)
            tri = tri[nearby]
            tri = tri[np.max(abs((tri-origin) @ normal), axis=1) <= 1.2*q+rounding]
            cross = np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0])
            dot = -cross @ normal
            length = np.linalg.norm(cross, axis=1)
            tilted = (dot >= 0) & (dot < cosine*length)
            if not tilted.any():
                continue
            # Three interior samples distinguish the actual lid from adjacent
            # side walls and fronts which happen to lie close to the fitted plane.
            suspect = tri[tilted]
            samples = .7*suspect + .3*suspect.mean(axis=1, keepdims=True)
            if projector is None:
                projector = Projector(reference, mm, acceleration)
            points = mn.fromNumpyArray(np.ascontiguousarray(samples.reshape(-1, 3), dtype=np.float32))
            projections = mm.std_vector_MeshProjectionResult()
            projector.findProjections(projections, points, None, None, float(np.finfo(np.float32).max), 0)
            ids, _ = projection_arrays(projections, mm)
            if (ids < 0).any():
                raise ValueError('Не удалось сопоставить заплатку с поверхностью до упрощения.')
            base = source_v[source_f[ids]].astype(float)
            flat = np.max(abs((base-origin) @ normal), axis=1) <= rounding
            face_normals = np.cross(base[:, 1]-base[:, 0], base[:, 2]-base[:, 0])
            sizes = np.linalg.norm(face_normals, axis=1)
            on_back = (flat & (sizes > 0) & (-face_normals @ normal >= cosine*sizes)).reshape(-1, 3).all(axis=1)
            if on_back.any():
                worst = np.min((dot[tilted]/length[tilted])[on_back])
                return {'body': d['body'], 'tilt_deg': math.degrees(math.acos(np.clip(worst, 0., 1.)))}
    return None


def _cap(part, rings, plane, triangles, mm, q):
    original = part
    before = part.topology.getValidFaces()
    if plane and plane['back_offset_mm']:
        part, triangles = extend_rims(part, rings, plane, triangles, mm)
        rings = _rims(part, mm, 65_536)
    edges = [r.edge for r in rings]
    ids = [v for r in rings for v in r.vertices]

    def closed_sound_cap(mesh):
        if not (mesh.topology.isClosed() and mesh.topology.checkValidity()
                and mesh.topology.numValidVerts() == part.topology.numValidVerts()):
            return False
        if not mm.findSelfCollidingTriangles(mm.MeshPart(mesh), outCollidingPairs=None):
            return True
        if not mm.findSelfCollidingTriangles(mm.MeshPart(original), outCollidingPairs=None):
            return False
        # An inherited collision elsewhere is harmless to this cap. Every new
        # or moved face must be clear, even when the global count is unchanged.
        added = mesh.topology.getValidFaces()-before
        changed_hits = patch_collisions(original, mesh, added, mm)
        if not changed_hits.any():
            return True
        if (changed_hits & added).any():
            return False
        # Projecting a rim can move a wall already involved in a crossing.
        # Compare pair identities so removing one hit cannot hide a new one.
        hits = mm.findSelfCollidingTrianglesBS(mm.MeshPart(mesh))
        if hits.count() > 512:
            return False
        def pairs(operand, region):
            return {tuple(sorted((int(pair.aFace), int(pair.bFace))))
                    for pair in mm.findSelfCollidingTriangles(mm.MeshPart(operand, region))}
        return pairs(mesh, hits) <= pairs(original, hits & before)

    if plane and plane['recognition'] == 'near_planar_walls':
        normal = np.asarray(plane['normal'])
        if len(rings) == 1:
            candidate, patch = projected_cap(part, normal, mm)
            if (_cap_tilt(candidate, patch, normal) <= .5
                    and not mm.findSelfCollidingTriangles(mm.MeshPart(part), outCollidingPairs=None)
                    and closed_sound_cap(candidate)):
                return candidate, patch, 'fixed_3d_rim'
        def flat_lid(body, contours):
            if len(contours) == 1:
                return projected_cap(body, normal, mm)
            axis = int(np.argmax(np.abs(normal)))
            rim_ids = [v for ring in contours for v in ring.vertices]
            lid, _ = fill_planar_group(body, [r.edge for r in contours], plane['projected_area_mm2'], 50_000, mm,
                                        projection=(rim_ids, axis, plane['point_mm'][axis]))
            return lid, lid.topology.getValidFaces()-body.topology.getValidFaces()

        try:
            part, movement = _project_rims(original, rings, plane, q, mm)
            candidate, lid = flat_lid(part, rings)
            if not closed_sound_cap(candidate):
                raise ValueError('Проекция кромки изменила пересечения стенки.')
            detail = {'rim_displacement_mm': movement}
        except (ValueError, RuntimeError):
            # A float32 change at the foot of a folded wall can replace a
            # pre-existing intersection pair. Keep the wall and offset only its lid.
            points = np.concatenate([r.points for r in rings])
            origin = np.asarray(plane['point_mm'])
            heights = (points-origin) @ normal
            rounding = 4*np.finfo(np.float32).eps*max(1., np.abs(points).max(axis=0) @ np.abs(normal))
            offset = max(0., -heights.min())+rounding
            bottom = (points-(heights+offset)[:, None]*normal).astype(np.float32)
            distance = float(np.linalg.norm(bottom-points, axis=1).max())
            if distance > .25*q or np.max((bottom-origin) @ normal) >= heights.min():
                raise ValueError('Нельзя отделить плоскую крышку от стенки в пределах четверти допуска.')
            extra = dict(plane, back_offset_mm=offset)
            part, _ = extend_rims(original, rings, extra, None, mm)
            candidate, lid = flat_lid(part, _rims(part, mm, 65536))
            if not closed_sound_cap(candidate):
                raise ValueError('Новая крышка пересекает стенку.')
            detail = {'back_offset_mm': float(offset), 'lid_displacement_mm': distance}
        tilt = _cap_tilt(candidate, lid, normal)
        if tilt > .5:
            raise ValueError('Точности координат недостаточно для плоской заплатки.')
        plane.update(detail, cap_max_tilt_deg=tilt)
        return candidate, candidate.topology.getValidFaces()-before, ('joint_planar_contours' if len(rings) > 1
                                                                      else 'projected_planar_back')

    if triangles and len(rings) == 1 and np.shape(triangles) == (len(ids)-2, 3):
        allowed = set(map(int, ids))
        if all(v in allowed for face in triangles for v in face):
            trial = mm.Mesh(part)
            added = mm.FaceBitSet()
            vertices = mm.std_vector_Id_VertTag([mm.VertId(v) for face in triangles for v in face])
            mm.MeshBuilder.addTriangles(trial.topology, vertices, added)
            if (not len(vertices) and added.count() == len(triangles)
                    and (not plane or np.isclose(trial.area(added), plane['projected_area_mm2'], rtol=2e-5, atol=0))
                    and closed_sound_cap(trial)):
                return trial, trial.topology.getValidFaces()-before, 'blender_holes_fill'
    if plane:
        axis = int(np.argmax(np.abs(plane['normal'])))
        heights = np.concatenate([ring.points[:, axis] for ring in rings])
        projection = (ids, axis, plane['point_mm'][axis]) if np.ptp(heights) > 0 else None
        candidate, _ = fill_planar_group(part, edges, plane['projected_area_mm2'], 50_000, mm, projection=projection)
        method = 'joint_planar_contours' if len(rings) > 1 else 'planar_triangulation'
    else:
        # For a bent rim the entire temporary cap must disappear in exact Union.
        candidate = mm.Mesh(part)
        params = mm.FillHoleParams()
        params.metric = mm.getUniversalMetric(candidate)
        mm.fillHole(candidate, edges[0], params)
        method = 'fixed_rim_triangulation'
    patch = candidate.topology.getValidFaces()-before
    if not patch.count() or not closed_sound_cap(candidate):
        raise ValueError('Заплатка не прошла проверку границ или самопересечений на своём теле.')
    return candidate, patch, method


def _combine(parts, mm):
    if len(parts) == 1:
        return parts[0]
    assembly = mm.Mesh()
    for part in parts:
        assembly.addMesh(part)
    return assembly


def _repair_boolean_contacts(source, mesh, info, mm, settings, tracker, audit, acceleration, deadline):
    from .engine import diagnostics, repair_reconstruction_intersections, same_closed_surface_topology, valid
    for condition in (False, True):
        candidate, check = mesh, info
        if condition:
            if settings.strict_tolerance or time.monotonic() >= deadline:
                break
            # Nearly coplanar caps can form sub-float triangles along the
            # Boolean seam. Collapse short edges only around the original hits.
            region = mm.findSelfCollidingTrianglesBS(mm.MeshPart(mesh))
            mm.expand(mesh.topology, region, 4)
            item = audit['seam_conditioning'] = {'region_faces': region.count()}
            candidate, measured = _condition_operand(mesh, mm, settings.quality_mm, region=region)
            item['measured_distance_mm'] = measured
            if measured is None:
                break
            check = diagnostics(candidate, mm)
            item['intersecting_faces'] = check['self_intersecting_faces']
            if check['self_intersecting_faces'] >= info['self_intersecting_faces']:
                break
        else:
            item = audit
        if check['self_intersecting_faces']:
            edits = {'warnings': [], 'acceleration': acceleration}
            candidate, check = repair_reconstruction_intersections(candidate, check, mm, settings, tracker,
                edits, lambda _: None, try_roundoff_repair=True, stage='Исправление пересечений после Boolean')
            item['rounding_repair'] = edits['reconstruction_local_repair']
        if valid(check) and same_closed_surface_topology(info, check):
            proof = item['fidelity'] = surface_fidelity(source, candidate, mm, settings.quality_mm, acceleration)
            if proof['accepted']:
                audit['fidelity'] = proof
                return candidate, check
    return mesh, info


def try_relief_backing(mesh, info, mm, settings, tracker, report, folder):
    from .engine import clean_json
    n = info['components']
    forks = settings.extend_relief_base and report.get('orientation', {}).get('nonmanifold_edges')
    raw_voxels = settings.request_voxel_fallback and not settings.voxelize_capped_relief
    if (not 0 < info['boundary_loops'] <= 256 or n > 128 or not info['topology_valid']
            or n*((info['triangles']+7)//8) > 128*1024**2
            or (raw_voxels and not forks)):
        return None
    started = time.monotonic()
    deadline = started + min(60., settings.union_max_seconds)
    audit = {'accepted': False, 'details': []}
    try:
        parts = (mesh,) if n == 1 else (mesh.cloneRegion(r) for r in mm.MeshComponents.getAllComponents(mm.MeshPart(mesh)))
        bodies = []
        edge_budget = 65_536
        for part in parts:
            if time.monotonic() >= deadline:
                return None
            rings = _rims(part, mm, edge_budget)
            plane = _supporting_plane(part, rings, settings.quality_mm) if rings else None
            # A strip can be welded into the wall or remain as flat tabs at
            # its foot. In the latter case the mesh has no fork until a lid
            # covers these tabs, creating duplicate faces in the Blender mesh.
            tabs = (plane and plane['recognition'] != 'near_planar_walls'
                    and any(np.any(abs(r.normals @ plane['normal']) > .999) for r in rings)
                    and any(np.any(abs(r.normals @ plane['normal']) < .02) for r in rings))
            if rings and settings.extend_relief_base and (forks or tabs):
                from .wall_strips import recover_strips
                rebuilt = recover_strips(part, mm, settings.quality_mm, report['acceleration'],
                                          plane=plane if tabs else None)
                if rebuilt is not None:
                    candidate, proof = rebuilt
                    contours = _rims(candidate, mm, edge_budget)
                    support = _supporting_plane(candidate, contours, settings.quality_mm)
                    if support and support['recognition'] == 'extrusion_walls':
                        support.update(wall_recovery=proof, rounding_mm=proof['plane_precision_mm'])
                        part, rings, plane = candidate, contours, support
            edge_budget -= sum(len(r.vertices) for r in rings)
            bodies.append((part, rings, plane))
        if raw_voxels and not any(p and 'wall_recovery' in p for _, _, p in bodies):
            return None
        boxes = [part.computeBoundingBox() for part, _, _ in bodies]
        lower = np.array([list(b.min) for b in boxes])
        upper = np.array([list(b.max) for b in boxes])
        for i, (part, rings, plane) in enumerate(bodies):
            if rings and plane is None and settings.extend_relief_base:
                from .relief_envelope import recover_envelope
                near = np.all((lower <= upper[i]) & (upper >= lower[i]), axis=1)
                part, rings, plane = recover_envelope(part, rings, mm, settings.quality_mm,
                                                      independent=near.sum() == 1)
                bodies[i] = part, rings, plane
            if rings and not plane and len(rings) != 1:
                return None
            # Include the actual new perimeter, also on tilted extrusions.
            if plane and plane['back_offset_mm']:
                from .height_field import _back_points
                points = np.concatenate([ring.points for ring in rings])
                bottom = _back_points(points, plane['point_mm'], np.array(plane['normal']), plane['back_offset_mm'])
                lower[i] = np.minimum(lower[i], np.minimum(points.min(axis=0), bottom.min(axis=0)))
                upper[i] = np.maximum(upper[i], np.maximum(points.max(axis=0), bottom.max(axis=0)))
        if not any(plane or not rings for _, rings, plane in bodies):
            return None
        report['relief_backing'] = audit
        bounds_touch = np.all(lower[:, None] <= upper[None, :], axis=2)
        _, labels = connected_components(bounds_touch & bounds_touch.T, directed=False)
        group_sizes = np.bincount(labels).tolist()
        audit['group_sizes'] = group_sizes
        if settings.request_voxel_fallback and (len(group_sizes) != n or any(r and not p for _, r, p in bodies)):
            return None
        supports = {}
        cap_cache = {}
        shifted = False
        while True:
            try:
                return _close_backs(mesh, bodies, lower, upper, labels, supports, mm, settings, tracker, report,
                                    folder, started, deadline, cap_cache)
            except (ValueError, RuntimeError) as exc:
                if time.monotonic() >= deadline:
                    raise
                if audit.get('manifold_groups'):
                    # Retry the same operands and the very same caps with
                    # the exact arrangement before moving any support plane.
                    cap_cache['manifold_rejection'] = str(exc)[:160]
                    audit.clear()
                    audit.update(accepted=False, details=[], group_sizes=group_sizes,
                                 manifold_rejection=cap_cache['manifold_rejection'])
                    continue
                adjusted = None
                if not shifted and isinstance(exc, _UnresolvedSeam):
                    adjusted = separate_contact_backs(bodies, labels, exc.sites, settings.quality_mm, mm)
                if adjusted is not None:
                    bodies, shifted = adjusted, True
                else:
                    if supports or shifted:
                        raise
                    supports = shared_back_planes(bodies, labels, settings.quality_mm)
                    if not supports:
                        raise
                first_rejection = audit.get('first_surface_rejection', str(exc))
                audit.clear()
                audit.update(accepted=False, details=[], group_sizes=group_sizes, first_surface_rejection=first_rejection,
                             layered_groups=len(supports))
                if shifted:
                    audit['coincident_back_retry'] = True
    except (OSError, RuntimeError, ValueError, MemoryError, np.linalg.LinAlgError, subprocess.TimeoutExpired) as exc:
        if 'interior_cap_on_boundary' in str(exc):
            audit.update(reason='Часть неплоской заплатки вышла на поверхность тела.', reason_code='interior_cap_on_boundary')
        else:
            audit['reason'] = str(exc)
        return None
    finally:
        if 'relief_backing' in report:
            audit['elapsed_seconds'] = time.monotonic()-started
            tracker.checkpoint({'relief_backing': clean_json(audit)})


def _verify_join(exposed, source, mm, settings, report, deadline):
    """Spend the remaining seam margin only on an inconclusive or near-limit join."""
    from .adaptive import retry, check_deadline
    q = settings.quality_mm
    proof = check_exposed_join(exposed, source, .8*q, report['acceleration'], mm)
    if (proof['verified'] or settings.strict_tolerance or proof.get('reason') not in {
            'sample_exceeds_tolerance', 'verification_work_limit', 'distance_not_confirmed'}
            or not proof.get('max_deviation_mm', math.inf) <= .95*q):
        return proof
    # Reuse the exact trace. Repeating the Boolean can introduce different slivers.
    with retry(report, 'verify_exposed_join', deadline) as (trial, stop):
        if trial is None:
            return proof
        trial.update(initial=proof, limit_mm=.95*q)
        try:
            checked = check_exposed_join(exposed, source, .95*q, report['acceleration'], mm,
                                         progress=lambda _: check_deadline(stop))
            check_deadline(stop)
        except (TimeoutError, ValueError, RuntimeError, MemoryError) as exc:
            trial['reason'] = str(exc)
            return proof
        checked['adaptive'] = True
        trial.update(accepted=checked['verified'], proof=checked)
        return checked


def _close_backs(mesh, bodies, lower, upper, labels, supports, mm, settings, tracker, report, folder, started, deadline,
                 cap_cache):
    from .engine import diagnostics, valid
    audit = report['relief_backing']
    group_sizes = audit['group_sizes']
    group_count, n = len(group_sizes), len(bodies)
    holes_before = sum(len(rings) for _, rings, _ in bodies)
    for i, (_, rings, plane) in enumerate(bodies):
        if rings and plane is None and labels[i] not in supports:
            # Every point of a buried cap must at least be covered by the
            # bounds of a second solid. Prove actual coverage in CGAL below.
            if len(rings[0].vertices) > 512:
                raise ValueError('Неподтверждённая кромка слишком велика для внутренней заплатки.')
            rim = rings[0].points
            covered = np.zeros(len(rim), dtype=bool)
            for j in np.flatnonzero(labels == labels[i]):
                if j != i:
                    covered |= np.all((rim >= lower[j]) & (rim <= upper[j]), axis=1)
            if not covered.all():
                raise ValueError('Неплоская кромка выступает за границы соседних тел.')
    tracker.update(18, 'Закрытие задних контуров рельефа')
    use_blender = n > 1 or any(len(ring.vertices) > 30 for _, rings, _ in bodies for ring in rings)
    # The input rims and IDs are unchanged when only the support plane changes.
    # Run Blender once per job. Every lid is still checked in its new position.
    if use_blender and 'templates' not in cap_cache:
        cap_cache['templates'] = _blender_caps(bodies, mm, folder, deadline, cap_cache)
    if 'blender_fill_error' in cap_cache:
        audit['blender_fill_error'] = cap_cache['blender_fill_error']
    templates = cap_cache.get('templates', {})
    operands = [mm.Mesh() for _ in range(group_count)]
    hidden_faces = [mm.FaceBitSet() for _ in range(group_count)]
    traced_faces = [mm.FaceBitSet() for _ in range(group_count)]
    volumes = []
    overlaps = group_count < n
    for i, (part, rings, plane) in enumerate(bodies):
        if time.monotonic() >= deadline:
            raise TimeoutError('Исчерпан бюджет поверхностного ремонта рельефа.')
        plane = dict(plane) if plane else None
        group = labels[i]
        support = supports.get(group)
        hidden = traced = False
        if rings:
            layer = support is not None and len(rings) == 1
            extra = {}
            if layer and plane is None:
                candidate, patch, method, extra = close_layer(part, rings[0], support, settings.quality_mm, mm)
            else:
                try:
                    candidate, patch, method = _cap(part, rings, plane, templates.get(i), mm, settings.quality_mm)
                    hidden = plane is None
                except (ValueError, RuntimeError):
                    if not layer or plane and 'contact_lid_displacement_mm' in plane:
                        raise
                    candidate, patch, method, extra = close_layer(part, rings[0], support, settings.quality_mm, mm)
            traced = method == 'join_to_supported_back'
            item = {'body': i+1, 'contours': len(rings), 'boundary_edges': sum(len(r.vertices) for r in rings),
                    'rim_span_mm': max(float(np.linalg.norm(np.ptp(r.points, axis=0))) for r in rings),
                    'method': method, 'patch_triangles': patch.count(), 'interior_only': hidden, **extra}
            if plane:
                item.update(plane)
                if plane['recognition'] == 'relief_envelope' or 'wall_recovery' in plane:
                    from .relief_envelope import check_base
                    if not check_base(candidate, item, mm):
                        raise ValueError('Площадь или связность нового основания не прошла проверку.')
                    # After union, part of a lid can legitimately become internal.
                    item['verify_base'] = n == 1
                if plane.get('rim_repair'):
                    audit['rim_repair'] = True
                if 'cap_max_tilt_deg' in plane:
                    points = np.concatenate([r.points for r in rings])
                    item['rim_bounds_mm'] = [points.min(axis=0).tolist(), points.max(axis=0).tolist()]
            audit['details'].append(item)
        else:
            candidate = mm.Mesh(part)
        volume = candidate.volume()
        if not math.isfinite(volume) or volume == 0:
            raise ValueError('Заполненная оболочка имеет нулевой или неопределённый объём.')
        if volume < 0:
            candidate.topology.flipOrientation()
        volumes.append(abs(volume))
        if hidden or traced:
            tracked = hidden_faces[group] if hidden else traced_faces[group]
            mapping = mm.FaceMap()
            operands[group].addMesh(candidate, outFmap=mapping)
            for face in patch:
                tracked.autoResizeSet(mapping[face])
        else:
            operands[group].addMesh(candidate)
    del bodies, templates
    audit['interior_only_triangles'] = sum(faces.count() for faces in hidden_faces)
    assembly = _combine(operands, mm)
    if overlaps:
        tracker.update(32, 'Объединение тел с закрытым основанием')
        surfaces = []
        for part, size, hidden, traced in zip(operands, group_sizes, hidden_faces, traced_faces):
            if (size > 1 and part.topology.numValidFaces() >= 5000 and not traced.any()
                    and not settings.strict_tolerance and not supports and 'manifold_rejection' not in cap_cache):
                try:
                    fast, _ = _arrangement(part, 'manifold', mm, folder, min(deadline, time.monotonic()+8.),
                                           interior_only_faces=hidden)
                except (RuntimeError, ValueError, OSError, MemoryError, subprocess.TimeoutExpired) as exc:
                    audit['manifold_rejection'] = str(exc)[:160]
                else:
                    audit['manifold_groups'] = audit.get('manifold_groups', 0) + 1
                    surfaces.append(fast)
                    continue
            if traced.any():
                part, exposed = _arrangement(part, 'union', mm, folder, deadline,
                                             interior_only_faces=hidden, trace_faces=traced)
                proof = _verify_join(exposed, mesh, mm, settings, report, deadline)
                if proof['verified'] and proof.get('adaptive'):
                    audit['adaptive_join'] = True
                audit.setdefault('exposed_joins', []).append(proof)
                if not proof['verified']:
                    raise ValueError('Наружная часть соединения выходит за допустимое расстояние от исходной поверхности.')
            elif size > 1:
                part = _exact(part, 'union', mm, folder, deadline, interior_only_faces=hidden)
            surfaces.append(part)
        result = _combine(surfaces, mm)
    else:
        result = assembly
    after = diagnostics(result, mm)
    if overlaps and after['closed'] and after['topology_valid'] and 0 < after['self_intersecting_faces'] <= 256:
        # Exact intersections closer than a float32 ULP can coincide in
        # Blender coordinates. Bound any local repair and keep all handles.
        if settings.remove_small_shells and after['components'] > 1:
            from .inspection import shell_summary, small_shell_faces
            small = small_shell_faces(result, mm)
            if 0 < small.count() < after['triangles']:
                outer = result.cloneRegion(result.topology.getValidFaces()-small)
                info = diagnostics(outer, mm)
                seam = {}
                if info['self_intersecting_faces']:
                    outer, info = _repair_boolean_contacts(assembly, outer, info, mm, settings, tracker, seam,
                                                           report['acceleration'], deadline)
                if valid(info):
                    proof = seam.get('fidelity') or surface_fidelity(assembly, outer, mm, settings.quality_mm,
                                                                     report['acceleration'])
                    if proof['accepted']:
                        _, removed = shell_summary(result.cloneRegion(small), mm)
                        audit.update(seam, fidelity=proof, removed_shells=removed)
                        result, after = outer, info
        if after['self_intersecting_faces']:
            reference = result
            result, after = _repair_boolean_contacts(assembly, result, after, mm, settings, tracker, audit,
                                                     report['acceleration'], deadline)
            if 0 < after['self_intersecting_faces'] <= 64:
                from .boolean_seams import repair_boolean_residual
                result, after, audit['seam_repair'] = repair_boolean_residual(reference, result, after, mm,
                    settings.quality_mm, report['acceleration'], folder, deadline)
    inherited = not overlaps and after['closed'] and after['topology_valid'] and after['self_intersecting_faces'] > 0
    if not valid(after) and not inherited:
        audit['candidate'] = after
        if overlaps and after['closed'] and after['topology_valid'] and 0 < after['self_intersecting_faces'] <= 256:
            from meshlib import mrmeshnumpy as mn
            hits = mm.findSelfCollidingTrianglesBS(mm.MeshPart(result))
            faces = np.fromiter(map(int, hits), dtype=np.int32, count=hits.count())
            triangles = mn.getNumpyVerts(result)[mn.getNumpyFaces(result.topology)[faces]].astype(float)
            raise _UnresolvedSeam(np.unique(np.vstack((triangles.reshape(-1, 3), triangles.mean(axis=1))), axis=0))
        raise ValueError('Объединение оснований не прошло проверку замкнутости и пересечений.')
    if overlaps:
        if audit.get('manifold_groups'):
            from .transfer import indexable
            if not indexable(result, mm):
                raise ValueError('После быстрого объединения остались кратные рёбра.')
        slack = 5e-5*sum(volumes)
        if not max(volumes)-slack <= after['signed_volume_mm3'] <= sum(volumes)+slack:
            raise ValueError('Объём результата расходится с объёмами тел.')
        if 'fidelity' not in audit:
            audit['fidelity'] = surface_fidelity(assembly, result, mm, settings.quality_mm, report['acceleration'])
        if not audit['fidelity']['accepted']:
            raise ValueError('Объединение рельефа вышло за допуск.')
        report['surface_union'] = {'accepted': True, 'method': 'relief_manifold_union' if audit.get('manifold_groups')
                                   else 'relief_winding_union', 'components': n}
    report['algorithm'] = 'surface_solid_union' if overlaps else 'surface_repair' if n == 1 else 'closed_components_preserved'
    audit.update(accepted=True, method='cgal_winding_union' if overlaps else 'independent_backs')
    if audit.get('manifold_groups'):
        audit['method'] = 'manifold_union' if audit['manifold_groups'] == sum(s > 1 for s in group_sizes) else 'mixed_union'
    if inherited:
        audit.update(requires_surface_repair=True, inherited_intersecting_faces=after['self_intersecting_faces'])
    if audit['interior_only_triangles']:
        audit['interior_cap_faces_on_result'] = 0
    holes = {'holes_before': holes_before, 'filled': holes_before, 'holes_after': 0,
             'closed_after': True, 'skipped': 0, 'rejected': 0, 'pending_local_fix': 0,
             'accepted_with_local_fix': 0, 'details': audit['details'], 'elapsed_seconds': time.monotonic()-started}
    return assembly, result, after, holes
