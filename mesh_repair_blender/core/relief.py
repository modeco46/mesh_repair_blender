"""Close extruded reliefs at their actual rims before a volume reconstruction."""
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
import time

import numpy as np
from scipy.sparse.csgraph import connected_components

from .holes import fill_planar_group
from .surface_union import _condition_operand, _exact, run_solver, surface_fidelity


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
        rings.append((edge, ids, points, walls))
    return rings


def _supporting_plane(part, rings, q):
    from meshlib import mrmeshnumpy as mn
    points = np.concatenate([r[2] for r in rings])
    origin = points.mean(axis=0)
    centered = points-origin
    _, singular, axes = np.linalg.svd(centered, full_matrices=False)
    normal = axes[-1]
    # Handle float32 export and arbitrary rotations without flattening a bent rim.
    precision = min(.02*q, 8*np.finfo(np.float32).eps*max(1., float(np.abs(points).max())))
    error = float(np.max(np.abs(centered @ normal)))
    if singular[1] <= precision or error > precision:
        return None
    signed_area = 0.
    for _, _, rim, wall_normals in rings:
        segments = np.roll(rim, -1, axis=0)-rim
        lengths = np.linalg.norm(segments, axis=1)
        # Extrusion walls may have draft. A missing patch of the front face or
        # a tear in a curved surface does not by itself identify a back.
        sides = np.abs(wall_normals @ normal) <= math.sin(math.radians(15))
        if lengths[sides].sum() < .9*lengths.sum():
            return None
        signed_area += .5*np.cross(rim-origin, segments).sum(axis=0) @ normal
    height = (mn.getNumpyVerts(part)-origin) @ normal
    if height.max() < -height.min():
        normal, height = -normal, -height
    if height.min() < -precision or height.max() <= 2*precision or abs(signed_area) <= precision**2:
        return None
    return {'normal': normal.tolist(), 'point_mm': origin.tolist(), 'rim_error_mm': error,
            'projected_area_mm2': float(abs(signed_area))}


def _blender_caps(bodies, mm, folder, deadline, audit):
    # Send only triangles immediately adjacent to simple rims; startup is paid
    # once for the whole assembly. The user's scene is never put into Edit Mode.
    binary = os.environ.get('MESH_REPAIR_BLENDER_BINARY')
    if not binary or not Path(binary).is_file():
        return {}
    packets, indices = [], []
    for i, (part, rings, _) in enumerate(bodies):
        if len(rings) != 1:
            continue
        edge, ids, _, _ = rings[0]
        loop = mm.trackRightBoundaryLoop(part.topology, edge)
        face_ids = sorted({int(part.topology.right(e)) for e in loop})
        faces = [list(map(int, part.topology.getTriVerts(mm.FaceId(f)))) for f in face_ids]
        used = sorted({v for face in faces for v in face})
        packets.append({'faces': faces, 'rim': list(map(int, ids)),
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


def _cap(part, rings, plane, triangles, mm):
    before = part.topology.getValidFaces()
    edges = [r[0] for r in rings]
    ids = [v for _, ring, _, _ in rings for v in ring]

    def closed_sound_cap(mesh):
        return (mesh.topology.isClosed() and mesh.topology.checkValidity()
                and mesh.topology.numValidVerts() == part.topology.numValidVerts()
                and not mm.findSelfCollidingTriangles(mm.MeshPart(mesh), outCollidingPairs=None))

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
                return trial, added, 'blender_holes_fill'
    if plane:
        axis = int(np.argmax(np.abs(plane['normal'])))
        heights = np.concatenate([ring[2][:, axis] for ring in rings])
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
                edits, lambda _: None, stage='Исправление пересечений после Boolean')
            item['rounding_repair'] = edits['reconstruction_local_repair']
        if valid(check) and same_closed_surface_topology(info, check):
            proof = item['fidelity'] = surface_fidelity(source, candidate, mm, settings.quality_mm, acceleration)
            if proof['accepted']:
                audit['fidelity'] = proof
                return candidate, check
    return mesh, info


def try_relief_backing(mesh, info, mm, settings, tracker, report, folder):
    from .engine import clean_json, diagnostics, valid
    n = info['components']
    if (not 0 < info['boundary_loops'] <= 256 or n > 128 or not info['topology_valid']
            or n*((info['triangles']+7)//8) > 128*1024**2 or settings.request_voxel_fallback):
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
            edge_budget -= sum(len(r[1]) for r in rings)
            plane = _supporting_plane(part, rings, settings.quality_mm) if rings else None
            if rings and not plane and (len(rings) != 1 or len(rings[0][1]) > 512):
                return None
            bodies.append((part, rings, plane))
        if not any(plane or not rings for _, rings, plane in bodies):
            return None
        report['relief_backing'] = audit
        boxes = [part.computeBoundingBox() for part, _, _ in bodies]
        lower = np.array([list(b.min) for b in boxes])
        upper = np.array([list(b.max) for b in boxes])
        bounds_touch = np.all(lower[:, None] <= upper[None, :], axis=2)
        group_count, labels = connected_components(bounds_touch & bounds_touch.T, directed=False)
        group_sizes = np.bincount(labels).tolist()
        audit['group_sizes'] = group_sizes
        for i, (_, rings, plane) in enumerate(bodies):
            if rings and plane is None:
                # Every point of a buried cap must at least be covered by the
                # bounds of a second solid. Prove actual coverage in CGAL below.
                rim = rings[0][2]
                covered = np.zeros(len(rim), dtype=bool)
                for j in np.flatnonzero(labels == labels[i]):
                    if j != i:
                        covered |= np.all((rim >= lower[j]) & (rim <= upper[j]), axis=1)
                if not covered.all():
                    raise ValueError('Неплоская кромка выступает за границы соседних тел.')
        tracker.update(18, 'Закрытие задних контуров рельефа')
        use_blender = n > 1 or any(len(ring[1]) > 30 for _, rings, _ in bodies for ring in rings)
        templates = _blender_caps(bodies, mm, folder, deadline, audit) if use_blender else {}
        operands = [mm.Mesh() for _ in range(group_count)]
        hidden_faces = [mm.FaceBitSet() for _ in range(group_count)]
        volumes = []
        overlaps = group_count < n
        for i, (part, rings, plane) in enumerate(bodies):
            if time.monotonic() >= deadline:
                raise TimeoutError('Исчерпан бюджет поверхностного ремонта рельефа.')
            patch = None
            if rings:
                candidate, patch, method = _cap(part, rings, plane, templates.get(i), mm)
                item = {'body': i+1, 'contours': len(rings), 'boundary_edges': sum(len(r[1]) for r in rings),
                        'method': method, 'patch_triangles': patch.count(), 'interior_only': plane is None}
                if plane:
                    item.update(plane)
                audit['details'].append(item)
            else:
                candidate = mm.Mesh(part)
                if mm.findSelfCollidingTriangles(mm.MeshPart(candidate), outCollidingPairs=None):
                    raise ValueError('В замкнутом теле сборки найдены самопересечения.')
            volume = candidate.volume()
            if not math.isfinite(volume) or volume == 0:
                raise ValueError('Заполненная оболочка имеет нулевой или неопределённый объём.')
            if volume < 0:
                candidate.topology.flipOrientation()
            volumes.append(abs(volume))
            group = labels[i]
            if rings and plane is None:
                mapping = mm.FaceMap()
                operands[group].addMesh(candidate, outFmap=mapping)
                for face in patch:
                    hidden_faces[group].autoResizeSet(mapping[face])
            else:
                operands[group].addMesh(candidate)
        del bodies, templates
        audit['interior_only_triangles'] = sum(faces.count() for faces in hidden_faces)
        assembly = _combine(operands, mm)
        if overlaps:
            tracker.update(32, 'Объединение тел с закрытым основанием')
            surfaces = []
            for part, size, hidden in zip(operands, group_sizes, hidden_faces):
                if size > 1:
                    part = _exact(part, 'union', mm, folder, deadline, interior_only_faces=hidden)
                surfaces.append(part)
            result = _combine(surfaces, mm)
        else:
            result = assembly
        after = diagnostics(result, mm)
        if overlaps and after['closed'] and after['topology_valid'] and 0 < after['self_intersecting_faces'] <= 256:
            # Exact intersections closer than a float32 ULP can coincide in
            # Blender coordinates. Bound any local repair and keep all handles.
            result, after = _repair_boolean_contacts(assembly, result, after, mm, settings, tracker, audit,
                                                     report['acceleration'], deadline)
        if not valid(after):
            audit['candidate'] = after
            raise ValueError('Объединение оснований не прошло проверку замкнутости и пересечений.')
        if overlaps:
            slack = 5e-5*sum(volumes)
            if not max(volumes)-slack <= after['signed_volume_mm3'] <= sum(volumes)+slack:
                raise ValueError('Объём результата расходится с объёмами тел.')
            if 'fidelity' not in audit:
                audit['fidelity'] = surface_fidelity(assembly, result, mm, settings.quality_mm, report['acceleration'])
            if not audit['fidelity']['accepted']:
                raise ValueError('Объединение рельефа вышло за допуск.')
            report['surface_union'] = {'accepted': True, 'method': 'relief_winding_union', 'components': n}
        report['algorithm'] = 'surface_solid_union' if overlaps else 'surface_repair' if n == 1 else 'closed_components_preserved'
        audit.update(accepted=True, method='cgal_winding_union' if overlaps else 'independent_backs')
        if audit['interior_only_triangles']:
            audit['interior_cap_faces_on_result'] = 0
        holes = {'holes_before': info['boundary_loops'], 'filled': info['boundary_loops'], 'holes_after': 0,
                 'closed_after': True, 'skipped': 0, 'rejected': 0, 'pending_local_fix': 0,
                 'accepted_with_local_fix': 0, 'details': audit['details'], 'elapsed_seconds': time.monotonic()-started}
        return assembly, result, after, holes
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
