"""Transactional, bounded filling of simple boundary loops before voxelization."""
import time
import numpy as np

from .collisions import region_collisions


def patch_collisions(before, candidate, patch, mm):
    """Check changed faces and their spatial neighbours, including moved rim faces.

    The region contains every triangle whose box overlaps the box of the edits.
    Thus any new intersection has both operands in the region. Using the SDK's
    self-collision query preserves its handling of shared edges/vertices.
    """
    from meshlib import mrmeshnumpy as mn
    old_v, new_v = mn.getNumpyVerts(before), mn.getNumpyVerts(candidate)
    old_f, new_f = mn.getNumpyFaces(before.topology), mn.getNumpyFaces(candidate.topology)
    changed_v = np.ones(len(new_v), dtype=bool)
    n = min(len(old_v), len(new_v))
    changed_v[:n] = np.any(old_v[:n] != new_v[:n], axis=1)
    changed_f = np.ones(len(new_f), dtype=bool)
    n = min(len(old_f), len(new_f))
    changed_f[:n] = np.any(old_f[:n] != new_f[:n], axis=1)
    changed_f |= np.any(changed_v[new_f], axis=1)
    affected = (mn.faceBitSetFromBools(changed_f) | patch) & candidate.topology.getValidFaces()
    ids = np.fromiter((int(f) for f in affected), dtype=np.int32, count=affected.count())
    if not len(ids):
        return mm.FaceBitSet()
    points = new_v[new_f[ids]]
    lo, hi = points.min(axis=(0, 1)), points.max(axis=(0, 1))
    margin = max(1., float(np.abs(points).max())) * np.finfo(np.float32).eps * 8
    # Test vertex coordinates once per axis. A triangle is separated from the
    # edit box only when all three vertices are on one side of the same plane.
    nearby = np.ones(len(new_f), dtype=bool)
    a, b, c = new_f.T
    for axis in range(3):
        above = new_v[:, axis] >= lo[axis]-margin
        below = new_v[:, axis] <= hi[axis]+margin
        nearby &= (above[a] | above[b] | above[c]) & (below[a] | below[b] | below[c])
    region = mn.faceBitSetFromBools(nearby) & candidate.topology.getValidFaces()
    hits = region_collisions(candidate, region, mm)
    if hits is not None:
        return hits & affected
    return mm.findSelfCollidingTrianglesBS(mm.MeshPart(candidate, region)) & affected


def planar_boundary(mesh, mm, loop, points, quality_mm):
    # A latitude on a sphere is also planar. Look for a supporting plane or
    # a short rim bounded entirely by perpendicular side walls (e.g. a box lid).
    centered = points-points.mean(axis=0)
    _, singular, axes = np.linalg.svd(centered, full_matrices=False)
    if len(singular) < 2 or singular[1] < 1e-10:
        return False
    normal = axes[-1]
    if np.max(np.abs(centered @ normal)) > max(1e-6, quality_mm*.001):
        return False
    perpendicular_walls = True
    for edge in loop:
        face = mesh.topology.right(edge)
        if face.valid():
            n = mesh.normal(face)
            values = np.array([n.x, n.y, n.z], float)
            length = np.linalg.norm(values)
            if length and abs(values @ normal)/length > 1-1e-6:
                return True
            if not length or abs(values @ normal)/length > 1e-5:
                perpendicular_walls = False
        else:
            perpendicular_walls = False
    return perpendicular_walls


def coplanar_groups(mesh, loops, mm, quality, max_edges):
    """Find rims on one supported plane of the same body, e.g. the two lips of a tube."""
    from meshlib import mrmeshnumpy as mn
    if not 2 <= len(loops) <= 256 or mm.MeshComponents.getNumComponents(mm.MeshPart(mesh)) != 1:
        return []
    vertices = mn.getNumpyVerts(mesh)
    groups = []
    for index, edge in enumerate(loops):
        loop = mm.trackRightBoundaryLoop(mesh.topology, edge)
        if not 3 <= len(loop) <= max_edges:
            continue
        ids = [int(mesh.topology.org(e)) for e in loop]
        points = vertices[ids]
        if len(set(ids)) != len(ids) or not planar_boundary(mesh, mm, loop, points, quality):
            continue
        # Equal supporting planes, not merely parallel planes on opposite sides.
        origin = points.mean(axis=0)
        centered = points-origin
        normal = np.linalg.svd(centered, full_matrices=False)[2][-1]
        precision = min(quality*.001, 4*np.finfo(np.float32).eps*max(1., np.abs(points).max()))
        area_vector = .5*np.cross(centered, np.roll(centered, -1, axis=0)).sum(axis=0)
        for group in groups:
            if (abs(normal @ group['normal']) > 1-1e-8 and
                    np.max(np.abs((points-group['origin']) @ group['normal'])) <= precision):
                break
        else:
            group = {'origin': origin, 'normal': normal, 'indices': [], 'area_vector': np.zeros(3)}
            groups.append(group)
        group['indices'].append(index)
        group['area_vector'] += area_vector
    return [group for group in groups if len(group['indices']) > 1]


def fill_planar_group(mesh, edges, expected_area, max_faces, mm, *, projection=None):
    from meshlib import mrmeshnumpy as mn
    candidate = mm.Mesh(mesh)
    if projection is not None:
        # Compute connectivity on an exactly planar copy of a float32 rim.
        # Dropping the dominant normal axis is one-to-one on its fitted plane.
        ids, axis, offset = projection
        for v in ids:
            point = list(mesh.points[v])
            point[axis] = offset
            candidate.points[v] = mm.Vector3f(*point)
        candidate.invalidateCaches()
    mm.fillContours2D(candidate, mm.std_vector_Id_EdgeTag(edges))
    if projection is not None:
        for v in ids:
            candidate.points[v] = mesh.points[v]
        candidate.invalidateCaches()
    patch = candidate.topology.getValidFaces() - mesh.topology.getValidFaces()
    # Opposite rim windings subtract the bore area. Capping each ring with a
    # separate disk would add those areas and turn a through-hole into a plug.
    if (not 0 < patch.count() <= max_faces or expected_area <= 0 or
            not np.isclose(candidate.area(patch), expected_area, rtol=2e-5, atol=0) or
            candidate.topology.findNumHoles() != mesh.topology.findNumHoles()-len(edges) or
            not candidate.topology.checkValidity() or
            not np.array_equal(mn.getNumpyVerts(candidate), mn.getNumpyVerts(mesh)) or
            patch_collisions(mesh, candidate, patch, mm).count()):
        raise ValueError('Площадь, границы или пересечения совместной заплатки не прошли проверку.')
    return candidate, patch.count()


def _fixed_rim_retry(work, edge, edges, mm, job, deadline):
    """Recover a failed curved fill without moving existing vertices or smoothing."""
    from meshlib import mrmeshnumpy as mn
    from .adaptive import retry, check_deadline
    with retry(job, 'fixed_rim', deadline) as (attempt, stop):
        if attempt is None:
            return None
        try:
            alternative = mm.Mesh(work)
            params = mm.FillHoleParams()
            params.metric = mm.getUniversalMetric(alternative)
            mm.fillHole(alternative, edge, params)
            check_deadline(stop)
            patch = alternative.topology.getValidFaces()-work.topology.getValidFaces()
            if (patch.count() != edges-2 or alternative.topology.findNumHoles() != work.topology.findNumHoles()-1
                    or not alternative.topology.checkValidity()
                    or not np.array_equal(mn.getNumpyVerts(alternative), mn.getNumpyVerts(work))
                    or patch_collisions(work, alternative, patch, mm).any()):
                attempt['reason'] = 'unsafe_patch'
                return None
            check_deadline(stop)
            attempt.update(accepted=True, patch_triangles=patch.count())
            return alternative
        except (TimeoutError, RuntimeError, ValueError, MemoryError) as exc:
            attempt['reason'] = str(exc)
            return None


def _batch_small_rims(mesh, mm, loops, excluded, diameter_limit, deadline, report):
    """Triangulate short, disjoint rims on one copy. Keep the serial path for all other edits."""
    from meshlib import mrmeshnumpy as mn
    start = time.monotonic()
    if len(loops)-len(excluded) < 8 or start >= deadline:
        return mesh
    vertices = mn.getNumpyVerts(mesh)
    used = set()
    rims = {}
    for i, edge in enumerate(loops):
        if i in excluded or mesh.topology.left(edge).valid():
            continue
        if i % 128 == 0 and time.monotonic() >= deadline:
            return mesh
        loop = mm.trackRightBoundaryLoop(mesh.topology, edge)
        if len(loop) not in (3, 4):
            continue
        ids = [int(mesh.topology.org(e)) for e in loop]
        if len(set(ids)) != len(ids) or not used.isdisjoint(ids):
            continue
        points = vertices[ids]
        if np.linalg.norm(np.ptp(points, axis=0)) > diameter_limit:
            continue
        used.update(ids)
        rims[i] = ids
    if len(rims) < 8:
        return mesh
    audit = report['batch_small_rims'] = {'attempted': len(rims), 'filled': 0}
    try:
        for _ in range(2):
            if not rims or time.monotonic() >= deadline:
                return mesh
            candidate = mm.Mesh(mesh)
            edges = mm.std_vector_Id_EdgeTag()
            for i in rims:
                edges.append(loops[i])
            params = mm.FillHoleParams()
            params.smoothBd = False
            mm.fillHoles(candidate, edges, params)
            patch = candidate.topology.getValidFaces() - mesh.topology.getValidFaces()
            if (patch.count() != sum(len(ids)-2 for ids in rims.values())
                    or not candidate.topology.checkValidity()
                    or candidate.topology.findNumHoles() != mesh.topology.findNumHoles()-len(rims)
                    or not np.array_equal(mn.getNumpyVerts(candidate), vertices)):
                audit['reason'] = 'unexpected_triangulation'
                return mesh
            # Every triangle must use just the vertices of one original rim.
            # Test all new faces together, including contacts between patches.
            owner = np.full(len(vertices), -1, dtype=np.int32)
            for i, ids in rims.items():
                owner[ids] = i
            added = np.fromiter((int(f) for f in patch), dtype=np.intp, count=patch.count())
            faces = mn.getNumpyFaces(candidate.topology)[added]
            labels = owner[faces]
            if (np.any(labels < 0) or not np.all(labels == labels[:, :1])
                    or any(not candidate.topology.left(loops[i]).valid() for i in rims)):
                audit['reason'] = 'mixed_contours'
                return mesh
            points = vertices[faces]
            normals = np.cross(points[:, 1]-points[:, 0], points[:, 2]-points[:, 0])
            invalid = ~np.any(normals != 0, axis=1)
            hits = mm.findSelfCollidingTrianglesBS(mm.MeshPart(candidate)) & patch
            if hits.any():
                invalid |= np.isin(added, [int(f) for f in hits])
            if invalid.any():
                # Rebuild only the safe subset from the untouched mesh. Leave
                # ambiguous holes to the existing per-rim validation and retry.
                for i in np.unique(labels[invalid, 0]):
                    rims.pop(int(i))
                continue
            audit['filled'] = len(rims)
            report['filled'] += len(rims)
            report['details'].append({'method': 'fixed_rim_batch', 'holes': [i+1 for i in rims],
                                      'accepted': True, 'patch_triangles': patch.count()})
            excluded.update(rims)
            return candidate
    except (RuntimeError, ValueError, MemoryError) as exc:
        audit['reason'] = str(exc)
    finally:
        audit['elapsed_seconds'] = time.monotonic()-start
    return mesh


def fill_simple_holes(mesh, mm, quality_mm, progress=lambda value: None, emit=lambda text: None,
                      max_diameter_mm=10.0, max_boundary_edges=2048,
                      max_patch_faces=50000, time_budget_seconds=60.0,
                      defer_intersections=False, *, job=None):
    """Defer colliding patches only when the caller owns repair/rollback."""
    from meshlib import mrmeshnumpy as mn
    started = time.monotonic()
    from .work import limit
    work = mesh  # Every patch is tried on a private copy below.
    # Independent tiny holes are batched first. Each remaining single
    # trial costs one copy of the current solid, even for one triangle.
    n = mesh.topology.numValidFaces()
    copies = max(8, min(2048, 36_000_000//max(1, n))) if time_budget_seconds > 0 else 0
    deadline = float('inf') if copies else started
    loops = list(mesh.topology.findHoleRepresentiveEdges())
    report = {'holes_before': len(loops), 'filled': 0, 'rejected': 0, 'skipped': 0,
              'max_diameter_mm': max_diameter_mm, 'max_boundary_edges': max_boundary_edges,
              'max_patch_faces': max_patch_faces, 'time_budget_seconds': time_budget_seconds,
              'pending_local_fix': 0, 'accepted_with_local_fix': 0,
              'patch_self_intersecting_faces': 0, 'details': []}
    target_edge = max(2*quality_mm, .05)
    grouped = set()
    spent = 0
    report['copy_budget'] = copies
    for group in coplanar_groups(mesh, loops, mm, quality_mm, max(max_boundary_edges, max_patch_faces+2)):
        indices = group['indices']
        grouped.update(indices)  # Never replace a failed ring-shaped cap with separate disks.
        area = float(np.linalg.norm(group['area_vector']))
        item = {'holes': [i+1 for i in indices], 'method': 'joint_planar_contours', 'expected_area_mm2': area}
        report['details'].append(item)
        if spent >= copies:
            limit('holes:copies', spent+1, copies, 'per_body_capping')
            report['skipped'] += len(indices)
            item['reason'] = 'hole_fill_work_budget'
            continue
        try:
            spent += 1
            work, count = fill_planar_group(work, [loops[i] for i in indices], area, max_patch_faces, mm)
            report['filled'] += len(indices)
            item.update(accepted=True, patch_triangles=count)
        except (RuntimeError, ValueError) as exc:
            item.update(reason='planar_group_rejected', detail=str(exc))
            report['rejected'] += len(indices)
    if max_boundary_edges >= 4 and max_patch_faces >= 2:
        work = _batch_small_rims(work, mm, loops, grouped, min(target_edge, max_diameter_mm),
                                deadline, report)
    for index, edge in enumerate(loops):
        if index in grouped:
            continue
        progress(index/max(1, len(loops)))
        item = {'hole': index+1}
        report['details'].append(item)
        if spent >= copies:
            limit('holes:copies', spent+1, copies, 'per_body_capping')
            report['skipped'] += sum(i not in grouped for i in range(index, len(loops)))
            item['reason'] = 'hole_fill_work_budget'
            break
        # Accepted edits do not pack/reindex the mesh. A previous patch may have
        # closed a touching loop too; check its representative before proceeding.
        if work.topology.left(edge).valid():
            item['reason'] = 'already_closed'
            continue
        spent += 1
        loop = mm.trackRightBoundaryLoop(work.topology, edge)
        if len(loop) > max_boundary_edges:
            # The general metric fill is expensive on long rims. For a
            # single supported planar opening use the linear-size 2D lid.
            item.update(method='long_planar_rim', boundary_edges=len(loop))
            if len(loops) == 1 and len(loop) <= max_patch_faces+2:
                try:
                    from .layered_relief import projected_cap
                    points = np.array([list(work.orgPnt(e)) for e in loop])
                    if not planar_boundary(work, mm, loop, points, quality_mm):
                        raise ValueError('unsupported_plane')
                    normal = np.linalg.svd(points-points.mean(axis=0), full_matrices=False)[2][-1]
                    candidate, patch = projected_cap(work, normal, mm)
                    if patch_collisions(work, candidate, patch, mm).count():
                        raise ValueError('patch_collision')
                except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
                    item['detail'] = str(exc)
                else:
                    work = candidate
                    report['filled'] += 1
                    item.update(accepted=True, patch_triangles=patch.count())
                    continue
            item.update(reason='hole_size_limit', next_route='per_body_capping')
            report['skipped'] += 1
            continue
        ids = [work.topology.org(e) for e in loop]
        if len(ids) < 3 or len(set(map(int, ids))) != len(ids):
            item['reason'] = 'non_simple_boundary'
            report['skipped'] += 1
            continue
        pts = np.asarray([list(work.points[v]) for v in ids], dtype=float)
        diameter = float(np.linalg.norm(np.ptp(pts, axis=0)))
        flat = planar_boundary(work, mm, loop, pts, quality_mm)
        estimated = len(ids)-2 if flat else int(np.ceil(diameter**2 / target_edge**2 * 2))
        item.update(boundary_edges=len(ids), diameter_mm=diameter, estimated_patch_faces=estimated)
        if (diameter > max_diameter_mm and not (flat and len(ids) <= 30)) or estimated > max_patch_faces:
            item['reason'] = 'hole_size_limit'
            report['skipped'] += 1
            continue
        attempt = time.monotonic()
        try:
            # This copy also rolls back modified boundary triangles/coordinates,
            # not merely newly created faces. No partial failed patch can leak.
            candidate = mm.Mesh(work)
            before_holes = candidate.topology.findNumHoles()
            settings = mm.FillHoleNicelySettings()
            settings.triangulateOnly = flat
            item['method'] = 'planar_triangulation' if flat else 'curvature_patch'
            settings.subdivideSettings.maxEdgeLen = target_edge
            settings.subdivideSettings.maxEdgeSplits = min(20000, max_patch_faces//2)
            settings.smoothCurvature = True
            patch = mm.fillHoleNicely(candidate, edge, settings)
            remaining = candidate.topology.findNumHoles()
            if (not patch.count() or remaining >= before_holes or not candidate.topology.checkValidity()
                    or not np.isfinite(mn.getNumpyVerts(candidate)).all()):
                item['reason'] = 'patch_not_closed'
            elif patch.count() > max_patch_faces:
                item['reason'] = 'patch_work_limit'
            else:
                collisions = patch_collisions(work, candidate, patch, mm).count()
                if collisions and not flat:
                    # Smoothing may push a lid through a nearby wall. Try the
                    # original rim again without moving or subdividing it.
                    alternative = mm.Mesh(work)
                    rim = mm.FillHoleNicelySettings()
                    rim.triangulateOnly = True
                    metric = mm.FillHoleParams()
                    metric.metric = mm.getUniversalMetric(alternative)
                    rim.triangulateParams = metric
                    item['curvature_patch_intersections'] = collisions
                    try:
                        cap = mm.fillHoleNicely(alternative, edge, rim)
                        if (cap.count() == len(ids)-2 and alternative.topology.findNumHoles() == before_holes-1
                                and alternative.topology.checkValidity()
                                and np.array_equal(mn.getNumpyVerts(alternative), mn.getNumpyVerts(work))
                                and not patch_collisions(work, alternative, cap, mm).count()):
                            candidate, patch, collisions = alternative, cap, 0
                            remaining = before_holes-1
                            item['method'] = 'fixed_rim_triangulation'
                    except RuntimeError as exc:
                        item['fixed_rim_error'] = str(exc)
                # A planar cap must be a clean triangulation. Crossing a second
                # rim or another part is not a reason to cut the original walls.
                if collisions:
                    item.update(reason='patch_self_intersections', self_intersecting_faces=collisions)
                    report['patch_self_intersecting_faces'] += collisions
                if not collisions or (defer_intersections and not flat):
                    work = candidate
                    item.update(accepted=True, patch_triangles=patch.count())
                    report['filled'] += before_holes-remaining
                    if collisions:
                        item['pending_local_fix'] = True
                        report['pending_local_fix'] += 1
        except RuntimeError as exc:
            item.update(reason='patch_native_error', detail=str(exc))
        if (job is not None and not flat and len(ids)-2 <= max_patch_faces and
                item.get('reason') in {'patch_not_closed', 'patch_native_error', 'patch_work_limit'}):
            alternative = _fixed_rim_retry(work, edge, len(ids), mm, job, deadline)
            if alternative is not None:
                work = alternative
                item.update(accepted=True, method='fixed_rim_retry', patch_triangles=len(ids)-2,
                            first_rejection=item.pop('reason'))
                report['filled'] += 1
        if not item.get('accepted'):
            report['rejected'] += 1
        item['elapsed_seconds'] = time.monotonic()-attempt
    report.update(holes_after=work.topology.findNumHoles(), closed_after=work.topology.isClosed())
    # Only after the lid exists is signed volume a reliable orientation test
    # for an originally open body. All accepted patches own a private mesh.
    if report['filled'] and report['closed_after']:
        from .orientation import orient_closed_components
        report['closed_orientation_corrections'] = orient_closed_components(work, mm)
    report['elapsed_seconds'] = time.monotonic()-started
    progress(1)
    if loops:
        emit(f"Заполнение дыр: {len(loops)} → {report['holes_after']}; принято {report['filled']}, "
             f"отклонено {report['rejected']}, пропущено {report['skipped']}; {report['elapsed_seconds']:.2f} с.")
    return work, report
