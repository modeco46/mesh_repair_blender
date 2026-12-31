"""Bounded proposals on a private copy of the last verified solid."""
import math

import numpy as np

from .adaptive import check_deadline
from .work import capacity, limit, step
from .measure import measure
from .policy import DoubleTree
from .transfer import indexable


def _sites(regions, q):
    centers = []
    for hit in regions:
        p = np.array(hit['point_mm'])
        if any(np.linalg.norm(p-c) <= 2*q for c in centers):
            continue
        centers.append(p)
        yield hit


def _split(mesh, regions, mm, q, log):
    """Insert support points. Never move the old corners of a bridge."""
    from meshlib import mrmeshnumpy as mn
    vertices, faces = mn.getNumpyVerts(mesh), mn.getNumpyFaces(mesh.topology)
    trial = mm.Mesh(mesh)
    used = set()
    log['insertions'] = []
    for hit in _sites(regions, q):
        reverse = hit['direction'] == 'exterior_to_result'
        face = hit['target_face'] if reverse else hit['face']
        h = hit.get('step_mm', q)
        if hit['distance_mm'] > 2*h or used.intersection(faces[face]):
            continue
        xyz = np.asarray(hit['point_mm'] if reverse else hit['projection_mm'])
        abc = vertices[faces[face]]
        if reverse:
            xy = np.asarray(hit['projection_mm'])
            uv = np.linalg.lstsq((abc[1:]-abc[0]).T, xy-abc[0], rcond=None)[0]
            weights = np.r_[1-uv.sum(), uv]
        else:
            weights = np.array(hit['barycentric'])
        if weights.min() < -1e-6 or np.sum(weights > 1e-6) < 2:
            continue
        pos = mm.Vector3f(*xyz)
        old = mm.FaceId(face)
        touched = [old]
        new = trial.topology.faceSize()
        if weights.min() <= 1e-6:
            i, j = faces[face][weights > 1e-6]
            e = trial.topology.findEdge(mm.VertId(int(i)), mm.VertId(int(j)))
            if not e.valid():
                continue
            touched = [trial.topology.left(e), trial.topology.right(e)]
            if not all(f.valid() for f in touched):
                continue
            added = trial.topology.dest(trial.splitEdge(e, pos))
        else:
            added = trial.splitFace(old, pos)
        for f in touched:
            used.update(map(int, mesh.topology.getTriVerts(f)))
        # Children can appear in either order in MeshLib. Check them against
        # the original face that shares the unmodified edge.
        children = []
        for f in touched + [mm.FaceId(i) for i in range(new, trial.topology.faceSize())]:
            corners = set(map(int, trial.topology.getTriVerts(f)))
            parent = max(touched, key=lambda p: len(corners.intersection(map(int, mesh.topology.getTriVerts(p)))))
            children.append((f, mesh.dirDblArea(parent)))
        # A projection onto a neighbouring wall can lie outside a thin
        # triangle. Backtrack along the projection segment without moving
        # any original vertex. Validate the actual rounded child normals.
        origin = np.asarray(hit['projection_mm'] if reverse else hit['point_mm'])
        for fraction in (1., .75, .5, .25, .125, .0625):
            if fraction < 1.:
                trial.points[added] = mm.Vector3f(*(origin + fraction*(xyz-origin)))
            for child, old_normal in children:
                normal = trial.dirDblArea(child)
                if normal.length() < .005*h*h or mm.dot(normal, old_normal) <= 0:
                    break
            else:
                break
        else:
            raise ValueError('split_area_or_flip')
        log['insertions'].append(dict(face=face, position_mm=list(trial.points[added]), fraction=fraction))
    if not log['insertions']:
        raise ValueError('no_unambiguous_split')
    trial.invalidateCaches()
    return trial


def _remesh(mesh, reference, regions, mm, q, log, deadline):
    """Constrained patch retriangulation. The complement and its rim are immutable."""
    from meshlib import mrmeshnumpy as mn
    trial = mm.Mesh(mesh)
    patch = mm.FaceBitSet()
    for hit in _sites(regions, q):
        patch.autoResizeSet(mm.FaceId(hit['face'] if hit['direction'] == 'result_to_input' else hit['target_face']))
    mm.expand(mesh.topology, patch, 1)
    size = mesh.topology.numValidFaces()
    cap = capacity(size)['patch_faces']
    if patch.count() > cap:
        limit('OP-7:patch_faces', patch.count(), cap, 'split_clusters')
        raise ValueError('patch_work_budget')
    area = mesh.area(patch)
    portion = area/max(mesh.area(), 1.e-30)
    log['area_fraction'] = float(portion)
    if patch.count() == size or portion > .5:
        limit('OP-7:area_ppm', portion*1e6, 500000, 'layer_check')
        raise ValueError('not_a_local_patch')
    outside = mesh.topology.getValidFaces()-patch
    fixed = mm.getIncidentVerts(mesh.topology, outside)
    log['patch_faces'] = patch.count()
    params = mm.RemeshSettings()
    params.region, params.frozenBoundary, params.packMesh = patch, True, False
    params.maxEdgeSplits = min(cap, patch.count()*4)
    params.targetEdgeLen = max(q, .65*math.sqrt(area/patch.count()))
    params.finalRelaxIters = 0
    mm.remesh(trial, params)
    check_deadline(deadline)
    if (outside-trial.topology.getValidFaces()).any() or (fixed-trial.topology.getValidVerts()).any():
        raise ValueError('rim_removed')
    def ids(bits):
        return np.flatnonzero(mn.getNumpyBitSet(bits))
    keep = ids(fixed)
    coords = mn.getNumpyVerts(trial)
    unchanged = ids(outside)
    if (not np.array_equal(coords[keep], mn.getNumpyVerts(mesh)[keep]) or not np.array_equal(
            mn.getNumpyFaces(trial.topology)[unchanged], mn.getNumpyFaces(mesh.topology)[unchanged])):
        raise ValueError('rim_changed')
    free = ids(trial.topology.getValidVerts()-fixed)
    if len(free):
        distances, _, near = DoubleTree(reference).query(coords[free])
        if not np.isfinite(distances).all():
            raise ValueError('patch_projection_failed')
        log['max_projection_mm'] = float(distances.max())
        for i, p in zip(free, near):
            trial.points[mm.VertId(int(i))] = mm.Vector3f(*p)
    trial.invalidateCaches()
    for f in trial.topology.getValidFaces()-outside:
        if trial.dirDblArea(f).length() < .005*q*q:
            raise ValueError('degenerate_patch')
    trial.pack()
    return trial


def _face(hit):
    return hit['target_face'] if hit['direction'] == 'exterior_to_result' else hit['face']


def _steps(mesh, vertices, faces, ids, scores, mm, q):
    """Use the 1-ring for curvature. A single triangle always has a constant normal."""
    edges = [mm.EdgeId() for _ in range(3)]
    result = {}
    for i in ids:
        face = _face(scores[i][0])
        mesh.topology.getTriEdges(mm.FaceId(face), *edges)
        ring = [face]+[int(mesh.topology.right(e)) for e in edges if mesh.topology.right(e).valid()]
        result[i] = step(vertices[faces[ring]], q)
    return result


def _groups(hits, q, budget):
    """Fixed spatial identities outlive face renumbering when a trial is packed."""
    from scipy.spatial import cKDTree
    points = np.asarray([r['point_mm'] for r in hits])
    tree = cKDTree(points)
    seen = np.zeros(len(points), bool)
    keep = []
    for i, point in enumerate(points):
        if not seen[i]:
            keep.append(i)
            seen[tree.query_ball_point(point, 2*q)] = True
    if len(keep) > budget:
        limit('regional:clusters', len(keep), budget, 'best_closed_candidate')
    return cKDTree(points[keep[:budget]])


def _scores(surface, centers, q):
    scores = {}
    hits = surface.get('regions', [])
    if hits:
        dist, ids = centers.query([h['point_mm'] for h in hits])
        for hit, d, i in zip(hits, dist, ids):
            key = int(i) if d <= 2*q else -1
            scores.setdefault(key, []).append(hit)
    return scores


def _cost(items):
    return (max((float(h['distance_mm']) for h in items), default=0.), len(items))


def improve(source, mesh, info, mm, q, acceleration, deadline, audit, *, grid_seconds=0.):
    """Try independent clusters in batches and keep only remeasured improvements."""
    from meshlib import mrmeshnumpy as mn
    from .engine import diagnostics, same_closed_surface_topology, valid
    surface = audit['surface']
    if surface['accepted'] or not surface.get('regions'):
        return mesh, info
    if mesh.topology.faceSize() != mesh.topology.numValidFaces() or mesh.topology.numValidVerts() != len(mesh.points.vec_):
        mesh = mm.Mesh(mesh)
        mesh.pack()
    logs = audit.setdefault('rounds', [])
    baseline_volume = info['signed_volume_mm3']
    slack = min(.02*baseline_volume, q*mesh.area())
    budget = capacity(info['triangles'])
    centers = _groups(surface['regions'], q, budget['clusters'])
    scores = _scores(surface, centers, q)
    # Three insertions per lineage. A failed split advances only that region.
    advance = set()
    ops = ['OP-6']*3+['OP-7', 'OP-10']
    if grid_seconds > 0:
        ops.append('OP-9')
    for op in ops:
        if surface['accepted']:
            break
        pending = [sorted(i for i in scores if i >= 0 and (op != 'OP-6' or i not in advance))]
        # Bound costly whole-mesh copies on adversarial batches. On independent
        # geometry every site in the batch shares one measurement.
        remaining = 1+2*math.ceil(math.log2(centers.n))
        while pending and not surface['accepted']:
            ids = [i for i in pending.pop() if i in scores]
            if not ids:
                continue
            if remaining <= 0:
                limit(op+':subdivisions', len(pending)+1, 0, 'next_operation')
                break
            remaining -= 1
            hits = [scores[i][0] for i in ids]
            vertices, faces = mn.getNumpyVerts(mesh), mn.getNumpyFaces(mesh.topology)
            steps = _steps(mesh, vertices, faces, ids, scores, mm, q)
            if op == 'OP-6':
                far = {i for i, hit in zip(ids, hits) if hit['distance_mm'] > 2*steps[i]}
                advance.update(far)
                ids = [i for i in ids if i not in far]
                if not ids:
                    continue
                hits = [dict(scores[i][0], step_mm=steps[i]) for i in ids]
            h = float(np.median([steps[i] for i in ids]))
            log = dict(op=op, clusters=len(ids), step_mm=h, before_mm=surface['max_mm'], accepted=False)
            logs.append(log)
            try:
                check_deadline(deadline)
                if op == 'OP-9':
                    from .patch_grid import proposal
                    if len(hits)*12**3 > budget['local_grid_cells']:
                        limit('OP-9:cells', len(hits)*12**3, budget['local_grid_cells'], 'split_clusters')
                        raise ValueError('grid_work_budget')
                    trial = proposal(mesh, source, hits, mm, h, log, deadline)
                elif op == 'OP-10':
                    from .layers import peel
                    patch = mm.FaceBitSet()
                    for hit in hits:
                        patch.autoResizeSet(mm.FaceId(_face(hit)))
                    mm.expand(mesh.topology, patch, 1)
                    trial = peel(mesh, patch, mm, h, log)
                elif op == 'OP-7':
                    trial = _remesh(mesh, source, hits, mm, h, log, deadline)
                else:
                    trial = _split(mesh, hits, mm, h, log)
                checked = diagnostics(trial, mm)
                if (not valid(checked) or not same_closed_surface_topology(info, checked) or not indexable(trial, mm)
                        or mm.findCloseVertices(trial, 0.).any()
                        or abs(checked['signed_volume_mm3']-baseline_volume) > slack):
                    raise ValueError('topology_or_volume')
                measurement = {}
                verdict = measure(source, trial, mm, q, acceleration, measurement, deadline)
                current = _scores(measurement, centers, q)
                log.update(after_mm=verdict.max_mm, local_verdicts=[])
                better = set()
                for i in sorted(scores.keys() | current.keys()):
                    before, after = _cost(scores.get(i, ())), _cost(current.get(i, ()))
                    if after > before:
                        raise ValueError('regional_regression')
                    if i in ids:
                        if after < before:
                            better.add(i)
                        log['local_verdicts'].append(dict(cluster=i, before_mm=before[0], after_mm=after[0],
                                                          improved=after < before))
                if not better or verdict.max_mm > surface['max_mm'] or (
                        surface['over_count'] > len(surface['regions']) and
                        measurement['over_count'] >= surface['over_count'] and verdict.max_mm >= surface['max_mm']):
                    raise ValueError('no_progress')
                log.update(accepted=True)
                surface = audit['surface'] = measurement
                mesh, info, scores = trial, checked, current
                if op == 'OP-6':
                    advance.update(set(ids)-better)
            except (ValueError, RuntimeError, MemoryError, TimeoutError, IndexError, np.linalg.LinAlgError) as exc:
                log['reason'] = str(exc)
                if isinstance(exc, (MemoryError, TimeoutError)):
                    return mesh, info
                if len(ids) > 1 and str(exc) not in ('no_progress', 'no_grid_site', 'no_unambiguous_split', 'no_redundant_layer'):
                    half = len(ids)//2
                    pending.extend((ids[half:], ids[:half]))
                elif op == 'OP-6':
                    advance.update(ids)
    return mesh, info
