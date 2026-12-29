"""Bounded proposals on a private copy of the last verified solid."""
import math
import time

import numpy as np

from .adaptive import check_deadline
from .canonical import signature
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
        if len(centers) >= 32:
            return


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
        if hit['distance_mm'] > 2*q or used.intersection(faces[face]):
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
                if normal.length() < .005*q*q or mm.dot(normal, old_normal) <= 0:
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
    if patch.count() > 4096 or patch.count() == mesh.topology.numValidFaces():
        raise ValueError('not_a_local_patch')
    outside = mesh.topology.getValidFaces()-patch
    fixed = mm.getIncidentVerts(mesh.topology, outside)
    log['patch_faces'] = patch.count()
    params = mm.RemeshSettings()
    params.region, params.frozenBoundary, params.packMesh = patch, True, False
    params.maxEdgeSplits = min(1024, patch.count()*4)
    params.targetEdgeLen = max(q, math.sqrt(mesh.area(patch)/patch.count()))
    params.finalRelaxIters = 0
    params.progressCallback = lambda _: time.monotonic() < deadline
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
        if distances.max() > 2*q:
            raise ValueError('patch_too_far')
        for i, p in zip(free, near):
            trial.points[mm.VertId(int(i))] = mm.Vector3f(*p)
    trial.invalidateCaches()
    for f in trial.topology.getValidFaces()-outside:
        if trial.dirDblArea(f).length() < .005*q*q:
            raise ValueError('degenerate_patch')
    trial.pack()
    return trial


def improve(source, mesh, info, mm, q, acceleration, deadline, audit, *, grid_seconds=0.):
    """A proposal can never overwrite the best closed mesh until remeasured."""
    from .engine import diagnostics, same_closed_surface_topology, valid
    surface = audit['surface']
    if surface['accepted'] or not surface.get('regions') or surface['max_mm'] > 2*q:
        return mesh, info
    if mesh.topology.faceSize() != mesh.topology.numValidFaces() or mesh.topology.numValidVerts() != len(mesh.points.vec_):
        mesh = mm.Mesh(mesh)
        mesh.pack()
    logs = audit.setdefault('rounds', [])
    seen = set()
    baseline_volume = info['signed_volume_mm3']
    slack = min(.02*baseline_volume, q*mesh.area())
    remesh = False
    for attempt in range(4+int(grid_seconds > 0)):
        if time.monotonic() >= deadline or surface['accepted']:
            break
        # At most three insertions in a lineage, then one fixed-rim remesh.
        voxel = remesh and grid_seconds > 0
        if remesh and not voxel:
            break
        remesh = attempt == 3 or bool(logs and logs[-1].get('reason'))
        log = dict(op='OP-9' if voxel else 'OP-7' if remesh else 'OP-6', before_mm=surface['max_mm'], accepted=False)
        logs.append(log)
        try:
            if voxel:
                from .patch_grid import proposal
                stop = min(time.monotonic()+grid_seconds, deadline)
                log['budget_seconds'] = grid_seconds
                trial = proposal(mesh, source, surface['regions'], mm, q, log, stop)
                check_deadline(stop)
            elif remesh:
                trial = _remesh(mesh, source, surface['regions'], mm, q, log, deadline)
            else:
                trial = _split(mesh, surface['regions'], mm, q, log)
            check_deadline(deadline)
            digest, _ = signature(trial)
            if digest in seen:
                break
            seen.add(digest)
            checked = diagnostics(trial, mm)
            if (not valid(checked) or not same_closed_surface_topology(info, checked) or not indexable(trial, mm)
                    or mm.findCloseVertices(trial, 0.).any()
                    or abs(checked['signed_volume_mm3']-baseline_volume) > slack):
                raise ValueError('topology_or_volume')
            measurement = {}
            verdict = measure(source, trial, mm, q, acceleration, measurement, deadline)
            log.update(after_mm=verdict.max_mm, sha256=digest)
            if (verdict.max_mm, measurement['over_count']) >= (surface['max_mm'], surface['over_count']):
                raise ValueError('no_progress')
            log.update(accepted=True, previous_regions=surface['regions'])
            surface = audit['surface'] = measurement
            mesh, info = trial, checked
        except (ValueError, RuntimeError, MemoryError, TimeoutError, IndexError, np.linalg.LinAlgError) as exc:
            log['reason'] = str(exc)
        if voxel:
            break
    return mesh, info
