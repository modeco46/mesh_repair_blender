"""Bounded, read-only repair trials around intra-shell intersections."""
import math
import time
import numpy as np

from .tolerance_curve import PROBE_MM


def clusters(mesh, mm, hits, limit=32):
    from meshlib import mrmeshnumpy as mn
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    # Keep crossing triangles together. Connected components on the
    # halfedge graph alone would split the opposing sheets of each fold.
    indices = np.flatnonzero(mn.getNumpyBitSet(hits))
    f = mn.getNumpyFaces(mesh.topology)[indices]
    v = mn.getNumpyVerts(mesh)
    labels, _ = mm.MeshComponents.getAllComponentsMap(mm.MeshPart(mesh))
    pairs = mm.findSelfCollidingTriangles(mm.MeshPart(mesh, hits), regionMap=labels)
    if not len(pairs):
        return [], 0
    a = np.fromiter((int(p.aFace) for p in pairs), np.int64, len(pairs))
    b = np.fromiter((int(p.bFace) for p in pairs), np.int64, len(pairs))
    ids = np.searchsorted(indices, np.column_stack((a, b)))
    active, inverse = np.unique(ids, return_inverse=True)
    left, right = inverse.reshape(-1, 2).T
    points, remap = np.unique(f[active], return_inverse=True)
    n = len(active)
    x = np.r_[left, np.arange(n).repeat(3)]
    y = np.r_[right, n+remap.ravel()]
    graph = coo_matrix((np.ones(len(x), np.int8), (x, y)), shape=(n+len(points),)*2)
    count, components = connected_components(graph, directed=False)
    order = np.argsort(components[:n], kind='stable')
    groups = np.split(active[order], np.flatnonzero(np.diff(components[order]))+1)
    groups.sort(key=lambda g: (len(g), *v[f[g]].min(axis=(0, 1))))
    choose = np.linspace(0, len(groups)-1, min(len(groups), limit), dtype=int)
    return [indices[groups[i]] for i in choose], count


def _rim(mesh):
    return sorted((tuple(mesh.orgPnt(e)), tuple(mesh.destPnt(e))) for e in mesh.topology.findLeftBdEdges())


def _probe(patch, mm, deadline):
    from .surface_recovery import _cut_contacts
    from .measure import measure
    from .regions import _split, _remesh
    from .transfer import indexable
    hits = mm.findSelfCollidingTrianglesBS(mm.MeshPart(patch))
    if not hits.any():
        return None
    boundary = _rim(patch)
    before = mm.MeshComponents.getNumComponents(mm.MeshPart(patch))
    best, operation = math.inf, None
    # Both cuts are independent of q. Evaluate the new surface once against
    # the whole ladder instead of repeating the same cut sixteen times.
    def evaluate(trial, name):
        nonlocal best, operation
        if (not trial.topology.numValidFaces() or not trial.topology.checkValidity()
                or not indexable(trial, mm) or _rim(trial) != boundary or
                mm.MeshComponents.getNumComponents(mm.MeshPart(trial)) != before or
                mm.findSelfCollidingTriangles(mm.MeshPart(trial), outCollidingPairs=None)):
            return None
        audit = {}
        decision = measure(patch, trial, mm, PROBE_MM[0], {'cuda_disabled': True}, audit,
                           deadline, refine=False, both_sides=True)
        if decision.max_mm < best:
            best, operation = decision.max_mm, name
        return decision

    for expand, movement in ((0, 0.), (1, 0.), (1, PROBE_MM[0]/2)):
        if time.monotonic() >= deadline:
            raise TimeoutError
        try:
            trial = _cut_contacts(patch, mm, hits, expand, movement)
            decision = evaluate(trial, 'OP-5')
            if decision is None:
                continue
            if best <= PROBE_MM[0]:
                break
            q = next((step for step in PROBE_MM if step*2 >= decision.max_mm), None)
            if q is None or not decision.regions:
                continue
            for op in ('OP-6', 'OP-7'):
                try:
                    edit = (_split(trial, decision.regions, mm, q, {}) if op == 'OP-6' else
                            _remesh(trial, patch, decision.regions, mm, q, {}, deadline))
                    evaluate(edit, op)
                    if best <= PROBE_MM[0]:
                        break
                except (ValueError, RuntimeError):
                    pass
        except (ValueError, RuntimeError):
            continue
    return dict(required_mm=best if math.isfinite(best) else None, op=operation)


def survey(mesh, mm, hits, deadline):
    started = time.monotonic()
    result = dict(samples=[], trials=[], faces=0, complete=False)
    if hits is None or not hits.any() or hits.count() > 50000 or started >= deadline:
        result['reason'] = 'no_local_budget'
        return result
    groups, count = clusters(mesh, mm, hits)
    result.update(clusters=count, selected=len(groups))
    for group in groups:
        if time.monotonic() >= deadline or result['faces'] >= 4000:
            break
        if len(group) > 4000-result['faces']:
            continue
        patch = mm.FaceBitSet()
        for face in group:
            patch.autoResizeSet(mm.FaceId(int(face)))
        mm.expand(mesh.topology, patch, 2)
        if patch.count() > 4000-result['faces']:
            continue
        result['faces'] += patch.count()
        try:
            sample = _probe(mesh.cloneRegion(patch), mm, deadline)
        except TimeoutError:
            break
        if sample is not None:
            result['samples'].append(dict(sample, faces=patch.count()))
    samples = result['samples']
    result['complete'] = len(samples) == count and bool(samples)
    if samples:
        for q in PROBE_MM:
            solved = sum(s['required_mm'] is not None and s['required_mm'] <= q for s in samples)
            result['trials'].append(dict(q=q, success_rate=solved/len(samples), unresolved=len(samples)-solved))
    result['elapsed_seconds'] = time.monotonic()-started
    return result


def apply(hint, data, settings):
    """A failed crop does not disprove a valid union. Never increase a hard wall limit."""
    from .tolerance_curve import priced_advice, minimum_step
    hint['repair_probe'] = data
    if not data.get('trials'):
        return hint
    floor = minimum_step(hint['physical_floor_mm'])
    limit = min(hint.get('detail_limit_mm') or .5, hint.get('wall_limit_mm') or .5)
    acceptable = [t for t in data['trials'] if t['success_rate'] >= .95 and floor <= t['q'] <= limit]
    q = hint.get('surface_mm')
    if q:
        data['at_recommendation'] = sum(s['required_mm'] is not None and s['required_mm'] <= q
                                        for s in data['samples'])/len(data['samples'])
    if not data['complete'] or hint['status'] != 'recommended':
        return hint
    if acceptable:
        value = minimum_step(acceptable[0]['q'])
        # A larger step than the verified detail trial needs a separate full test.
        if value <= min(limit, q):
            hint.update(surface_mm=value, reason='repair_probe', label='Пробный ремонт участков')
        elif data['at_recommendation'] < .95:
            hint.update(status='conflict', reason='repair_floor_conflict', surface_mm=None, repair_option_mm=value)
    elif data['at_recommendation'] < .95:
        hint.update(status='conflict', reason='repair_floor_conflict', surface_mm=None)
    return priced_advice(hint, settings.quality_mm)
