"""Bounded, read-only repair trials around folds, intersections, assembly seams and open rims."""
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
    pairs = mm.findSelfCollidingTriangles(mm.MeshPart(mesh, hits))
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
            if not decision.regions:
                continue
            for op in (('OP-6', 'OP-7', 'OP-10') if q else ('OP-7', 'OP-10')):
                h = q or PROBE_MM[-1]
                try:
                    if op == 'OP-10':
                        from .layers import peel
                        from .regions import _face
                        region = mm.FaceBitSet()
                        for hit in decision.regions:
                            region.autoResizeSet(mm.FaceId(_face(hit)))
                        edit = peel(trial, region, mm, h, {})
                    elif op == 'OP-7':
                        edit = _remesh(trial, patch, decision.regions, mm, h, {}, deadline)
                    else:
                        edit = _split(trial, decision.regions, mm, h, {})
                    evaluate(edit, op)
                    if best <= PROBE_MM[0]:
                        break
                except (ValueError, RuntimeError):
                    pass
        except (ValueError, RuntimeError):
            continue
    return dict(required_mm=best if math.isfinite(best) else None, op=operation)


def _closed_trial(patch, mm, kind, deadline, q):
    """Do not infer the Boolean of two whole objects from two open crops."""
    from .engine import valid, diagnostics
    from .measure import measure
    from .folds import unfold
    from .intersections import check
    from .transfer import indexable
    if kind == 'seam':
        bodies = [patch.cloneRegion(part) for part in mm.MeshComponents.getAllComponents(mm.MeshPart(patch))]
        if any(not b.topology.isClosed() or b.volume() <= 0 for b in bodies):
            raise ValueError('open_operand')
        params = mm.UniteManyMeshesParams()
        params.mergeOnFail = params.forceCut = params.useRandomShifts = False
        trial = mm.uniteManyMeshes(mm.std_vector_Mesh_const_ptr(bodies), params)
        op = 'OP-8'
    else:
        trial = unfold(patch, mm, q, {})
        op = 'fold'
        if trial is patch:
            raise ValueError('fold_not_resolved')
    if not valid(diagnostics(trial, mm)) or not indexable(trial, mm) or len(check(trial, {})):
        raise ValueError('topology')
    result = measure(patch, trial, mm, PROBE_MM[0], {'cuda_disabled': True}, {}, deadline, refine=False)
    return dict(required_mm=result.max_mm, op=op)


def _test_rim(mesh, loop, mm, budget):
    """Test a cap inside a two-ring crop. Only the original hole can disappear."""
    from .transfer import indexable
    from .intersections import check
    region = mm.FaceBitSet()
    for e in loop:
        region.autoResizeSet(mesh.topology.right(e))
    mm.expand(mesh.topology, region, 2)
    if region.count() > budget:
        raise ValueError('rim_work_budget')
    crop = mesh.cloneRegion(region)
    crop.pack()
    wanted = (tuple(mesh.orgPnt(loop[0])), tuple(mesh.destPnt(loop[0])))
    edges = [e for e in crop.topology.findLeftBdEdges() if (tuple(crop.orgPnt(e)), tuple(crop.destPnt(e))) == wanted]
    if len(edges) != 1:
        raise ValueError('ambiguous_rim')
    remove = {(tuple(mesh.orgPnt(e)), tuple(mesh.destPnt(e))) for e in loop}
    expected = [p for p in _rim(crop) if p not in remove]
    params = mm.FillHoleParams()
    params.metric = mm.getUniversalMetric(crop)
    count = crop.topology.numValidFaces()
    mm.fillHole(crop, edges[0], params)
    if (crop.topology.numValidFaces() != count+len(loop)-2 or _rim(crop) != expected
            or not crop.topology.checkValidity() or not indexable(crop, mm) or len(check(crop, {}))):
        raise ValueError('cap_not_verified')
    # A pure insertion preserves every original triangle; the missing
    # surface itself has no reference and is never reported as a proof.
    return dict(required_mm=0., op='fixed_rim', faces=count, added=len(loop)-2)


def survey(mesh, mm, hits, deadline, *, q=.02):
    from .folds import ANGLE
    from .work import capacity, limit
    from .compute import component_ids
    from meshlib import mrmeshnumpy as mn
    started = time.monotonic()
    result = dict(samples=[], trials=[], faces=0, complete=False, limits_hit=[])
    n = mesh.topology.numValidFaces()
    caps = capacity(n)
    budget, slots = caps['probe_faces'], caps['clusters']
    cap = caps['sheet_faces']*2
    groups, count = [], 0
    if hits is not None and hits.any():
        if hits.count() > cap:
            limit('probe:hits', hits.count(), cap, 'sample_rims', result)
        else:
            groups, count = clusters(mesh, mm, hits, slots)
            if len(groups) < count:
                limit('probe:clusters', count, slots, 'representative_sample', result)
    rims = mesh.topology.findHoleRepresentiveEdges()
    folds = mesh.findCreaseEdges(math.pi-ANGLE).count()
    labels = None
    if groups and mm.MeshComponents.getNumComponents(mm.MeshPart(mesh)) > 1:
        labels = component_ids(mm.MeshComponents.getAllComponentsMap(mm.MeshPart(mesh))[0])
    tasks = []
    if folds:
        tasks.append(('fold', None))
    for group in groups:
        seam = labels is not None and np.ptp(labels[group]) != 0
        tasks.append(('seam' if seam else 'intersection', group))
    if len(rims):
        free = max(1, slots-len(tasks))
        for i in np.linspace(0, len(rims)-1, min(len(rims), free), dtype=int):
            tasks.append(('rim', rims[int(i)]))
        if len(rims) > free:
            limit('probe:rims', len(rims), free, 'representative_sample', result)
    result.update(clusters=count+len(rims)+int(bool(folds)), selected=len(tasks))
    for kind, group in tasks:
        if time.monotonic() >= deadline:
            result['reason'] = 'time_budget'
            break
        left = budget-result['faces']
        sample = dict(kind=kind, required_mm=None, faces=0)
        try:
            if kind == 'rim':
                loop = mm.trackRightBoundaryLoop(mesh.topology, group)
                rim_cap = min(left, 64+math.isqrt(n))
                if len(loop) > rim_cap:
                    limit('probe:rim_edges', len(loop), rim_cap, 'plane_test_on_repair', result)
                    raise ValueError('large_rim')
                sample.update(_test_rim(mesh, loop, mm, left))
            else:
                if kind == 'fold':
                    size = n
                elif kind == 'seam':
                    bodies = np.isin(labels, np.unique(labels[group]))
                    size = int(bodies.sum())
                else:
                    size = len(group)
                if size > left:
                    limit('probe:'+kind, size, left, 'full_repair', result)
                    raise ValueError('face_budget')
                if kind == 'fold':
                    patch = mm.Mesh(mesh)
                else:
                    if kind == 'seam':
                        region = mn.faceBitSetFromBools(bodies)
                    else:
                        region = mm.FaceBitSet()
                        for face in group:
                            region.autoResizeSet(mm.FaceId(int(face)))
                        mm.expand(mesh.topology, region, 2)
                        if region.count() > left:
                            limit('probe:patch', region.count(), left, 'full_repair', result)
                            raise ValueError('face_budget')
                    patch = mesh.cloneRegion(region)
                sample['faces'] = patch.topology.numValidFaces()
                trial = (_probe(patch, mm, deadline) if kind == 'intersection' else
                         _closed_trial(patch, mm, kind, deadline, q))
                sample.update(trial or {})
                if sample['required_mm'] is None:
                    sample['reason'] = 'local_trial_failed'
        except TimeoutError:
            result['reason'] = 'time_budget'
            break
        except (ValueError, RuntimeError, IndexError, TypeError, np.linalg.LinAlgError) as exc:
            sample['reason'] = str(exc)[:160]
        result['faces'] += sample['faces']
        result['samples'].append(sample)
    samples = result['samples']
    result['complete'] = (len(samples) == result['clusters'] and bool(samples) and not result['limits_hit']
                          and all(s['required_mm'] is not None for s in samples))
    if samples:
        result['trials'] = [_rate(samples, step) for step in PROBE_MM]
    result['elapsed_seconds'] = time.monotonic()-started
    return result


def _rate(samples, q):
    from collections import Counter
    reasons = Counter(s.get('reason') or 'distance' for s in samples
                      if s['required_mm'] is None or s['required_mm'] > q)
    failed = sum(reasons.values())
    return dict(q=q, success_rate=(len(samples)-failed)/len(samples), solved=len(samples)-failed,
                unresolved=failed, reasons=dict(reasons))


def apply(hint, data, settings):
    """A failed crop does not disprove a valid union. Never increase a hard wall limit."""
    from .tolerance_curve import priced_advice, minimum_step
    hint['repair_probe'] = data
    if not data.get('trials'):
        return hint
    floor = minimum_step(hint['physical_floor_mm'])
    limit = min(hint.get('detail_limit_mm') or .5, hint.get('wall_limit_mm') or .5)
    acceptable = [t for t in data['trials'] if t['success_rate'] == 1. and floor <= t['q'] <= limit]
    q = hint.get('surface_mm')
    if q:
        data['at_recommendation'] = sum(s['required_mm'] is not None and s['required_mm'] <= q
                                        for s in data['samples'])/len(data['samples'])
    data['options'] = [_rate(data['samples'], step) for step in sorted({hint[key] for key in
                       ('surface_mm', 'production_option_mm', 'detail_option_mm', 'repair_option_mm')
                       if hint.get(key)} | {settings.quality_mm})]
    # Preserving a rim alone says nothing about a safe decimation scale.
    if (not data['complete'] or hint['status'] != 'recommended'
            or all(s.get('kind') == 'rim' for s in data['samples'])):
        return hint
    if acceptable:
        value = minimum_step(acceptable[0]['q'])
        # A larger step than the verified detail trial needs a separate full test.
        if value <= min(limit, q):
            hint.update(surface_mm=value, reason='repair_probe', label='Пробный ремонт участков')
        elif data['at_recommendation'] < 1.:
            hint.update(status='conflict', reason='repair_floor_conflict', surface_mm=None, repair_option_mm=value)
    elif data['at_recommendation'] < 1.:
        hint.update(status='conflict', reason='repair_floor_conflict', surface_mm=None)
    return priced_advice(hint, settings.quality_mm)
