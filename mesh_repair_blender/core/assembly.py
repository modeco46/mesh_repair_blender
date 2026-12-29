"""Deterministic broad phase for independent, closed groups of solids."""
from dataclasses import replace
from concurrent.futures import ThreadPoolExecutor
import time

import numpy as np

from .compute import component_ids, cpu_count


def groups(lo, hi, q, max_tests=2_000_000):
    """Sweep expanded boxes. A budget overrun conservatively joins the remainder."""
    axis = np.argmax(np.ptp(lo, axis=0))
    order = np.argsort(lo[:, axis], kind='stable')
    parent = np.arange(len(lo))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return int(i)

    end = np.searchsorted(lo[order, axis], hi[order, axis]+4*q, side='right')
    for start, i in enumerate(order):
        upcoming = order[start+1:end[start]]
        max_tests -= len(upcoming)
        if max_tests < 0:
            return [list(range(len(lo)))]
        if not len(upcoming):
            continue
        close = ((lo[upcoming] <= hi[i]+4*q) & (hi[upcoming]+4*q >= lo[i])).all(axis=1)
        for j in upcoming[close]:
            a, b = root(i), root(j)
            parent[max(a, b)] = min(a, b)
    buckets = {}
    for i in range(len(lo)):
        buckets.setdefault(root(i), []).append(i)
    return list(buckets.values())


def inventory(mesh, mm, q):
    from meshlib import mrmeshnumpy as mn
    mapping, count = mm.MeshComponents.getAllComponentsMap(mm.MeshPart(mesh))
    labels = component_ids(mapping)
    v, f = mn.getNumpyVerts(mesh), mn.getNumpyFaces(mesh.topology)
    lo, hi = np.full((count, 3), np.inf), np.full((count, 3), -np.inf)
    for i in range(0, len(f), 65536):
        tri = v[f[i:i+65536]]
        indices = labels[i:i+65536]
        np.minimum.at(lo, indices, tri.min(axis=1))
        np.maximum.at(hi, indices, tri.max(axis=1))
    sizes = np.bincount(labels, minlength=count)
    order = np.lexsort((sizes, *hi.T[::-1], *lo.T[::-1]))
    order_map = np.empty(count, dtype=np.int32)
    order_map[order] = np.arange(count)
    return order_map[labels], groups(lo[order], hi[order], q), sizes[order]


def isolated(mesh, labels, blocks, mm, settings, folder, deadline, audit):
    """No shared mutable MeshLib objects, CUDA contexts or UI callbacks across jobs."""
    from meshlib import mrmeshnumpy as mn
    from .engine import diagnostics, valid, Progress
    from .surface_union import repair_assembly, surface_fidelity
    from .transfer import indexable
    from .adaptive import check_deadline
    v, f = mn.getNumpyVerts(mesh), mn.getNumpyFaces(mesh.topology)
    # Batch singleton bodies in one native operation even with very many islands.
    singletons = [b[0] for b in blocks if len(b) == 1]
    tasks = [b for b in blocks if len(b) > 1]
    if singletons:
        tasks.append(singletons)
    lookup = np.empty(int(labels.max())+1, np.int32)
    for i, block in enumerate(tasks):
        lookup[block] = i
    task = lookup[labels]
    order = task.argsort(kind='stable')
    slices = np.split(order, np.flatnonzero(np.diff(task[order]))+1)

    def solve(item):
        idx, indices = item
        check_deadline(deadline)
        points, inverse = np.unique(f[indices], return_inverse=True)
        local = mn.meshFromFacesVerts(inverse.reshape(-1, 3).astype(np.int32), v[points])
        checked = diagnostics(local, mm)
        detail = {'acceleration': {'cuda_disabled': settings.disable_cuda}, 'steps': [], 'warnings': []}
        if (valid(checked) and checked['components'] == len(tasks[idx]) and tasks[idx] is singletons
                and indexable(local, mm)):
            return local, dict(method='preserved', size=len(singletons))
        if tasks[idx] is singletons and len(singletons) > 1:
            # Multiple isolated solids, at least one damaged. Work on these separately.
            joined = mm.Mesh()
            operands = []
            has_seams = False
            body_labels = labels[indices]
            by_body = np.argsort(body_labels, kind='stable')
            cuts = np.flatnonzero(np.diff(body_labels[by_body]))+1
            for subset in np.split(by_body, cuts):
                check_deadline(deadline)
                vertices, remap = np.unique(f[indices[subset]], return_inverse=True)
                part = mn.meshFromFacesVerts(remap.reshape(-1, 3).astype(np.int32), v[vertices])
                info = diagnostics(part, mm)
                if not valid(info):
                    part, _ = repair_assembly(part, info, mm, replace(settings, union_max_seconds=deadline-time.monotonic()),
                                              Progress(lambda _: None), detail, lambda _: None, folder)
                    sub = detail['surface_union']
                    operands.extend(sub.get('operands', []))
                    has_seams |= sub.get('method') == 'verified_seams'
                    if part is None:
                        raise ValueError('isolated_body_failed')
                elif len(operands) < 128:
                    operands.append(dict(self_intersecting_faces=0, has_self_intersection=False))
                joined.addMesh(part)
            return joined, dict(method='verified_seams' if has_seams else 'isolated',
                                size=len(singletons), operands=operands)
        result, _ = repair_assembly(local, checked, mm, replace(settings, union_max_seconds=deadline-time.monotonic()),
                                    Progress(lambda _: None), detail, lambda _: None, folder, _group=True)
        return result, detail.get('surface_union', {})

    concurrency = min(2, cpu_count(), len(tasks)) if settings.disable_cuda else 1
    audit['parallel_groups'] = concurrency
    if concurrency > 1:
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            results = list(pool.map(solve, enumerate(slices)))
    else:
        results = list(map(solve, enumerate(slices)))
    audit['group_results'] = [detail for _, detail in results]
    if any(result is None for result, _ in results):
        return None
    combined = mm.Mesh()
    for result, _ in results:
        combined.addMesh(result)
    combined.pack()
    checked = diagnostics(combined, mm)
    if not valid(checked) or not indexable(combined, mm):
        return None
    attempt = {'method': 'independent_groups'}
    if any(row.get('method') == 'verified_seams' for row in audit['group_results']):
        from .measure import measure
        surface = {}
        measure(mesh, combined, mm, settings.quality_mm, audit['acceleration'], surface, deadline)
        attempt['seams'] = {'surface': surface}
        check = dict(surface['vertices'], accepted=surface['accepted'])
    else:
        check = surface_fidelity(mesh, combined, mm, settings.quality_mm, audit['acceleration'])
    audit['attempts'].append(dict(attempt, accepted=check['accepted'], fidelity=check))
    if check['accepted']:
        return combined, checked
