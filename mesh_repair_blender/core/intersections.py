"""Independent intersection audit of the actual float32 output.

MeshLib's fast checks can miss overlaps within one supporting plane.  CGAL
checks triangle interiors too, including adjacent triangles which fold back
across a common edge.  Only the final candidate pays for a second kernel.
"""
import time

import numpy as np


BLOCK = 500_000


def _pairs(v, f):
    from igl.copyleft import cgal
    if len(f) > BLOCK:
        # Closed slabs overlap. A face spanning a split is on both sides,
        # so every intersecting pair belongs to at least one common slab.
        axis = int(np.ptp(v, axis=0).argmax())
        x = v[f, axis]
        split = np.median(x[:, 0])
        ids = [np.flatnonzero(x.min(1) <= split), np.flatnonzero(x.max(1) >= split)]
        if max(map(len, ids)) < .85*len(f):
            hits = []
            for rows in ids:
                verts, inverse = np.unique(f[rows].ravel(), return_inverse=True)
                local = _pairs(v[verts], inverse.reshape(-1, 3))
                if len(local):
                    hits.append(rows[local])
            if not hits:
                return np.empty((0, 2), dtype=np.int64)
            return np.unique(np.vstack(hits), axis=0)
    pairs = cgal.remesh_self_intersections(v, f, detect_only=True)[2]
    return np.sort(pairs, axis=1)


def check(mesh, audit):
    from meshlib import mrmeshnumpy as mn
    if mesh.topology.numValidFaces() != mesh.topology.faceSize():
        raise ValueError('Для точной проверки требуется упакованная поверхность.')
    started = time.monotonic()
    v = np.ascontiguousarray(mn.getNumpyVerts(mesh), dtype=np.float64)
    f = np.ascontiguousarray(mn.getNumpyFaces(mesh.topology), dtype=np.int64)
    pairs = _pairs(v, f)
    ids = np.unique(pairs)
    audit.update(method='cgal', triangles=len(f), pairs=len(pairs), faces=len(ids),
                 elapsed_seconds=time.monotonic()-started)
    if len(ids):
        audit.update(samples_mm=v[f[ids[:8]]].mean(1).tolist())
    return ids


def validate(source, mesh, info, mm, settings, report):
    """Try local contraction only on confirmed collisions, then repeat both checks."""
    from meshlib import mrmeshnumpy as mn
    from .engine import diagnostics, same_closed_surface_topology, valid
    from .reduction import verify_local_surface_bound
    from .transfer import indexable
    audit = report.setdefault('output_intersections', {})
    mesh.pack()
    hits = check(mesh, audit.setdefault('initial', {}))
    if not len(hits):
        audit.update(accepted=True, pairs=0)
        return mesh, info
    audit.update(accepted=False, pairs=audit['initial']['pairs'])
    if len(hits) > 256 or settings.strict_tolerance or settings.preserve_cavities:
        return None, None
    region = mn.faceBitSetFromBools(np.isin(np.arange(info['triangles']), hits))
    mm.expand(mesh.topology, region, 1)
    if region.count() > 4096:
        return None, None
    q = settings.quality_mm
    params = mm.ResolveMeshDegenSettings()
    params.region = region
    params.maxDeviation = params.tinyEdgeLength = .025*q
    params.criticalAspectRatio = 100.
    params.maxAngleChange = -1.
    trial = mm.Mesh(mesh)
    mm.resolveMeshDegenerations(trial, params)
    after = diagnostics(trial, mm)
    if (not valid(after) or not same_closed_surface_topology(info, after) or not indexable(trial, mm)
            or not np.isclose(after['signed_volume_mm3'], info['signed_volume_mm3'], rtol=1e-5, atol=q**3)):
        return None, None
    proof = verify_local_surface_bound(mesh, trial, q*.25, acceleration=report['acceleration'])
    audit['local_bound'] = proof
    if not proof['verified']:
        return None, None
    trial.pack()
    if len(check(trial, audit.setdefault('retry', {}))):
        return None, None
    from .deviation import source_deviation
    measured = source_deviation(source, trial, mm, q, None, report['acceleration'])
    audit['source_max_mm'] = measured['max_deviation_mm']
    if measured['vertices_over_quality'] or not measured['max_deviation_mm'] <= q:
        return None, None
    audit.update(accepted=True, pairs=0, repaired=True)
    return trial, after
