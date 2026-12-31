"""Independent intersection audit of the actual float32 output.

MeshLib's fast checks can miss overlaps within one supporting plane.  CGAL
checks triangle interiors too, including adjacent triangles which fold back
across a common edge.  Only the final candidate pays for a second kernel.
"""
import time

import numpy as np

from .work import capacity, limit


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


def _region(mesh, hits, mm, rings):
    from meshlib import mrmeshnumpy as mn
    mask = np.zeros(mesh.topology.faceSize(), dtype=bool)
    mask[hits] = True
    region = mn.faceBitSetFromBools(mask)
    mm.expand(mesh.topology, region, rings)
    return region


def _local_hits(mesh, region):
    """A proposal screen only. A clean patch never exempts the rest of the mesh."""
    from meshlib import mrmeshnumpy as mn
    selected = region & mesh.topology.getValidFaces()
    rows = np.flatnonzero(mn.getNumpyBitSet(selected))
    if not len(rows):
        return rows
    triangles = mn.getNumpyFaces(mesh.topology)[rows]
    points, inverse = np.unique(triangles.ravel(), return_inverse=True)
    v = np.ascontiguousarray(mn.getNumpyVerts(mesh)[points], dtype=np.float64)
    pairs = _pairs(v, inverse.reshape(-1, 3))
    return rows[np.unique(pairs)]


def _proposals(mesh, hits, mm, q, audit, acceleration):
    from .reduction import verify_local_surface_bound, vertex_displacement_bound
    from .surface_union import _contact_faces_preserved

    window = _region(mesh, hits, mm, 4)
    caps = capacity(mesh.topology.numValidFaces())
    if window.count() > 2*caps['sheet_faces']:
        limit('intersections:window', window.count(), 2*caps['sheet_faces'], 'support_plane')
        return
    if len(hits) <= 64:
        region = _region(mesh, hits, mm, 1)
        params = mm.ResolveMeshDegenSettings()
        params.region = region
        params.maxDeviation = params.tinyEdgeLength = .025*q
        params.criticalAspectRatio = 100.
        params.maxAngleChange = -1.
        trial = mm.Mesh(mesh)
        mm.resolveMeshDegenerations(trial, params)
        if not len(_local_hits(trial, window)):
            yield 'contract', trial, verify_local_surface_bound(mesh, trial, q*.25, acceleration=acceleration)

    # A near contact may have no short edge. Try moving only its vertices,
    # checking every incident face for a flip, including outside the patch.
    selected = mm.getIncidentVerts(mesh.topology, _region(mesh, hits, mm, 0))
    affected = mm.getIncidentFaces(mesh.topology, selected)
    if affected.count() > caps['exact_hits']:
        limit('intersections:relaxation', affected.count(), caps['exact_hits'], 'cut_and_fill')
    else:
        relax = mm.MeshRelaxParams()
        relax.region, relax.iterations, relax.force = selected, 1, .1
        relax.limitNearInitial = True
        for fraction in (.00025, .004):
            trial = mm.Mesh(mesh)
            relax.maxInitialDist = fraction*q
            mm.relax(trial, relax)
            if _contact_faces_preserved(mesh, trial, affected, mm) and not len(_local_hits(trial, window)):
                yield 'separate', trial, vertex_displacement_bound(mesh, trial, .01*q)
                break

    # Keep all original indices until after the proof. Packing between
    # rounds would mark unchanged triangles as changed across the model.
    trial = mm.Mesh(mesh)
    rounds = audit['local_rounds'] = []
    for _ in range(3):
        params = mm.DecimateSettings()
        params.region = _region(trial, hits, mm, 1)
        if params.region.count() > caps['exact_hits']:
            limit('intersections:region', params.region.count(), caps['exact_hits'], 'next_proposal')
            return
        params.packMesh = False
        params.maxError, params.tinyEdgeLength = .15*q, .25*q
        params.optimizeVertexPos, params.maxAngleChange = True, -1.
        params.angleWeightedDistToPlane, params.stabilizer = True, 1.e-6
        mm.decimateMesh(trial, params)
        remaining = _local_hits(trial, window)
        rounds.append(dict(before=len(hits), after=len(remaining)))
        if not len(remaining):
            yield 'local_decimation', trial, verify_local_surface_bound(mesh, trial, .5*q, acceleration=acceleration)
            return
        if len(remaining) >= len(hits):
            return
        hits = remaining


def _repairs(mesh, hits, mm, q, audit, acceleration):
    yield from _proposals(mesh, hits, mm, q, audit, acceleration)
    from .support_plane import recover
    try:
        result = recover(mesh, hits, mm, q, acceleration)
    except (ImportError, RuntimeError, ValueError, MemoryError) as exc:
        audit['support_plane_error'] = str(exc)
        return
    if result is not None:
        yield 'support_plane', *result


def validate(source, mesh, info, mm, settings, report, *, capture=None):
    """Retry sparse defects, then require independent whole-output validation."""
    from .engine import diagnostics, same_closed_surface_topology, valid
    from .transfer import indexable
    from .contact_hull import _separate
    from .deviation import source_deviation
    from .surface_union import surface_fidelity
    audit = report.setdefault('output_intersections', {})
    mesh.pack()
    hits = check(mesh, audit.setdefault('initial', {}))
    if not len(hits):
        audit.update(accepted=True, pairs=0)
        return mesh, info
    audit.update(accepted=False, pairs=audit['initial']['pairs'])
    cap = capacity(mesh.topology.numValidFaces())['exact_hits']
    if len(hits) > cap:
        limit('intersections:hits', len(hits), cap, 'previous_checked_candidate', report)
        return None, None
    if settings.strict_tolerance or settings.preserve_cavities:
        return None, None
    q = settings.quality_mm
    for method, trial, proof in _repairs(mesh, hits, mm, q, audit, report['acceleration']):
        audit.update(method=method, local_bound=proof)
        if not proof['verified']:
            continue
        trial.pack()
        if mm.findCloseVertices(trial, 0.).any():
            if method == 'support_plane':
                # Another move would invalidate the directed-rim bound.
                continue
            contacts = audit['contacts'] = {}
            try:
                trial = _separate(trial, mm, settings, float('inf'), contacts)
            except (ValueError, RuntimeError, TimeoutError) as exc:
                contacts['reason'] = str(exc)
                continue
        after = diagnostics(trial, mm)
        topology_ok = same_closed_surface_topology(info, after)
        if method == 'support_plane' and proof['folded_handles'] == 1:
            # Only the single handle cut by the intersections within the
            # thin layer may disappear. All physical rim loops survived.
            delta = 2*(after['vertices']-info['vertices']) - (after['triangles']-info['triangles'])
            topology_ok = after['components'] == info['components'] and delta == 4
        if (not valid(after) or not topology_ok or not indexable(trial, mm)
                or mm.findCloseVertices(trial, 0.).any()
                or not np.isclose(after['signed_volume_mm3'], info['signed_volume_mm3'], rtol=1e-5, atol=q**3)):
            continue
        if len(check(trial, audit.setdefault('retry', {}))):
            continue
        measured = {}
        if source.topology.isClosed() and not report.get('voxel_passes'):
            fidelity = surface_fidelity(source, trial, mm, q, report['acceleration'], capture=measured)
            audit['fidelity'] = fidelity
            if not fidelity['accepted']:
                continue
        else:
            measured = source_deviation(source, trial, mm, q, None, report['acceleration'])
        audit['source_max_mm'] = measured['max_deviation_mm']
        if measured['vertices_over_quality'] or not measured['max_deviation_mm'] <= q:
            continue
        if capture is not None:
            capture.update(measured)
        if method == 'support_plane' and proof['folded_handles']:
            report.setdefault('warnings', []).append(
                'На плоской грани убрана самопересекающаяся складка с петлёй. Контуры отверстий сохранены.')
        audit.update(accepted=True, pairs=0, repaired=True)
        return trial, after
    return None, None
