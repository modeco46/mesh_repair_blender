"""Optional local signed field for unresolved bridge samples. No whole-model grid."""
import math
import time

import numpy as np

from .adaptive import check_deadline


def _signed(mesh, mm, xyz):
    from meshlib import mrmeshnumpy as mn
    coords = mm.VertCoords(mn.fromNumpyArray(np.ascontiguousarray(xyz, np.float32)))
    values = mm.findSignedDistances(mesh, coords)
    dist = np.fromiter(values.vec_, float, count=len(xyz))
    if not np.isfinite(dist).all():
        raise ValueError('invalid_signed_field')
    return dist


def _crossing(mesh, mm, center, normal, q, deadline, log):
    """Estimate a local zero along the patch normal from a trilinear field."""
    from scipy.ndimage import map_coordinates
    h = q/2
    origin = center - 6*h
    if np.spacing(np.float32(np.abs(center).max())) >= h:
        raise ValueError('insufficient_grid_precision')
    shape = (13, 13, 13)
    xyz = origin + np.indices(shape).reshape(3, -1).T*h
    sampled = []
    start = time.monotonic()
    for i in range(0, len(xyz), 256):
        check_deadline(deadline)
        sampled.append(_signed(mesh, mm, xyz[i:i+256]))
        if not i:
            cost = (time.monotonic()-start)*len(xyz)/len(sampled[0])
            log['estimated_seconds'] = cost
            if start+cost > deadline:
                raise TimeoutError('local_grid_budget')
    data = np.concatenate(sampled).reshape(shape)
    line = np.linspace(-2*q, 2*q, 33)
    samples = map_coordinates(data, 6 + np.outer(normal, line/h), order=1)
    flips = np.flatnonzero(np.diff(np.signbit(samples)))
    if len(flips) != 1:
        raise ValueError('ambiguous_local_sheet')
    i = flips[0]
    t = samples[i]/(samples[i]-samples[i+1])
    return center+normal*(line[i]+t*(line[i+1]-line[i]))


def proposal(mesh, reference, regions, mm, q, log, deadline):
    from meshlib import mrmeshnumpy as mn
    from .regions import _sites, _split
    v, f = mn.getNumpyVerts(mesh), mn.getNumpyFaces(mesh.topology)
    sites = [r for r in _sites(regions, q) if r['direction'] == 'result_to_input' and r['type'] != 'vertex']
    if not sites:
        raise ValueError('no_grid_site')
    log.update(cells=len(sites)*12**3, step_mm=q/2,
               estimated_triangles=math.ceil(2*len(sites)*(6*q)**2/(q/2)**2))
    targets = []
    for site in sites:
        a, b, c = v[f[site['face']]]
        n = np.cross(b-a, c-a)
        if not np.linalg.norm(n):
            continue
        n /= np.linalg.norm(n)
        center = np.array(site['point_mm'])
        try:
            point = _crossing(reference, mm, center, n, q, deadline, log)
        except ValueError:
            continue
        if np.linalg.norm(point-center) <= 2*q:
            targets.append(dict(site, projection_mm=point.tolist(), distance_mm=float(np.linalg.norm(point-center))))
    return _split(mesh, targets, mm, q, log)
