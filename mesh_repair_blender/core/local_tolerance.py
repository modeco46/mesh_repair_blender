"""Check small, spatially isolated exceptions to the measured vertex tolerance."""
import ctypes
import math

import numpy as np

from .compute import Projector
from .reduction import ProjectionLayoutError, projection_arrays


from .policy import DoubleTree, Policy, LOCAL_FACTOR, MAX_REGIONS, REGION_RADIUS_IN_STEPS, MAX_AREA_FRACTION

BLOCK_SIZE = 131072


def projected_excesses(source, target, mm, q, acceleration, source_origin=None, target_origin=None):
    """Yield original vertex IDs, world positions and distances for every hit above q."""
    from meshlib import mrmeshnumpy as mn
    points = source.points.vec_
    n = len(points)
    if not n or points.element_type_byte_size != 12 or not points.data_pointer():
        raise ValueError('Не удалось прочитать координаты вершин MeshLib.')
    coords = np.ctypeslib.as_array((ctypes.c_float*(3*n)).from_address(points.data_pointer())).reshape(n, 3)
    valid = None
    valid_count = source.topology.numValidVerts()
    if valid_count != n:
        valid = np.asarray(mn.getNumpyBitSet(source.topology.getValidVerts()), dtype=bool)
        if valid[n:].any() or np.count_nonzero(valid) != valid_count:
            raise ValueError('Не удалось подтвердить номера используемых вершин.')
        n = min(n, len(valid))

    projector = Projector(target, mm, acceleration)
    shift = None
    if source_origin is not None or target_origin is not None:
        shift = np.float32((0. if source_origin is None else source_origin)
                           - (0. if target_origin is None else target_origin))
    tree = DoubleTree(target)
    nominal_sq = max(0., q-max(tree.roundoff, Policy(q, tree.diagonal).beta))**2
    # The SDK accepts a float32 lower bound. An upward rounding here could
    # return an approximate hit just above q for a vertex actually within q.
    lower_bound = float(np.nextafter(np.float32(nominal_sq), np.float32(0)))
    for start in range(0, n, BLOCK_SIZE):
        block = coords[start:min(n, start+BLOCK_SIZE)]
        ids = np.arange(start, start+len(block))
        if valid is not None:
            mask = valid[start:start+len(block)]
            ids, block = ids[mask], block[mask]
        if not len(block):
            continue
        query = block.astype(np.float32)
        if shift is not None:
            query += shift
        projections = mm.std_vector_MeshProjectionResult()
        # A point already within q needs no more nearest-triangle traversal.
        projector.findProjections(projections, mn.fromNumpyArray(query), None, None,
                                  float(np.finfo(np.float32).max), lower_bound)
        faces, squared = projection_arrays(projections, mm)
        if len(faces) != len(block) or (faces < 0).any() or not np.isfinite(squared).all() or (squared < 0).any():
            raise ProjectionLayoutError('Не удалось измерить расстояние для всех вершин участка.')
        distances = np.sqrt(squared.astype(float))
        if projector.gpu:
            tree.guard_cuda(query, faces, distances, q)
        tree.confirm(query, distances, q)
        over = distances > q
        if over.any():
            positions = block[over].astype(float)
            if source_origin is not None:
                positions += source_origin
            yield ids[over], positions, distances[over]


def locality(samples, mm, q, measured):
    """Every exceeding vertex must fit inside a few balls and have a small incident area."""
    from meshlib import mrmeshnumpy as mn
    radius = REGION_RADIUS_IN_STEPS*q
    centers = []
    directions = {}
    limit = LOCAL_FACTOR*q
    samples = list(samples)
    max_regions = max(MAX_REGIONS, math.isqrt(sum(m.topology.numValidFaces() for _, m, _ in samples))//24)
    result = {'accepted': False, 'nominal_mm': q, 'limit_mm': limit, 'max_deviation_mm': measured,
              'radius_mm': radius, 'max_regions': max_regions, 'area_fraction_limit': MAX_AREA_FRACTION,
              'centers_mm': centers, 'directions': directions}

    if not q < measured <= limit:
        result['reason'] = 'outside_local_range'
        return result

    observed = 0.
    for label, mesh, blocks in samples:
        side = directions[label] = {'vertices_over_nominal': 0, 'affected_area_fraction': 0.}
        affected = None
        for ids, xyz, distances in blocks:
            peak = float(distances.max())
            observed = max(observed, peak)
            result['max_deviation_mm'] = max(measured, observed)
            if not math.isfinite(peak) or peak > limit:
                result['reason'] = 'local_limit_exceeded'
                return result
            side['vertices_over_nominal'] += len(ids)
            # All directions share the same set of world-space balls.
            uncovered = xyz
            for center in centers:
                uncovered = uncovered[np.sum((uncovered-center)**2, axis=1) > radius**2]
            while len(uncovered):
                if len(centers) >= max_regions:
                    result['reason'] = 'too_many_regions'
                    return result
                center = uncovered[0].tolist()
                centers.append(center)
                uncovered = uncovered[np.sum((uncovered-center)**2, axis=1) > radius**2]
            if affected is None:
                affected = np.zeros(len(mesh.points.vec_), dtype=bool)
            affected[ids] = True
        if affected is not None:
            incident = mm.getIncidentFaces(mesh.topology, mn.vertBitSetFromBools(affected))
            area = mesh.area()
            fraction = mesh.area(incident)/area if area > 0 else math.inf
            side['affected_area_fraction'] = fraction
            if not math.isfinite(fraction) or fraction > MAX_AREA_FRACTION:
                result['reason'] = 'affected_area_too_large'
                return result

    # A projection backend disagreeing with the independently measured peak
    # cannot establish where the excess occurred.
    if not centers or observed < measured-.001*q:
        result['reason'] = 'peak_not_confirmed'
        return result
    result.update(accepted=True, cpu_confirmed=True)
    result['accepted'] = Policy(q).judge(result['max_deviation_mm'], allowance=result).accepted
    return result


def check_surfaces(reference, candidate, mm, q, measured, acceleration, translation=None, measurements=None):
    origin = None if translation is None else np.array(list(translation), dtype=float)
    directions = (
        ('candidate_to_reference', 'result_to_source_mm', candidate, reference, None, origin),
        ('reference_to_candidate', 'source_to_result_mm', reference, candidate, origin, None),
    )
    samples = []
    for label, key, source, target, source_origin, target_origin in directions:
        # The preceding native maximum covers every valid vertex. Only a
        # direction that can contain an excess needs another projection pass.
        side_max = (measurements or {}).get(key)
        covered = side_max is not None and 0 <= side_max <= q
        blocks = () if covered else projected_excesses(source, target, mm, q, acceleration, source_origin, target_origin)
        samples.append((label, source, blocks))
    try:
        return locality(samples, mm, q, measured)
    except (RuntimeError, MemoryError, ValueError) as exc:
        return {'accepted': False, 'reason': 'local_check_unavailable', 'error': str(exc)}


def check_source(source, mm, vertices, distances, q):
    """The source map already has distances for every exterior vertex."""
    def blocks():
        for start in range(0, len(distances), BLOCK_SIZE):
            values = distances[start:start+BLOCK_SIZE]
            ids = start+np.flatnonzero(values > q)
            if len(ids):
                yield ids, vertices[ids], distances[ids]

    return locality([('source_to_result', source, blocks())], mm, q, float(distances.max()))


def accept_measured(reference, candidate, mm, q, verification, acceleration, translation=None):
    """Use q everywhere unless an independent audit locates an eligible exception."""
    measured = verification['max_deviation_mm']
    if not math.isfinite(measured) or measured > LOCAL_FACTOR*q:
        return False
    if measured <= q:
        return True
    checked = check_surfaces(reference, candidate, mm, q, measured, acceleration, translation, verification)
    verification['local_allowance'] = checked
    if checked['accepted']:
        verification['max_deviation_mm'] = checked['max_deviation_mm']
    return checked['accepted']
