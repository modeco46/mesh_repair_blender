"""Optional native simplification with a conservative whole-surface distance check.

The check is relative to the repaired mesh, not the damaged input. It bounds every
triangle (both directions), rather than merely checking distances at mesh vertices.
"""
import math
import ctypes
import io
import struct
import numpy as np
from .compute import Projector, component_ids


SURFACE_SEED_SCALE = .95/2


def collision_hotspots(candidate, collisions):
    """Use coordinates from the actual rejected snapshot. Face IDs change on pack."""
    if not 0 < collisions.count() <= 64:
        return []
    points = {tuple(candidate.points[v]) for face in collisions for v in candidate.topology.getTriVerts(face)}
    return sorted(points)


def deviation_hotspots(reference, candidate, mm, tolerance, acceleration=None):
    """Locate isolated deviations in both directions without copying a dense mesh."""
    from .local_tolerance import projected_excesses
    locations = []
    try:
        for source, target in ((candidate, reference), (reference, candidate)):
            for _, points, _ in projected_excesses(source, target, mm, tolerance, acceleration):
                if len(locations)+len(points) > 64:
                    return []
                locations.extend(points.tolist())
    except (RuntimeError, MemoryError, ValueError):
        return []
    return locations


def prepare_reduction(mesh, mm, *, components=None):
    """Cache immutable topology groups once for the complete tolerance search."""
    from meshlib import mrmeshnumpy as mn
    if components == 1:
        # propose_reduction makes its own mutable copy. A checked single body
        # doesn't need another dense mesh or a per-face component map here.
        small = mesh.topology.numValidFaces() < 50
        return {'candidate': None if small else mesh, 'protected': mesh if small else None,
                'protected_count': int(small)}
    candidate = mm.Mesh(mesh)
    candidate.pack()
    # Parallel decimation must not even receive the tiny shells. bdVerts alone
    # did not reliably preserve them in the pinned SDK's partitioned path.
    mapping, count = mm.MeshComponents.getAllComponentsMap(mm.MeshPart(candidate))
    if count == 1:
        small = candidate.topology.numValidFaces() < 50
        return {'candidate': None if small else candidate, 'protected': candidate if small else None,
                'protected_count': int(small)}
    groups = component_ids(mapping)
    sizes = np.bincount(groups, minlength=count)
    small = mn.faceBitSetFromBools(sizes[groups] < 50)
    protected_count = int(np.count_nonzero(sizes < 50))
    protected = candidate.cloneRegion(small) if small.count() else None
    if small.count() == candidate.topology.numValidFaces():
        candidate = None
    if candidate is not None and protected is not None:
        candidate = candidate.cloneRegion(candidate.topology.getValidFaces() - small)
    return {'candidate': candidate, 'protected': protected, 'protected_count': protected_count}


def _protect_contacts(part, points, frozen, mm, q):
    """Protect both sides of a thin contact, even across separate vertex fans."""
    nearby = set()

    def take(hit, ball):
        nearby.add(int(hit.proj.face))
        return mm.Processing.Continue if len(nearby) <= 8192 else mm.Processing.Stop

    for point in points:
        mm.findTrisInBall(part, mm.Ball3f(mm.Vector3f(*point), (3*q)**2), take)
        if len(nearby) > 8192:
            return False
    for face in nearby:
        frozen.autoResizeSet(mm.FaceId(face))
    return True


def propose_reduction(mesh, mm, settings, progress, error_scale=1.0, *, preserve_planar_corners=False,
                      checkpoint=None, prepared=None, endpoint_only=False, single_pass=False, frozen_points=None,
                      target_faces=None, protect_contacts=False, deferred=None):
    from meshlib import mrmeshnumpy as mn
    prepared = prepare_reduction(mesh, mm) if prepared is None else prepared
    if prepared['candidate'] is None:
        return mm.Mesh(mesh), []
    candidate = mm.Mesh(prepared['candidate'])
    protected, protected_count = prepared['protected'], prepared['protected_count']
    stages = []
    requested = []
    # A general QEM pass already reduces planar faces. Running a separate
    # planar pass first resets the metric and spends the error budget twice.
    if settings.simplify_curved:
        requested.extend([('curved', None)] * (1 if single_pass else 3))
    elif settings.collapse_coplanar:
        requested.append(('coplanar', settings.coplanar_angle_deg))
    for index, (kind, angle) in enumerate(requested):
        before = candidate.topology.numValidFaces()
        candidate.packOptimally(False)
        params = mm.DecimateSettings()
        # The SDK's maxError is an estimate. Acceptance is decided by the
        # independent distance check on the candidate in memory.
        params.maxError = settings.quality_mm * error_scale
        if target_faces is not None:
            params.maxDeletedFaces = max(0, before-target_faces)
        params.maxAngleChange = -1  # this property controls edge FLIPS, not coplanarity
        params.tinyEdgeLength = 0
        params.optimizeVertexPos = kind != 'coplanar' and not endpoint_only
        # Angle weighting reduces artificial dependence of QEM on local
        # triangulation density (in particular the dense voxel seam bands).
        params.angleWeightedDistToPlane = True
        params.stabilizer = 0.0 if kind == 'coplanar' else 1e-6
        params.touchBdVerts = False
        params.touchNearBdEdges = True
        params.bdVerts = candidate.topology.findBdVerts()
        frozen = mm.FaceBitSet()
        if prepared.get('protect_thin_contacts'):
            # QEM displacement may exceed the gap between neighbouring
            # fans. Keep both walls and a buffer of adjacent triangles.
            close = mm.findCloseVertices(candidate, settings.quality_mm)
            frozen = mm.getIncidentFaces(candidate.topology, close) | mm.findDegenerateFaces(mm.MeshPart(candidate))
            mm.expand(candidate.topology, frozen, 3)
        if frozen_points:
            # Locate on the re-packed reference; face and vertex IDs before
            # packOptimally are not transferable to the decimator.
            part = mm.MeshPart(candidate)
            for point in frozen_points:
                hit = mm.findProjection(mm.Vector3f(*point), part)
                frozen.autoResizeSet(hit.proj.face)
            both = protect_contacts and _protect_contacts(part, frozen_points, frozen, mm, settings.quality_mm)
            mm.expand(candidate.topology, frozen, 5 if both else 2)
        # The front can be closer to the new back than the QEM budget. Exclude
        # the actual faces too: partitioned decimation rebuilds boundary flags.
        if prepared.get('back_planes'):
            points = mn.getNumpyVerts(candidate)
            for plane in prepared['back_planes']:
                anchors = plane.get('rim_repair', {}).get('protected_points_mm')
                if anchors:
                    contacts = mm.FaceBitSet()
                    part = mm.MeshPart(candidate)
                    for point in anchors:
                        hit = mm.findProjection(mm.Vector3f(*point), part)
                        if hit.proj.face.valid() and hit.distSq <= plane['rounding_mm']**2:
                            contacts.autoResizeSet(hit.proj.face)
                    frozen |= mm.getIncidentFaces(candidate.topology, mm.getIncidentVerts(candidate.topology, contacts))
                normal = np.array(plane['normal'])
                depth = (points-plane['point_mm']) @ normal + plane['back_offset_mm']
                lid = mn.vertBitSetFromBools(abs(depth) <= plane['rounding_mm'])
                # Keep both ends of each new side strip. Collapsing the top
                # into a fixed rim can bow a long original wall between samples.
                strip = mm.getIncidentFaces(candidate.topology, lid)
                frozen |= mm.getIncidentFaces(candidate.topology, mm.getIncidentVerts(candidate.topology, strip))
        if frozen.any():
            editable = candidate.topology.getValidFaces()-frozen
            params.region = editable
            params.bdVerts |= mm.getIncidentVerts(candidate.topology, frozen)
        if kind == 'coplanar':
            creases = mm.findCreaseEdges(candidate.topology, candidate.points,
                                        max(math.radians(angle), 1e-7))
            # Keep junctions/corners, but allow collinear ridge vertices to
            # disappear. Locking every crease vertex leaves a dense seam belt.
            params.bdVerts |= crease_corners(candidate, creases, mm, mn)
            params.notFlippable = creases
            params.collapseNearNotFlippable = True
        preserve_reduced_corners = (preserve_planar_corners and kind == 'curved' and index > 0 and
                                    stages[0]['after'] < stages[0]['before']*.1)
        if preserve_reduced_corners:
            # A >90% first-pass collapse is typical of triangulated planar
            # solids. Reinitializing QEM on their few remaining faces can let
            # sharp junctions drift even when the tolerance is much larger.
            # The caller enables this for surface repairs only; voxel seam
            # vertices must remain free to remove reconstruction artifacts.
            creases = mm.findCreaseEdges(candidate.topology, candidate.points, math.radians(45))
            params.bdVerts |= crease_corners(candidate, creases, mm, mn)
        # General simplification is controlled by the distance to the complete
        # repaired surface, not by locking voxel-generated normal discontinuities.
        # Partitioned decimation locks the partition seams: with crease protection a perfect 6.3M-triangle cube
        # ended with 252 instead of 12 triangles. The general (curved) pass is not affected (40 vs 34), so only
        # the compact planar finish runs unpartitioned. On a multi-million
        # face surface keep native parallelism, then validate seam geometry.
        params.subdivideParts = 1 if kind == 'coplanar' and before < 2_000_000 else \
            min(16, max(1, before // 50_000))
        start, end = 78 + 7 * index / len(requested), 78 + 7 * (index + 1) / len(requested)
        stage = 'Схлопывание плоских участков' if kind == 'coplanar' else 'Упрощение всей поверхности в пределах допуска'
        progress.update(start, stage)
        # MeshLib 3.1.4.297 Python callbacks from parallel decimation workers
        # deadlock on the GIL. Keep native parallelism, but report only stage
        # boundaries here. The separate UI process still supports immediate Stop.
        if params.subdivideParts == 1:
            params.progressCallback = progress.callback(start, end, stage)
        result = mm.decimateMesh(candidate, params)
        if result.cancelled:
            raise RuntimeError('Упрощение прервано.')
        progress.update(end, stage)
        stages.append({'kind': kind, 'angle_deg': angle, 'before': before,
                       'parts': params.subdivideParts,
                       'after': candidate.topology.numValidFaces(),
                       'pass': index + 1, 'error_scale': error_scale,
                       'vertex_placement': 'optimal' if params.optimizeVertexPos else 'existing_endpoint',
                       'preserved_reduced_corners': preserve_reduced_corners,
                       'after_with_protected': candidate.topology.numValidFaces() + (protected.topology.numValidFaces() if protected is not None else 0),
                       'native_error_estimate_mm': float(result.errorIntroduced),
                       'angle_weighted_metric': True, 'protected_components': protected_count,
                       'includes_planar_surfaces': kind == 'curved',
                       'feature_policy': 'ridge_corners' if kind == 'coplanar' else 'surface_tolerance'})
        stop = candidate.topology.numValidFaces() > before * .97
        if stop:
            stages[-1]['stop_reason'] = 'removed_less_than_three_percent'
        if (deferred is not None and (not index or deferred) and index+1 < len(requested) and not stop
                and candidate.topology.numValidFaces() <= min(250000, stages[0]['before'] * .65)):
            # Strong first collapse: preserve an independent fallback, and
            # test the most compact pass first. No unverified mesh escapes.
            deferred.append((mm.Mesh(candidate), list(stages)))
        elif checkpoint is not None:
            # A retained snapshot must not share subsequent native mutations.
            snapshot = mm.Mesh(candidate)
            if protected is not None:
                snapshot.addMesh(protected)
            snapshot.pack()
            if not checkpoint(snapshot, list(stages)):
                break
        if stop:
            break
    if protected is not None:
        candidate.addMesh(protected)
    candidate.pack()
    return candidate, stages

def _crease_endpoints(topology, creases, mm, mn):
    edges = 2*np.flatnonzero(mn.getNumpyBitSet(creases))
    edge_count = topology.edgeSize()
    vertex_count, face_count = topology.vertSize(), topology.faceSize()
    # MeshLib's binary topology stores four int32 fields per halfedge
    # (next, prev, org, left), then the edge-per-vertex and edge-per-face maps.
    # Bulk reads pay off on dense ridges; cap the temporary buffer on large jobs.
    size = 12+16*edge_count+4*(vertex_count+face_count)
    if len(edges) >= 4096 and size <= 256*1024**2:
        try:
            stream = io.BytesIO()
            topology.write(stream)
            data = stream.getbuffer()
            vertex_header = 4+16*edge_count
            face_header = vertex_header+4+4*vertex_count
            if len(data) == size and all(struct.unpack_from('<I', data, pos)[0] == count for pos, count in
                                         ((0, edge_count), (vertex_header, vertex_count), (face_header, face_count))):
                origins = np.frombuffer(data, dtype='<i4', count=4*edge_count, offset=4)[2::4]
                first, second = origins[edges], origins[edges+1]
                if all(int(topology.org(mm.EdgeId(int(edges[i])))) == first[i] and
                       int(topology.dest(mm.EdgeId(int(edges[i])))) == second[i]
                       for i in (0, len(edges)//2, len(edges)-1)):
                    return first, second
        except (AttributeError, RuntimeError, MemoryError, OSError):
            pass
    first = np.fromiter((int(topology.org(mm.EdgeId(int(e)))) for e in edges), dtype=np.int32, count=len(edges))
    second = np.fromiter((int(topology.dest(mm.EdgeId(int(e)))) for e in edges), dtype=np.int32, count=len(edges))
    return first, second


def crease_corners(mesh, creases, mm, mn):
    """Freeze only branch/end/corner vertices of crease chains.

    On a straight ridge a degree-two vertex can be removed. At a real corner
    the turn angle is nonzero, so we preserve it. No Python collapse callback
    is installed (parallel MeshLib callbacks can deadlock the GIL).
    """
    verts = mn.getNumpyVerts(mesh)
    if not creases.count():
        return mm.VertBitSet()
    first, second = _crease_endpoints(mesh.topology, creases, mm, mn)
    delta = verts[second].astype(float)-verts[first]
    length = np.linalg.norm(delta,axis=1)
    direction = delta/np.maximum(length[:,None],np.finfo(float).tiny)
    degree = np.bincount(np.r_[first,second],minlength=len(verts))
    directions = np.zeros((len(verts),3))
    np.add.at(directions,first,direction)
    np.add.at(directions,second,-direction)
    # Only almost-collinear chains are relaxed here. Broader removal of voxel
    # stair-steps belongs to the tolerance-checked general simplification pass.
    turn = np.linalg.norm(directions,axis=1)
    pinned = (degree > 0) & ((degree != 2) | (turn > 2*math.sin(math.radians(1)/2)))
    return mn.vertBitSetFromBools(pinned)

def triangle_upper_bounds(triangles, targets):
    """For each source triangle, an upper bound to ONE target triangle.

    Choose three points q_i on the same target triangle, one for each source
    vertex p_i. Convexity implies that all points of the source triangle are at
    distance <= max_i ||p_i-q_i|| from that target triangle (and thus target mesh).
    No assumption that a triangle's interior follows its vertices' nearest faces.
    """
    return np.max(triangle_vertex_distances(triangles, targets), axis=1)


def triangle_vertex_distances(triangles, targets):
    """Distances from source vertices to explicitly constructed target points."""
    a, b, c = targets[:, 0, :], targets[:, 1, :], targets[:, 2, :]
    ab, ac = b - a, c - a
    delta = triangles - a[:, None, :]
    d00 = np.einsum('ij,ij->i', ab, ab)
    d11 = np.einsum('ij,ij->i', ac, ac)
    d01 = np.einsum('ij,ij->i', ab, ac)
    d20 = np.einsum('ikj,ij->ik', delta, ab)
    d21 = np.einsum('ikj,ij->ik', delta, ac)
    det = d00 * d11 - d01 * d01
    stable = det > 1e-12 * np.maximum(d00 * d11, np.finfo(float).tiny)
    divisor = np.where(stable, det, 1)[:, None]
    u = (d11[:, None] * d20 - d01[:, None] * d21) / divisor
    v = (d00[:, None] * d21 - d01[:, None] * d20) / divisor
    # Clipping produces actual convex combinations even for outside projections.
    u = np.clip(np.where(stable[:, None], u, 0), 0, 1)
    v = np.minimum(np.maximum(np.where(stable[:, None], v, 0), 0), 1 - u)
    points = a[:, None, :] + u[:, :, None] * ab[:, None, :] + v[:, :, None] * ac[:, None, :]
    best = np.sum((triangles - points) ** 2, axis=2)
    for first, second in ((a, b), (b, c), (c, a)):
        edge = second - first
        length_sq = np.einsum('ij,ij->i', edge, edge)
        t = np.einsum('ikj,ij->ik', triangles - first[:, None, :], edge)
        t /= np.maximum(length_sq[:, None], np.finfo(float).tiny)
        t = np.clip(t, 0, 1)
        on_edge = first[:, None, :] + t[:, :, None] * edge[:, None, :]
        best = np.minimum(best, np.sum((triangles - on_edge) ** 2, axis=2))
    return np.sqrt(best)


def quad_upper_bounds(triangles, quads):
    """Bound to two adjacent triangles ABC/ABD, including any fold height.

    Project D onto ABC's plane. If ABC union ABD_projected is convex, convex
    combinations of three chosen target points stay in that union. Lifting any
    such point back onto ABC or ABD adds at most |D-D_projected| to the distance.
    This avoids subdividing to the tolerance along artificial triangulation edges.
    A concave/degenerate projection supplies no bound and returns infinity.
    """
    a, b, c, d = (quads[:, i] for i in range(4))
    normal = np.cross(b - a, c - a)
    area_sq = np.sum(normal * normal, axis=1)
    safe_area = np.maximum(area_sq, np.finfo(float).tiny)
    dot = np.sum((d - a) * normal, axis=1)
    projected = d - (dot / safe_area)[:, None] * normal
    height = np.abs(dot) / np.sqrt(safe_area)
    side_d = np.sum(np.cross(b - a, projected - a) * normal, axis=1)
    side_a = np.sum(np.cross(projected - c, a - c) * normal, axis=1)
    side_b = np.sum(np.cross(projected - c, b - c) * normal, axis=1)
    eps = 1e-12 * area_sq
    crossing = (((side_a < -eps) & (side_b > eps)) | ((side_b < -eps) & (side_a > eps))
                | ((side_a == 0) & (np.abs(side_b) > eps))
                | ((side_b == 0) & (np.abs(side_a) > eps)))
    convex = (area_sq > 0) & (side_d < -eps) & crossing
    result = np.full(len(triangles), np.inf)
    if convex.any():
        first = triangle_vertex_distances(triangles[convex], quads[convex, :3])
        second = triangle_vertex_distances(triangles[convex],
            np.stack([a[convex], b[convex], projected[convex]], axis=1))
        result[convex] = np.max(np.minimum(first, second), axis=1) + height[convex]
    return result


def vertex_displacement_bound(reference, candidate, tolerance):
    """Bound both complete surfaces when connectivity is unchanged.

    A point and its counterpart use the same barycentric weights. Their distance
    cannot exceed the largest vertex displacement, including triangle interiors.
    Native topology equality avoids allocating/sorting millions of face rows.
    """
    from meshlib import mrmeshnumpy as mn
    if reference.topology != candidate.topology:
        return {'verified': False, 'reason': 'topology_changed'}
    before, after = mn.getNumpyVerts(reference), mn.getNumpyVerts(candidate)
    if before.shape != after.shape:
        return {'verified': False, 'reason': 'vertex_count_changed'}
    maximum, scale = 0.0, 1.0
    for start in range(0, len(before), 262_144):
        a = before[start:start+262_144].astype(np.float64)
        b = after[start:start+262_144].astype(np.float64)
        if not np.isfinite(a).all() or not np.isfinite(b).all():
            return {'verified': False, 'reason': 'non_finite_coordinates'}
        maximum = max(maximum, float(np.linalg.norm(a-b, axis=1).max(initial=0)))
        scale = max(scale, float(np.abs(a).max(initial=0)), float(np.abs(b).max(initial=0)))
    margin = 256*np.finfo(float).eps*scale
    bound = maximum + margin
    return {'verified': bound <= tolerance, 'upper_bound_mm': bound, 'tolerance_mm': tolerance,
            'numeric_margin_mm': margin, 'max_vertex_displacement_mm': maximum,
            'method': 'unchanged_topology_vertex_displacement',
            'reference': 'reconstructed_mesh_before_local_fix'}


def verify_retriangulation_bound(reference, candidate, tolerance, mm, acceleration, deadline):
    """Bound a local repair even when packing renumbered every vertex and face.

    Match only triangles with exactly the same three positions. Bound each
    remaining triangle against the entire opposite surface, in both directions.
    A seam may collapse onto an unchanged neighbour and have no matching patch.
    """
    from meshlib import mrmeshnumpy as mn
    from .adaptive import check_deadline

    def progress(_):
        check_deadline(deadline)
        return True

    from .canonical import changed as changed_faces
    meshes = []
    for mesh in (reference, candidate):
        check_deadline(deadline)
        if not 0 < mesh.topology.numValidFaces() <= 1_000_000:
            return {'verified': False, 'reason': 'local_proof_mesh_limit'}
        packed = mm.Mesh(mesh)
        packed.pack()
        meshes.append(packed)
        xyz = mn.getNumpyVerts(packed)
        if not np.isfinite(xyz).all():
            return {'verified': False, 'reason': 'non_finite_coordinates'}
    differences = changed_faces(*meshes)
    checks = []
    upper = 0.
    for src, dst in ((0, 1), (1, 0)):
        check_deadline(deadline)
        changed = differences[src]
        count = int(changed.sum())
        if not count:
            continue
        if count > 250_000:
            return {'verified': False, 'reason': 'local_proof_patch_limit'}
        patch = meshes[src].cloneRegion(mn.faceBitSetFromBools(changed))
        proof = verify_surface_bound(patch, meshes[dst], tolerance, progress,
                                     acceleration=acceleration, one_way=True, max_checks=1_000_000)
        checks.append(dict(proof, direction=src, changed_faces=count))
        if not proof['verified']:
            return {'verified': False, 'reason': proof['reason'], 'checks': checks}
        upper = max(upper, float(proof['upper_bound_mm']))
    check_deadline(deadline)
    return {'verified': True, 'method': 'repacked_patch_bounds', 'upper_bound_mm': upper,
            'tolerance_mm': tolerance, 'checks': checks}


def clamp_displacements(reference, candidate, tolerance, mm):
    """Project cumulative relaxation back to the original vertex budget."""
    from meshlib import mrmeshnumpy as mn
    if reference.topology != candidate.topology:
        return False
    original, moved = mn.getNumpyVerts(reference), mn.getNumpyVerts(candidate)
    if original.shape != moved.shape or not np.isfinite(moved).all():
        return False
    for start in range(0, len(original), 262_144):
        initial = original[start:start+262_144].astype(np.float64)
        block = moved[start:start+262_144].astype(np.float64)
        delta = block-initial
        length = np.linalg.norm(delta, axis=1)
        outside = length > tolerance
        block[outside] = initial[outside] + delta[outside]*(tolerance/length[outside, None])
        moved[start:start+262_144] = block
    candidate.points = mm.VertCoords(mn.fromNumpyArray(moved))
    candidate.invalidateCaches()
    return True


def verify_local_surface_bound(reference, candidate, tolerance, progress=lambda value: None,
                               acceleration=None, emit=lambda message: None, max_patch_faces=250_000):
    """Prove only changed patches; exactly identical faces have distance zero.

    Native local edits preserve vertex/face ids until pack(). Detect moved
    vertices and changed connectivity in bulk, including every incident face.
    Both changed patches must bound each other, so no sampled acceptance or
    assumption about an unchanged neighbourhood is needed.
    """
    from meshlib import mrmeshnumpy as mn
    before_v, after_v = mn.getNumpyVerts(reference), mn.getNumpyVerts(candidate)
    before_f, after_f = mn.getNumpyFaces(reference.topology), mn.getNumpyFaces(candidate.topology)
    changed_v = np.ones(max(len(before_v), len(after_v)), dtype=bool)
    shared = min(len(before_v), len(after_v))
    changed_v[:shared] = np.any(before_v[:shared] != after_v[:shared], axis=1)
    old_valid = mn.getNumpyBitSet(reference.topology.getValidFaces())[:len(before_f)]
    new_valid = mn.getNumpyBitSet(candidate.topology.getValidFaces())[:len(after_f)]
    old_changed, new_changed = old_valid.copy(), new_valid.copy()
    shared_faces = min(len(before_f), len(after_f))
    for start in range(0, shared_faces, 262_144):
        stop = min(shared_faces, start+262_144)
        a, b = before_f[start:stop], after_f[start:stop]
        same = (old_valid[start:stop] & new_valid[start:stop] & np.all(a == b, axis=1)
                & ~np.any(changed_v[a], axis=1))
        old_changed[start:stop] &= ~same
        new_changed[start:stop] &= ~same
    counts = (int(old_changed.sum()), int(new_changed.sum()))
    if counts == (0, 0):
        return {'verified': True, 'upper_bound_mm': 0., 'method': 'unchanged_surface'}
    if min(counts) == 0 or max(counts) > max_patch_faces:
        return {'verified': False, 'reason': 'local_proof_patch_limit', 'patch_faces': counts}
    old_patch = reference.cloneRegion(mn.faceBitSetFromBools(old_changed))
    new_patch = candidate.cloneRegion(mn.faceBitSetFromBools(new_changed))
    proof = verify_surface_bound(old_patch, new_patch, tolerance, progress,
                                 acceleration=acceleration, emit=emit)
    proof.update(reference='reconstructed_mesh_before_local_fix', patch_faces=counts,
                 unchanged_faces_skipped=int(old_valid.sum())-counts[0],
                 method='changed_patches_with_unchanged_face_identity')
    return proof


def verify_surface_bound(reference, candidate, tolerance, progress=lambda value: None,
                         max_depth=32, max_checks=None, acceleration=None, emit=lambda message: None, *, one_way=False):
    """Conservative adaptive bidirectional bound; uncertainty REJECTS simplification.

    Native parallel projection chooses useful reference triangles; bound arithmetic
    is float64 with a numerical margin. This is not exact-arithmetic certification.
    At a depth/work limit we report 'unconfirmed', never a false success based on samples.
    """
    from meshlib import mrmeshpy as mm, mrmeshnumpy as mn
    # Packing makes native face IDs correspond to the NumPy face rows.
    reference.pack()
    candidate.pack()
    meshes = (reference, candidate)
    faces = [mn.getNumpyFaces(m.topology) for m in meshes]
    vertices = [mn.getNumpyVerts(m).astype(np.float64) for m in meshes]
    if any(not np.isfinite(v).all() for v in vertices):
        return {'verified': False, 'reason': 'non_finite_coordinates'}
    directions = (0,) if one_way else (0, 1)
    total_faces = sum(len(faces[d]) for d in directions)
    if not all(len(f) for f in faces):
        return {'verified': False, 'reason': 'empty_surface'}
    max_checks = max_checks if max_checks is not None else max(1_000_000, total_faces * 16)
    scale = max(1.0, *(float(np.abs(v).max()) for v in vertices))
    margin = 256 * np.finfo(float).eps * scale
    limit = tolerance - margin
    if limit <= 0:
        return {'verified': False, 'reason': 'insufficient_numeric_resolution'}
    checked = 0
    completed = 0
    maximum = 0.0
    measured_maximum = 0.0
    for direction in directions:
        source_faces, source_verts = faces[direction], vertices[direction]
        target_faces, target_verts = faces[1 - direction], vertices[1 - direction]
        projector = Projector(meshes[1 - direction], mm, acceleration, emit)
        from .policy import DoubleTree
        oracle = DoubleTree(meshes[1-direction])
        batch_size = 16384
        neighbors = face_neighbors(target_faces)

        for start in range(0, len(source_faces), batch_size):
            initial = source_verts[source_faces[start:start + batch_size]]
            stack = [(initial, 0)]
            while stack:
                tris, depth = stack.pop()
                checked += len(tris)
                if checked > max_checks:
                    return {'verified': False, 'reason': 'verification_work_limit', 'checked_subtriangles': checked,
                            'max_deviation_mm': measured_maximum}
                centers = tris.mean(axis=1).astype(np.float32)
                projections = mm.std_vector_MeshProjectionResult()
                projector.findProjections(projections, mn.fromNumpyArray(centers), None, None,
                                          float(np.finfo(np.float32).max), 0)
                ids, distances = projection_arrays(projections, mm)
                errors = oracle.confirm(tris.mean(axis=1), np.sqrt(distances.astype(float)), tolerance)
                measured_maximum = max(measured_maximum, float(errors.max()))
                if (ids < 0).any() or (ids >= len(target_faces)).any():
                    return {'verified': False, 'reason': 'projection_failed'}
                # A sampled violation may safely reject a proposal; samples alone
                # are never used to ACCEPT it.
                if (errors > tolerance).any():
                    return {'verified': False, 'reason': 'sample_exceeds_tolerance', 'checked_subtriangles': checked,
                            'max_deviation_mm': measured_maximum}
                bounds = triangle_upper_bounds(tris, target_verts[target_faces[ids]])
                unresolved = np.flatnonzero(bounds > limit)
                if len(unresolved):
                    for edge in range(3):
                        unresolved = np.flatnonzero(bounds > limit)
                        if not len(unresolved):
                            break
                        ids0 = ids[unresolved]
                        # Edge slots are (0,1), (1,2), (2,0). Adjacent opposite
                        # vertices are precomputed once, no Python topology walks.
                        vertices4 = np.column_stack((target_faces[ids0, edge],
                            target_faces[ids0, (edge+1)%3], target_faces[ids0, (edge+2)%3],
                            neighbors[ids0, edge]))
                        bounds[unresolved] = np.minimum(bounds[unresolved],
                            quad_upper_bounds(tris[unresolved], target_verts[vertices4]))
                good = np.isfinite(bounds) & (bounds <= limit)
                if good.any():
                    maximum = max(maximum, float(bounds[good].max()) + margin)
                bad = tris[~good]
                if len(bad):
                    if depth >= max_depth:
                        return {'verified': False, 'reason': 'distance_not_confirmed', 'checked_subtriangles': checked,
                                'max_deviation_mm': measured_maximum}
                    # Bisect longest edge. Both children cover their whole parent.
                    lengths = np.stack([np.sum((bad[:, 0] - bad[:, 1]) ** 2, axis=1),
                                        np.sum((bad[:, 1] - bad[:, 2]) ** 2, axis=1),
                                        np.sum((bad[:, 2] - bad[:, 0]) ** 2, axis=1)], axis=1)
                    which = np.argmax(lengths, axis=1)
                    rows = np.arange(len(bad))
                    a, b, c = bad[rows, which], bad[rows, (which + 1) % 3], bad[rows, (which + 2) % 3]
                    middle = (a + b) * .5
                    children = np.concatenate([np.stack([a, middle, c], axis=1),
                                               np.stack([middle, b, c], axis=1)])
                    # Keep useful batch sizes instead of recursively splitting
                    # into six tiny groups by edge index; bound temporary memory.
                    for offset in range(0, len(children), batch_size):
                        stack.append((children[offset:offset + batch_size], depth + 1))
                progress(completed / total_faces)
            completed += len(initial)
            progress(completed / total_faces)
    return {'verified': True, 'upper_bound_mm': maximum, 'tolerance_mm': tolerance,
            'checked_subtriangles': checked, 'numeric_margin_mm': margin,
            'reference': 'target_surface' if one_way else 'repaired_mesh_before_simplification',
            'method': 'one_way_adaptive_convex_patch_bounds' if one_way else 'bidirectional_adaptive_convex_patch_bounds'}


def face_neighbors(faces):
    """Opposite vertex across each triangle edge; own opposite at boundaries."""
    from .orientation import edge_pairs
    n = len(faces)
    x, y, _, _, _ = edge_pairs(faces, int(faces.max())+1)
    result = faces[:, [2, 0, 1]].copy()
    result[x % n, x // n] = faces[y % n, (y // n + 2) % 3]
    result[y % n, y // n] = faces[x % n, (x // n + 2) % 3]
    return result


class ProjectionLayoutError(ValueError):
    """Pinned native ABI differs; never silently degrade to a Python loop."""


def propose_reduction_by_shell(mesh, mm, settings, progress, error_scale=1.0, *, preserve_planar_corners=False,
                               min_faces=200):
    """Decimate every large shell on its own; shells below min_faces stay untouched.

    A whole-mesh pass can collapse a tiny shell or press two neighbouring shells into each other, and the caller
    then rejects the entire simplification. Per-shell passes keep the shell count by construction and a shell
    whose reduced copy is not a single closed positive solid without self-intersections simply keeps its original."""
    source = mm.Mesh(mesh)
    source.pack()
    regions = sorted(mm.MeshComponents.getAllComponents(mm.MeshPart(source)), key=lambda region: -region.count())
    merged = mm.Mesh()
    per_shell, kept = [], 0
    for index, region in enumerate(regions):
        part = source.cloneRegion(region)
        reduced, stages, note = part, [], None
        box = part.computeBoundingBox()
        diagonal = float((box.max - box.min).length())
        # A shell cannot be simplified by more than a fraction of its own size without ceasing to be a solid.
        scale = min(error_scale, 0.15*diagonal/settings.quality_mm)
        if region.count() >= min_faces and scale >= 0.01:
            try:
                reduced, stages = propose_reduction(part, mm, settings, progress, scale,
                                                    preserve_planar_corners=preserve_planar_corners)
                collisions = mm.findSelfCollidingTrianglesBS(mm.MeshPart(reduced)).count()
                single = mm.MeshComponents.getNumComponents(mm.MeshPart(reduced)) == 1
                if not (reduced.topology.isClosed() and single and not collisions and reduced.volume() > 0):
                    reduced, stages, note = part, [], 'kept_original_invalid_reduction'
            except (RuntimeError, MemoryError):
                reduced, stages, note = part, [], 'kept_original_native_error'
        else:
            note = 'kept_small_shell'
        kept += note is not None
        per_shell.append((region.count(), reduced.topology.numValidFaces(), stages, note))
        merged.addMesh(reduced)
    passes = max((len(stages) for _, _, stages, _ in per_shell), default=0)
    aggregated = []
    for number in range(passes):
        template = next(stages[number] for _, _, stages, _ in per_shell if len(stages) > number)
        before = after = 0
        for original, final, stages, _ in per_shell:
            if len(stages) > number:
                before += stages[number]['before']
                after += stages[number]['after']
            else:   # shell finished earlier or was kept: it contributes its current size
                before += stages[-1]['after'] if stages else original
                after += stages[-1]['after'] if stages else original
        aggregated.append(dict(template, before=before, after=after, shells=len(per_shell),
                               shells_kept_unreduced=int(kept)))
    return merged, aggregated


def projection_arrays(projections, mm):
    """Guard the SDK's 32-byte POD records before exposing NumPy views."""
    message = ('Несовместимая раскладка проекций MeshLib. Требуется версия '
               '3.1.4.297; переустановите зависимости или обновите приложение. '
               '[projection_layout_mismatch]')
    try:
        layout = (mm.MeshProjectionResult._offsetof_proj, mm.PointOnFace._offsetof_face,
                  mm.MeshProjectionResult._offsetof_mtp, mm.MeshProjectionResult._offsetof_distSq)
        if layout != (0, 0, 16, 28):
            raise ProjectionLayoutError(message)
        n = len(projections)
        if not n:
            return np.empty(0, np.int32), np.empty(0, np.float32)
        pointer = projections.data_pointer()
        if not pointer:
            raise ProjectionLayoutError(message)
        buffer = (ctypes.c_ubyte * (32*n)).from_address(pointer)
        ids = np.ndarray((n,), dtype=np.int32, buffer=buffer, offset=0, strides=(32,))
        distances = np.ndarray((n,), dtype=np.float32, buffer=buffer, offset=28, strides=(32,))
        for i in {0, n-1}:
            if int(ids[i]) != int(projections[i].proj.face) or not np.isclose(
                    distances[i], projections[i].distSq, rtol=0, atol=0, equal_nan=True):
                raise ProjectionLayoutError(message)
        return ids, distances
    except (AttributeError, TypeError) as exc:
        raise ProjectionLayoutError(message) from exc


def _project_max(source, target, mm, cache, reuse):
    """Compute one directed maximum. Only reuse a projector for an immutable target."""
    from meshlib import mrmeshnumpy as mn
    from .compute import unmatched_vertices
    count = source.topology.numValidVerts()
    if count < 10000 or count != len(source.points.vec_):
        return None
    report = cache['acceleration']
    gpu = report.get('cuda_available') and not report.get('projection_fallback')
    if not gpu and (not cache.get('endpoint_pass') or target.topology.numValidVerts() < count//2):
        return None
    vertices = mn.getNumpyVerts(source)
    if cache.get('endpoint_pass'):
        unseen = unmatched_vertices(vertices, target)
        if unseen is not None and len(unseen) < count*.75:
            vertices = vertices[unseen]
        elif not gpu:
            return None
    if not len(vertices):
        return 0.
    projector = cache.get('reference') if reuse else None
    if projector is None or projector.mesh is not target:
        projector = Projector(target, mm, report)
        if reuse:
            cache['reference'] = projector
    from .policy import DoubleTree
    oracle = getattr(projector, 'oracle', None)
    if oracle is None:
        oracle = projector.oracle = DoubleTree(target)
    peak = 0.
    for start in range(0, len(vertices), 131072):
        batch = mn.fromNumpyArray(np.ascontiguousarray(vertices[start:start+131072], dtype=np.float32))
        projections = mm.std_vector_MeshProjectionResult()
        projector.findProjections(projections, batch, None, None, float(np.finfo(np.float32).max), 0)
        faces, squared = projection_arrays(projections, mm)
        if (len(faces) != len(batch) or (faces < 0).any() or (squared < 0).any()
                or not np.isfinite(squared).all()):
            return None
        xyz = vertices[start:start+len(squared)]
        verified = np.sqrt(squared.astype(float))
        if projector.gpu:
            oracle.guard_cuda(xyz, faces, verified, cache['quality'])
        oracle.confirm(xyz, verified, cache['quality'])
        peak = max(peak, float(verified.max())**2)
    return peak


def one_way_distance_sq(source, target, mm, *, cap_sq=float(np.finfo(np.float32).max), cache=None, reuse=False):
    """All incident source vertices to the target surface, with a native fallback."""
    if cache is not None:
        try:
            squared = _project_max(source, target, mm, cache, reuse)
            if squared is not None:
                return squared
        except (MemoryError, RuntimeError, ValueError, TypeError):
            pass
    return mm.findMaxDistanceSqOneWay(mm.MeshPart(target), mm.MeshPart(source), None, cap_sq)


def measured_distance(reference, candidate, mm, measurements=None, cutoff=None, cache=None):
    """Measure both vertex-to-surface directions, or establish that a candidate already fails."""
    cap_sq = float(np.finfo(np.float32).max)
    if cutoff is not None:
        # Round outward so that hitting the SDK's float32 cap always exceeds cutoff.
        cap_sq = float(np.nextafter(np.float32(cutoff**2), np.float32(np.inf)))
        if measurements is not None:
            measurements['measurement_cap_mm'] = math.sqrt(cap_sq)
    largest = 0.
    for name, source, target in (('result_to_source_mm', candidate, reference),
                                 ('source_to_result_mm', reference, candidate)):
        squared = one_way_distance_sq(source, target, mm, cap_sq=cap_sq, cache=cache, reuse=target is reference)
        if not math.isfinite(squared) or squared < 0:
            return math.inf
        distance = math.sqrt(squared)
        if measurements is not None:
            measurements[name] = distance
        largest = max(largest, distance)
        if cutoff is not None and squared >= cap_sq:
            if measurements is not None:
                measurements['max_is_lower_bound'] = True
            break
    return largest


REASONS = {
    'back_plane_tilt': 'Не подтверждена плоскостность задней заплатки после упрощения.',
    'level_set_distance_exceeds_step': 'Измеренное отклонение от сетки после закрытия дыр превышает выбранный шаг.',
    'self_intersections': 'После упрощения остались пересекающиеся грани.',
    'volume_changed': 'Упрощение меняет объём исправленного тела более чем на 2%.',
    'genus_changed': 'После упрощения изменилось число сквозных отверстий.',
    'export_validation_failed': 'Итоговый STL не прошёл проверку; восстановлена предыдущая стадия из памяти.',
    'topology_changed': 'После упрощения появились дыры или самопересечения.',
    'duplicate_edges_or_faces': 'После упрощения появились кратные рёбра или двойные грани.',
    'kept_shell_count_changed': 'После упрощения изменилось число оболочек.',
    'sample_exceeds_tolerance': 'Измеренное отклонение превышает заданный допуск.',
    'distance_not_confirmed': 'Не удалось подтвердить допуск на всей поверхности.',
    'verification_work_limit': 'Достигнут предел объёма строгой проверки.',
    'projection_failed': 'Не удалось вычислить проекции для строгой проверки.',
    'no_reducible_edges': 'При этих ограничениях нет рёбер, доступных для упрощения.',
    'non_finite_coordinates': 'В координатах обнаружены NaN/inf.',
    'insufficient_numeric_resolution': 'Недостаточная численная точность координат.',
    'native_error': 'Нативная библиотека не завершила упрощение.',
}


def reason_text(code):
    return REASONS.get(code, 'Упрощение не завершено.') + f' [{code}]'
