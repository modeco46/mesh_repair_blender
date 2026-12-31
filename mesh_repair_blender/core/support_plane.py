"""Recover an intersecting fold confined to a single exterior support plane.

Used only after the ordinary, topology-preserving local repairs failed.
All rim edges, including those of bores, must survive with their winding.
"""
import numpy as np

from .work import capacity, limit


def _normals(v, f):
    a, b, c = v[f].transpose(1, 0, 2)
    return np.cross(b-a, c-a)


def _rim(f):
    """Directed boundary, rejecting non-manifold edges and pinched contours."""
    edges = np.column_stack((f.ravel(), np.roll(f, -1, axis=1).ravel()))
    _, first, ids, counts = np.unique(np.sort(edges, axis=1), axis=0, return_index=True,
                                      return_inverse=True, return_counts=True)
    forward = np.bincount(ids.ravel(), weights=(edges[:, 0] < edges[:, 1]))
    if counts.max() > 2 or np.any(forward[counts == 2] != 1):
        return {}
    border = edges[first[counts == 1]]
    following = dict(border.tolist())
    if len(following) != len(border) or set(following) != set(following.values()):
        return {}
    return following


def _rings(boundary):
    remaining = boundary.copy()
    while remaining:
        start = next(iter(remaining))
        ring = [start]
        while (point := remaining.pop(ring[-1])) != start:
            ring.append(point)
        yield np.asarray(ring)


def _plate(mesh, hits, v, f, mm, q):
    from meshlib import mrmeshnumpy as mn
    from .intersections import _region
    near = f[mn.getNumpyBitSet(_region(mesh, hits, mm, 2))]
    normals = _normals(v, near)
    sizes = np.linalg.norm(normals, axis=1)
    band = .005*q
    # Large triangles give more stable planes than the thin intersecting slivers.
    for i in sizes.argsort()[:-13:-1]:
        if sizes[i] == 0:
            break
        normal = normals[i]/sizes[i]
        offset = v[near[i, 0]] @ normal
        if np.any(np.abs(v[f[hits]] @ normal-offset).min(1) > band):
            continue
        height = v @ normal-offset
        if height.max() > band or height.min() >= -band:
            continue
        mask = (height >= -band)[f].all(axis=1)
        cap = capacity(len(f))['sheet_faces']
        if mask.sum() > cap:
            limit('support_plane:faces', mask.sum(), cap, 'next_plane')
            continue
        if not mask[hits].any() or mask.sum() < 3:
            continue
        part = mm.MeshPart(mesh, mn.faceBitSetFromBools(mask))
        if len(mm.MeshComponents.getAllComponents(part)) == 1:
            return mask, normal


def _handles(mesh, mask, hits, mm, old, boundary, rings, backwards):
    """A real handle away from the intersections must never be flattened."""
    from meshlib import mrmeshnumpy as mn
    chi = len(np.unique(old)) - (len(old)+len(boundary))//2
    if chi == 2-len(rings):
        return 0
    if chi != -len(rings):  # allow at most one handle entirely in the folded layer
        return None
    from .intersections import _region
    # A fold can cross a triangle edge. Include only edge-on or reversed
    # neighbours of a hit, never an unconnected handle elsewhere on the plane.
    cut = mask.copy()
    cut[hits] = False
    neighbours = mn.getNumpyBitSet(_region(mesh, hits, mm, 1))
    cut[mask] &= ~(neighbours[mask] & backwards)
    parts = mm.MeshComponents.getAllComponents(mm.MeshPart(mesh, mn.faceBitSetFromBools(cut)))
    if not 1 <= len(parts) <= 32:
        return None
    for region in parts:
        patch = mesh.cloneRegion(region)
        patch.pack()
        topo = patch.topology
        chi = topo.numValidVerts()-topo.undirectedEdgeSize()+topo.numValidFaces()
        if chi != 2-len(topo.findHoleRepresentiveEdges()):
            return None
    return 1


def _positions(v, sides, rings, axes, q):
    """A collapsed triangular opening may have become a line in float32.

    Keep its three sides. Never close it with a cap or reverse a wall.
    """
    from .intersections import _pairs
    tiny = [r for r in rings if len(r) == 3 and np.linalg.norm(np.ptp(v[r], axis=0)) <= .001*q
            and _normals(v, r[None, :])[0, axes[2]] == 0]
    if not tiny:
        yield v, 0.
        return
    if len(tiny) != 1:
        return
    ring = tiny[0]
    near = sides[np.isin(sides, ring).any(axis=1)]
    if not 3 <= len(near) <= 256:
        return
    ids, local = np.unique(near.ravel(), return_inverse=True)
    initial = _normals(v, near)
    centre = v[ring].mean(axis=0)
    w = v.copy()
    for phase in range(18):
        angle = (phase-6*np.arange(3))*np.pi/9
        offset = np.zeros((3, 3))
        offset[:, axes[:2]] = np.column_stack((np.cos(angle), np.sin(angle)))
        w[ring] = (centre+.004*q*offset).astype(np.float32)
        shift = float(np.linalg.norm(w[ring]-v[ring], axis=1).max())
        if shift > .01*q or np.any((_normals(w, near)*initial).sum(axis=1) <= 0):
            continue
        if not len(_pairs(w[ids], local.reshape(-1, 3))):
            yield w, shift


def _bound(v, old, new, axes, normal, shift, q, acceleration):
    """Bound the two patches without sampling the whole planar surface.

    Both oriented projections have the same directed boundary. At regular
    points their signed covering counts therefore agree. Every new face
    projects positively, so all of it is covered by the old projection.
    Old material outside the new projection has zero signed count and must
    also be covered by a backwards face. Bound those faces (and all edge-on
    faces) separately. The slab width bounds distances along the dropped
    axis. The small rim move applies to all incident triangles by convexity.
    """
    from meshlib import mrmeshnumpy as mn
    from .reduction import verify_surface_bound

    def patch(rows):
        ids, local = np.unique(rows.ravel(), return_inverse=True)
        m = mn.meshFromFacesVerts(local.reshape(-1, 3), v[ids])
        if m.topology.numValidFaces() != len(rows):
            raise ValueError('incomplete projection patch')
        return m

    height = v[np.unique(old)] @ normal
    width = float(np.ptp(height)/abs(normal[axes[2]]))
    if width > .025*q:
        return
    sign = np.sign(normal[axes[2]])
    if (_normals(v, new)[:, axes[2]]*sign <= 0).any():
        return
    back = old[_normals(v, old)[:, axes[2]]*sign <= 0]
    cap = capacity(len(old))['exact_hits']
    if len(back) > cap:
        limit('support_plane:reversed', len(back), cap, 'local_repair')
        return
    if not len(back):
        return
    proof = verify_surface_bound(patch(back), patch(new), .25*q, max_checks=65536,
                                 acceleration=acceleration, one_way=True)
    if proof['verified']:
        return dict(method='oriented_projection', verified=True, width_mm=width, rim_shift_mm=shift,
                    reversed_or_edge_on=len(back), patch_faces=(len(old), len(new)),
                    upper_bound_mm=width+shift+float(proof['upper_bound_mm']))


def recover(mesh, hits, mm, q, acceleration):
    import manifold3d
    from meshlib import mrmeshnumpy as mn
    caps = capacity(mesh.topology.numValidFaces())
    if len(hits) > caps['plate_hits']:
        limit('support_plane:hits', len(hits), caps['plate_hits'], 'local_repair')
        return
    if not len(hits):
        return
    v = mn.getNumpyVerts(mesh).astype(np.float64, copy=False)
    f = mn.getNumpyFaces(mesh.topology)
    plate = _plate(mesh, hits, v, f, mm, q)
    if plate is None:
        return
    mask, normal = plate
    old, sides = f[mask], f[~mask]
    boundary = _rim(old)
    if len(boundary) > caps['fold_edges']:
        limit('support_plane:rim', len(boundary), caps['fold_edges'], 'local_repair')
        return
    if len(boundary) < 3:
        return
    rings = list(_rings(boundary))
    count_cap = 128+int(np.sqrt(len(old)))
    if len(rings) > count_cap:
        limit('support_plane:rings', len(rings), count_cap, 'local_repair')
        return
    if not rings or min(map(len, rings)) < 3:
        return
    k = int(np.abs(normal).argmax())
    backwards = _normals(v, old)[:, k]*normal[k] <= 0
    handles = _handles(mesh, mask, hits, mm, old, boundary, rings, backwards)
    if handles is None:
        return
    x, y = (k+1)%3, (k+2)%3
    axes = (x, y, k) if normal[k] > 0 else (y, x, k)
    rim = np.concatenate(rings)
    for w, shift in _positions(v, sides, rings, axes, q):
        polygons = [w[r][:, axes[:2]] for r in rings]
        local = manifold3d.triangulate(polygons, epsilon=0., allow_convex=False)
        if len(local) != len(rim)+2*len(rings)-4 or local.min() < 0 or local.max() >= len(rim):
            continue
        new = rim[local]
        if _rim(new) != boundary:
            continue
        proof = _bound(w, old, new, axes, normal, shift, q, acceleration)
        if not proof:
            continue
        rows = np.vstack((sides, new))
        used = np.zeros(len(w), dtype=bool)
        used[rows] = True
        mapping = np.cumsum(used, dtype=np.int32)-1
        trial = mn.meshFromFacesVerts(mapping[rows], w[used])
        if trial.topology.numValidFaces() != len(rows) or trial.topology.numValidVerts() != used.sum():
            continue
        proof.update(folded_handles=handles, contours=len(rings))
        return trial, proof
