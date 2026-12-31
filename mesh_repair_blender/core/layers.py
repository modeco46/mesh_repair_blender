"""OP-10. Classify both sides of a sheet instead of evaluating winding on a face."""
import numpy as np

from .work import capacity, limit


def sides(solid, triangles, mm, h):
    from meshlib import mrmeshnumpy as mn
    a, b, c = triangles.transpose(1, 0, 2)
    n = np.cross(b-a, c-a)
    length = np.linalg.norm(n, axis=1)
    n /= np.maximum(length[:, None], 1.e-30)
    center = triangles.mean(axis=1)
    # Probe on opposite sides. A single winding at the centroid is singular.
    delta = np.maximum(h/64, 4*np.spacing(np.abs(center).max(axis=1).astype(np.float32)))
    delta = np.minimum(delta, h/4)
    points = np.stack((center-n*delta[:, None], center+n*delta[:, None])).astype(np.float32)
    values = mm.std_vector_float()
    mm.IFastWindingNumber.calcFromVector(mm.FastWindingNumber(solid), values,
        mn.fromNumpyArray(points.reshape(-1, 3)), 3.)
    w = np.fromiter(values, dtype=np.float64).reshape(2, -1)
    reliable = ((length > 0) & np.any(points[0] != points[1], axis=1) & np.isfinite(w).all(axis=0)
                & (np.abs(w-np.rint(w)) < .15).all(axis=0))
    interior = reliable & (w.min(axis=0) > .5)
    exterior = reliable & (np.abs(w).max(axis=0) < .5)
    reversed_wall = reliable & (w[0] < .5) & (w[1] > .5)
    return interior, exterior, reversed_wall


def peel(mesh, patch, mm, h, log):
    """Remove only redundant sheets. A reversed boundary is still a boundary."""
    from meshlib import mrmeshnumpy as mn
    rows = np.flatnonzero(mn.getNumpyBitSet(patch))
    cap = capacity(mesh.topology.numValidFaces())['patch_faces']
    if not 0 < len(rows) <= cap:
        limit('OP-10:faces', len(rows), cap, 'regional_boolean')
        raise ValueError('layer_work_budget')
    tri = mn.getNumpyVerts(mesh)[mn.getNumpyFaces(mesh.topology)[rows]]
    inside, outside, reverse = sides(mesh, tri, mm, h)
    log.update(interior=int(inside.sum()), exterior=int(outside.sum()), reversed_wall=int(reverse.sum()))
    redundant = inside | outside
    if not redundant.any():
        raise ValueError('no_redundant_layer')
    remove = np.zeros(mesh.topology.faceSize(), bool)
    remove[rows[redundant]] = True
    trial = mm.Mesh(mesh)
    trial.deleteFaces(mn.faceBitSetFromBools(remove))
    trial.pack()
    if not trial.topology.isClosed():
        if not mesh.topology.isClosed():
            raise ValueError('unprotected_boundary')
        # Only the newly exposed rim can move. Never bridge a distant gap.
        log['stitched_vertices'] = mm.uniteCloseVertices(trial, .25*h, True)
        trial.pack()
    if not trial.topology.isClosed() or not trial.topology.numValidFaces():
        raise ValueError('unmatched_layer_boundary')
    return trial


def supported_skins(mesh, mm, q, log):
    """An open duplicated skin over an already complete closed body.

    Require an independent positive solid, two-sided winding evidence and
    a continuous one-way bound for the whole redundant component. Ambiguous
    sheets are left to the normal rim/union path.
    """
    from meshlib import mrmeshnumpy as mn
    from .reduction import verify_surface_bound
    from .engine import diagnostics, valid
    from .transfer import indexable
    from .policy import DoubleTree
    n = mesh.topology.numValidFaces()
    count = mm.MeshComponents.getNumComponents(mm.MeshPart(mesh))
    if count < 2 or mesh.topology.isClosed():
        return mesh
    if count*((n+7)//8) > 64*1024**2:
        limit('OP-10:component_bytes', count*((n+7)//8), 64*1024**2, 'rim_repair')
        return mesh
    core = mm.FaceBitSet()
    for region in mm.MeshComponents.getAllComponents(mm.MeshPart(mesh)):
        if not mesh.topology.findHoleRepresentiveEdges(region) and mesh.volume(region) > 0:
            core |= region
    if not core.any() or core.count() == n:
        return mesh
    active = mesh.topology.getValidFaces()-core
    cap = min(128000, max(capacity(n)['patch_faces'], n//2))
    if active.count() > cap:
        limit('OP-10:open_faces', active.count(), cap, 'rim_repair')
        return mesh
    solid = mesh.cloneRegion(core)
    loose = mesh.cloneRegion(active)
    loose.pack()
    xyz = mn.getNumpyVerts(loose)
    tree = DoubleTree(solid)
    if tree.query(xyz)[0].max() > q*.5:
        return mesh
    tri = xyz[mn.getNumpyFaces(loose.topology)]
    inner, outer, reverse = sides(solid, tri, mm, q)
    log.update(op='OP-10', interior=int(inner.sum()), exterior=int(outer.sum()), reversed_wall=int(reverse.sum()))
    if not np.all(inner | outer) or not valid(diagnostics(solid, mm)) or not indexable(solid, mm):
        return mesh
    proof = verify_surface_bound(loose, solid, q*.5, max_checks=max(32768, 8*len(tri)), one_way=True)
    log['support'] = proof
    if not proof['verified']:
        return mesh
    log.update(accepted=True, removed_faces=active.count())
    return solid


def filter_slivers(mesh, core_faces, slivers, mm, q, log):
    """Classify complete Boolean slivers independently against a fixed core.

    A buried sliver can be far from the exterior. It must not prevent a
    different, surface-supported sliver from passing its one-way bound.
    An isolated positive solid is never deleted by a thickness test alone.
    """
    from meshlib import mrmeshnumpy as mn
    from .policy import DoubleTree
    from .reduction import verify_surface_bound
    core = mesh.cloneRegion(core_faces)
    rows = np.flatnonzero(mn.getNumpyBitSet(slivers))
    tri = mn.getNumpyVerts(mesh)[mn.getNumpyFaces(mesh.topology)[rows]].astype(np.float64)
    interior, _, _ = sides(core, tri, mm, q)
    tree = DoubleTree(core)
    distances = tree.query(tri.reshape(-1, 3))[0].reshape(-1, 3)
    # Interior sheets need independent evidence at corners and edge midpoints.
    # Near the wall, prove support for the entire triangle instead.
    deep = interior & (distances.min(axis=1) > q*.5)
    if deep.any():
        points = tri[deep]
        samples = np.concatenate((points, (points+np.roll(points, 1, axis=1))*.5), axis=1)
        winding = mm.std_vector_float()
        mm.IFastWindingNumber.calcFromVector(mm.FastWindingNumber(core), winding,
            mn.fromNumpyArray(samples.reshape(-1, 3).astype(np.float32)), 3.)
        weights = np.fromiter(winding, dtype=np.float64).reshape(-1, 6)
        deep[deep] = (np.isfinite(weights) & (weights > .85)).all(axis=1)

    removed, near = mm.FaceBitSet(), mm.FaceBitSet()
    for region in mm.MeshComponents.getAllComponents(mm.MeshPart(mesh, slivers)):
        ids = np.searchsorted(rows, np.flatnonzero(mn.getNumpyBitSet(region)))
        if deep[ids].all():
            removed |= region
        elif distances[ids].max() <= q*.5:
            near |= region
    log.update(op='OP-10', interior_faces=removed.count(), near_faces=near.count())
    if near.any():
        proof = verify_surface_bound(mesh.cloneRegion(near), core, q*.5, one_way=True,
                                     max_checks=max(65536, 32*near.count()), acceleration={'cuda_disabled': True})
        log['proof'] = proof
        if proof['verified']:
            removed |= near
    log.update(removed_faces=removed.count(), retained_faces=len(rows)-removed.count())
    return slivers-removed
