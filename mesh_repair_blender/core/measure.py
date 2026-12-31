"""Measure both directions. Every non-zero decision has a spatial witness."""
import math

import numpy as np
from .adaptive import check_deadline
from .compute import Projector, coincident_indices
from .deviation import inside_flags
from .policy import DoubleTree, Policy
from .reduction import projection_arrays, triangle_upper_bounds
from .surface_fit import MAX_SAMPLES
from .work import capacity, limit

CENTER = np.full((1, 3), 1./3)
EDGE = (np.eye(3)+np.roll(np.eye(3), -1, axis=1))*.5
CORNERS = np.eye(3)
CHILDREN = np.array([[CORNERS[i], EDGE[(i+1) % 3], EDGE[i]] for i in range(3)] + [list(EDGE)])


class Direction:
    def __init__(self, source, target, mm, q, acceleration, exterior, deadline, *, reverse=False):
        from meshlib import mrmeshnumpy as mn
        self.vertices = mn.getNumpyVerts(source)
        self.faces = mn.getNumpyFaces(source.topology)
        self.target, self.mm, self.exterior = target, mm, exterior
        self.reverse = reverse
        self.q, self.deadline = q, deadline
        self.tree = DoubleTree(target)
        self.projector = Projector(target, mm, acceleration)
        self.peak = self.vertex_peak = 0.
        self.bad = self.bad_vertices = self.unresolved = self.samples = 0
        self.regions = []
        self.remaining = 16384
        self.max_sites = capacity(len(self.faces))['witnesses']

    def sample(self, xyz, faces, bary, kind, *, exact=False):
        from meshlib import mrmeshnumpy as mn
        check_deadline(self.deadline)
        self.samples += len(xyz)
        if exact:
            dist, ids, _ = self.tree.query(xyz)
        else:
            buf = self.mm.std_vector_MeshProjectionResult()
            pts = mn.fromNumpyArray(np.ascontiguousarray(xyz, np.float32))
            self.projector.findProjections(buf, pts, None, None, float(np.finfo(np.float32).max), 0)
            ids, sq = projection_arrays(buf, self.mm)
            if len(ids) != len(xyz) or (ids < 0).any() or not np.isfinite(sq).all() or (sq < 0).any():
                raise ValueError('Нет проекций на опорную поверхность.')
            dist = np.sqrt(sq.astype(float))
            if self.projector.gpu:
                self.tree.guard_cuda(xyz, ids, dist, self.q)
        # Occluded source surfaces need not be reproduced by a solid union.
        inside = inside_flags(xyz, dist, self.target, self.mm, self.q) if self.exterior else None
        if not exact:
            self.tree.confirm(xyz, dist, self.q, exterior=None if inside is None else ~inside)
        if inside is not None:
            dist[inside] = 0.
        peak = float(dist.max(initial=0.))
        self.peak = max(self.peak, peak)
        bad = np.flatnonzero(dist > self.q)
        self.bad += len(bad)
        if kind == 'vertex':
            self.vertex_peak = max(self.vertex_peak, peak)
            self.bad_vertices += len(bad)
        if len(bad):
            worst = bad[np.argsort(-dist[bad], kind='stable')[:self.max_sites]]
            distances, nearest, projected = self.tree.query(xyz[worst])
            for i, face, p, d in zip(worst, nearest, projected, distances):
                self.regions.append(dict(direction='exterior_to_result' if self.reverse else 'result_to_input',
                    type=kind, face=int(faces[i]), barycentric=bary[i].tolist(), point_mm=xyz[i].tolist(),
                    target_face=int(face), projection_mm=p.tolist(), distance_mm=float(d), excess_mm=float(d-self.q)))
            self.regions.sort(key=lambda r: (-r['distance_mm'], r['point_mm']))
            del self.regions[self.max_sites:]
        return ids.copy(), dist, inside

    def refine(self, face_ids, triangles, center_ids, depths=5):
        """Tighten an upper bound by convexity, then bisect all three edges.

        Unknown leaves consume no additional time once the job quota is spent.
        Never certify a one-sided interior exclusion by a distance to its shell.
        """
        from meshlib import mrmeshnumpy as mn
        if not hasattr(self, 'support'):
            self.support = (mn.getNumpyVerts(self.target), mn.getNumpyFaces(self.target.topology))
        v, f = self.support
        guard = 64*np.finfo(float).eps*max(1., self.tree.diagonal, abs(v.max()), abs(v.min()))
        maybe = triangle_upper_bounds(triangles, v[f[center_ids]]) + guard > self.q
        face_ids = face_ids[maybe]
        if not len(face_ids):
            return
        bary = np.broadcast_to(CORNERS, (len(face_ids), 3, 3))
        for _ in range(depths):
            count = min(len(face_ids), self.remaining//4)
            self.unresolved += len(face_ids)-count
            if not count:
                return
            self.remaining -= 4*count
            face_ids = np.repeat(face_ids[:count], 4)
            bary = (CHILDREN @ bary[:count, None]).reshape(-1, 3, 3)
            tri = bary @ self.vertices[self.faces[face_ids]]
            xyz = tri.mean(axis=1)
            ids, d, inside = self.sample(xyz, face_ids, bary.mean(axis=1), 'subface', exact=True)
            radius = np.linalg.norm(tri-xyz[:, None], axis=2).max(axis=1)
            upper = np.minimum(d+radius, triangle_upper_bounds(tri, self.tree.v[self.tree.f[ids]]))
            maybe = (upper+guard > self.q) & (d <= self.q)
            if inside is not None:
                maybe |= inside
            face_ids, bary = face_ids[maybe], bary[maybe]
            if not len(face_ids):
                return
        self.unresolved += len(face_ids)

    def run(self, changed, refine):
        ids = np.flatnonzero(changed)
        from meshlib import mrmeshnumpy as mn
        if not len(ids):
            return self
        # An identical target vertex or edge has exactly zero distance.
        # False negatives in the hash only cost another projection.
        matching = coincident_indices(self.vertices, mn.getNumpyVerts(self.target))
        tf = mn.getNumpyFaces(self.target.topology)
        n = len(self.target.points.vec_)
        target_edges = None
        if len(ids)*16 > len(tf):
            u, v = tf.ravel(), np.roll(tf, 1, axis=1).ravel()
            target_edges = np.unique(np.minimum(u, v).astype(np.int64)*n+np.maximum(u, v))
        seen = np.zeros(len(self.vertices), bool)
        for offset in range(0, len(ids), 16384):
            rows = ids[offset:offset+16384]
            f = self.faces[rows]
            tri = self.vertices[f]
            center_ids, _, _ = self.sample(tri.mean(axis=1), rows, np.broadcast_to(CENTER, (len(rows), 3)), 'center')
            # One witness per distinct vertex / undirected edge within the block.
            verts, index = np.unique(f.ravel(), return_index=True)
            missing = (matching[verts] == -1) & ~seen[verts]
            seen[verts] = True
            if missing.any():
                slots = index[missing]
                self.sample(self.vertices[verts[missing]], rows[slots//3], CORNERS[slots % 3], 'vertex')
            a, b = f.ravel().astype(np.int64), np.roll(f, 1, axis=1).ravel().astype(np.int64)
            code = np.minimum(a, b)*len(self.vertices)+np.maximum(a, b)
            index = np.unique(code, return_index=True)[1]
            if target_edges is not None:
                u, v = matching[a[index]], matching[b[index]]
                keys = np.minimum(u, v)*n+np.maximum(u, v)
                loc = np.searchsorted(target_edges, keys).clip(max=len(target_edges)-1)
                index = index[target_edges[loc] != keys]
            if len(index):
                self.sample((self.vertices[a[index]]+self.vertices[b[index]])*.5, rows[index//3], EDGE[index % 3], 'edge')
            if refine and not self.bad and self.remaining >= 4:
                self.refine(rows, tri, center_ids)
            else:
                self.unresolved += len(rows)
        return self


def measure(source, candidate, mm, q, acceleration, audit, deadline=math.inf, *, defects=None, refine=True, both_sides=False):
    from .canonical import changed
    audit['accepted'] = False
    check_deadline(deadline)
    meshes = []
    for mesh in (source, candidate):
        if mesh.topology.numValidVerts() != len(mesh.points.vec_) or mesh.topology.faceSize() != mesh.topology.numValidFaces():
            mesh = mm.Mesh(mesh)
            mesh.pack()
        meshes.append(mesh)
    source, candidate = meshes
    a, b = changed(source, candidate)
    audit.update(identical_faces=int((~a).sum()), dirty_faces=[int(a.sum()), int(b.sum())])
    out = Direction(candidate, source, mm, q, acceleration, False, deadline).run(b, refine)
    back = Direction(source, candidate, mm, q, acceleration, not both_sides, deadline, reverse=True).run(a, refine)
    audit['vertices'] = dict(result_to_operands_mm=out.vertex_peak, exterior_to_result_mm=back.vertex_peak,
                             exterior_over_tolerance=back.bad_vertices, accepted=max(out.vertex_peak, back.vertex_peak) <= q)
    regions = sorted(out.regions+back.regions, key=lambda r: (-r['distance_mm'], r['point_mm']))[:max(out.max_sites, back.max_sites)]
    if len(regions) < out.bad+back.bad:
        limit('measurement:witnesses', out.bad+back.bad, len(regions), 'ranked_clusters')
    peak = max(out.peak, back.peak)
    unresolved = out.unresolved + back.unresolved
    decision = Policy(q, out.tree.diagonal).judge(peak, regions, bound=unresolved == 0)
    audit['oracle'] = dict(backend='cpu_float64', beta_mm=Policy(q, out.tree.diagonal).beta,
                           coordinate_guard_mm=max(out.tree.roundoff, back.tree.roundoff))
    audit.update(result_to_input_mm=out.peak, exterior_to_result_mm=back.peak,
                 samples=out.samples+back.samples, cpu_double_samples=out.tree.confirmed+back.tree.confirmed,
                 over_count=out.bad+back.bad, unresolved_triangles=unresolved, **decision.record())
    if defects is not None and q < peak <= 2*q and out.bad+back.bad <= MAX_SAMPLES:
        # Keep the original fixed-topology fitting operation available as a proposal.
        for side, reverse in ((out, False), (back, True)):
            selected = [r for r in side.regions if r['type'] == 'vertex'] if not audit['vertices']['accepted'] else side.regions
            if selected:
                defects.extend((p, reverse) for p in sorted({tuple(r['point_mm']) for r in selected}))
                break
    return decision
