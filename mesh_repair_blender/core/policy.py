"""Separate nominal tolerance, local exceptions and actual evidence of a bound."""
from dataclasses import dataclass, field, asdict
import math

import numpy as np

LOCAL_FACTOR = 1.12
MAX_REGIONS = 8
REGION_RADIUS_IN_STEPS = 4
MAX_AREA_FRACTION = .005


@dataclass
class Verdict:
    level: str = 'UNKNOWN'
    max_mm: float | None = None
    regions: list = field(default_factory=list)
    bound_valid: bool = False
    why: str = ''
    overlap_mm3: float | None = None

    @property
    def accepted(self):
        return self.level in ('STRICT', 'LOCAL')

    def __bool__(self):
        return self.accepted

    def record(self):
        return dict(asdict(self), accepted=self.accepted)


@dataclass(frozen=True)
class Policy:
    q: float
    diagonal: float = 0.
    protected: bool = False
    defect_types: frozenset = frozenset()

    @property
    def beta(self):
        return max(1.e-9*self.diagonal, 8.*float(np.finfo(np.float32).eps)*self.q)

    def judge(self, maximum, regions=(), *, bound=False, allowance=None):
        if maximum is None or not math.isfinite(maximum) or maximum < 0:
            return Verdict(why='measurement_unavailable')
        level = 'STRICT' if maximum <= self.q else 'OVER'
        sensitive = self.defect_types.intersection({'thin_wall', 'cavity', 'projected_back', 'contact_hull'})
        factor = 1.05 if 'plane' in self.defect_types else LOCAL_FACTOR
        if (level == 'OVER' and not self.protected and not sensitive and maximum <= self.q*factor
                and allowance and allowance.get('accepted') and allowance.get('cpu_confirmed')
                and 0 < len(allowance['centers_mm']) <= allowance.get('max_regions', MAX_REGIONS)
                and allowance.get('radius_mm', math.inf) <= REGION_RADIUS_IN_STEPS*self.q
                and sum(d['affected_area_fraction'] for d in allowance['directions'].values()) <= MAX_AREA_FRACTION):
            level = 'LOCAL'
        return Verdict(level, float(maximum), list(regions), bool(bound and level == 'STRICT'))


class DoubleTree:
    """Lazy CPU oracle. One immutable target and one BVH per measurement, no global cache."""
    def __init__(self, mesh):
        self.mesh = mesh
        self.tree = None
        box = mesh.computeBoundingBox()
        self.diagonal = math.dist(box.min, box.max)
        self.roundoff = max(abs(x) for x in (*box.min, *box.max))*float(np.finfo(np.float32).eps)*2
        self.confirmed = 0

    def query(self, xyz):
        if self.tree is None:
            import igl
            from meshlib import mrmeshnumpy as mn, mrmeshpy as mm
            target = self.mesh
            if target.topology.faceSize() != target.topology.numValidFaces():
                target = mm.Mesh(target)
                target.pack()
            self.v = np.ascontiguousarray(mn.getNumpyVerts(target), dtype=np.float64)
            self.f = np.ascontiguousarray(mn.getNumpyFaces(target.topology), dtype=np.int64)
            self.tree = igl.AABB()
            self.tree.init(self.v, self.f)
        sq, ids, near = self.tree.squared_distance(self.v, self.f, np.ascontiguousarray(xyz, np.float64))
        if (ids < 0).any() or not np.isfinite(sq).all() or not np.isfinite(near).all():
            raise ValueError('Не удалось подтвердить расстояние в двойной точности.')
        self.confirmed += len(xyz)
        return np.sqrt(np.maximum(sq, 0.)), ids, near

    def guard_cuda(self, xyz, ids, distances, q):
        """A low GPU value needs a real point on the reported triangle.
        An upper bound above q is inconclusive and goes to the CPU oracle.
        """
        from meshlib import mrmeshnumpy as mn
        from .reduction import triangle_vertex_distances
        if not hasattr(self, 'support'):
            self.support = mn.getNumpyVerts(self.mesh), mn.getNumpyFaces(self.mesh.topology)
        v, f = self.support
        if (ids < 0).any() or (ids >= len(f)).any() or self.mesh.topology.faceSize() != len(f):
            distances[:] = self.query(xyz)[0]
            return
        indices = np.flatnonzero(distances < q)
        for start in range(0, len(indices), 32768):
            rows = indices[start:start+32768]
            support = v[f[ids[rows]]].astype(float)
            upper = triangle_vertex_distances(xyz[rows, None].astype(float), support)[:, 0]
            band = max(self.roundoff, Policy(q, self.diagonal).beta)
            suspicious = rows[(upper >= q-band) | (np.abs(upper-distances[rows]) > band) | ~np.isfinite(upper)]
            if len(suspicious):
                distances[suspicious] = self.query(xyz[suspicious])[0]

    def confirm(self, xyz, distances, q, *, exterior=None):
        band = max(self.roundoff, Policy(q, self.diagonal).beta)
        mask = distances >= q-band
        if exterior is not None:
            mask &= exterior
        if mask.any():
            distances[mask] = self.query(xyz[mask])[0]
        return distances
