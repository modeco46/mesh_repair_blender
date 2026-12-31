"""Per-repair work limits and a bounded ledger of whole output candidates.

Only plain data enters the report. Never keep an operand, an intermediate
open patch, an unvalidated intersection or a mesh from a previous job.
"""
from contextlib import contextmanager
from contextvars import ContextVar
import math

import numpy as np


_job = ContextVar('mesh_repair_job', default=None)


def active():
    return _job.get()


def limit(stage, observed, budget, route, target=None):
    current = active()
    if target is None:
        if current is None:
            return
        target = current.report
    items = target.setdefault('limits_hit', [])
    item = dict(stage=stage, observed=int(observed), budget=int(budget), next=route)
    if item not in items:
        items.append(item)


def capacity(faces):
    """Geometric work units. Bounds on scratch allocation remain independent."""
    root = math.isqrt(max(1, faces))
    return dict(sheet_faces=min(262144, 32768+32*root), fold_edges=min(65536, 8192+8*root),
                plate_hits=min(32768, 512+4*root), exact_hits=min(65536, 4096+4*root),
                patch_faces=min(32768, 1024+8*root), clusters=min(512, 32+root//2),
                witnesses=min(2048, 96+root), probe_faces=min(24000, 2048+6*root),
                contacts=min(16384, 512+4*root), local_grid_cells=min(1_000_000, 65536+128*root))


def step(points, q):
    """Local length from edge lengths and normal variation, in mm."""
    if not len(points):
        return q
    edges = np.roll(points, 1, axis=1)-points
    lengths = np.linalg.norm(edges, axis=2)
    positive = lengths[lengths > 0]
    if not len(positive):
        return q
    n = np.cross(edges[:, 0], edges[:, 1])
    length = np.linalg.norm(n, axis=1)
    n = n[length > 0]/length[length > 0, None]
    curvature = 1.-np.clip(np.linalg.norm(n.mean(axis=0)), 0., 1.) if len(n) else 0.
    return float(np.clip(np.median(positive)/(3.+3.*curvature), .25*q, q))


class Ledger:
    def __init__(self, report):
        self.report = report
        self.entries = report.setdefault('candidates', [])
        self.saved = []
        report.setdefault('limits_hit', [])

    def offer(self, mesh, info, stage, surface, mm, *, why=None, occupancy=None):
        """Retain independent snapshots only for complete, deliverable alternatives.

        Final CGAL and dimensional checks still run on the selected full mesh.
        An occupancy disagreement can only be submitted for explicit review.
        """
        from .engine import valid
        from .transfer import indexable
        if not valid(info) or mesh.topology.numValidFaces() != info['triangles'] or not indexable(mesh, mm):
            return
        peak = surface.get('max_mm')
        if peak is not None and not math.isfinite(peak):
            peak = None
        level = surface.get('level', 'UNKNOWN') if peak is not None else 'UNKNOWN'
        score = (int(bool(occupancy and occupancy.get('accepted') is False)),
                 {'STRICT': 0, 'LOCAL': 1, 'OVER': 2}.get(level, 3),
                 peak if peak is not None else math.inf, info['triangles'])
        row = dict(stage=stage, triangles=info['triangles'], components=info['components'],
                   max_mm=peak, level=level, why=why or surface.get('why'), selected=False)
        self.entries.append(row)
        if len(self.saved) >= 2 and self.saved[-1][0] <= score:
            return
        if mm.findCloseVertices(mesh, 0.).any():
            row['rejected'] = 'coincident_vertices'
            return
        # The normal solver can overwrite any of its work buffers on the next attempt.
        snapshot = mm.Mesh(mesh)
        review = dict(surface, why=row['why'], method=stage, accepted=False, bound_valid=False, max_mm=peak,
                      occupancy=dict(occupancy or {}))
        self.saved.append((score, row, snapshot, dict(info), review))
        self.saved.sort(key=lambda item: item[0])
        del self.saved[2:]

    def best(self):
        from .intersections import check
        while self.saved:
            _, row, mesh, info, review = self.saved.pop(0)
            mesh.pack()
            if len(check(mesh, row.setdefault('exact', {}))):
                row['rejected'] = 'self_intersections'
                continue
            row['selected'] = True
            self.saved.clear()
            return mesh, info, review


@contextmanager
def collecting(report):
    ledger = Ledger(report)
    token = _job.set(ledger)
    try:
        yield ledger
    finally:
        ledger.saved.clear()
        _job.reset(token)
