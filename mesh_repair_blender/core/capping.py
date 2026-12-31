"""Close the remaining openings per body before trying a volume reconstruction."""
import math
import time

import numpy as np

from .holes import patch_collisions
from .layered_relief import projected_cap
from .relief import _cap, _rims, _supporting_plane


def _cap_loop(part, ring, mm, deadline):
    best = None
    for method in ('universal_metric', 'planar_projection', 'triangulate_only', 'centroid_fan'):
        if time.monotonic() >= deadline:
            raise TimeoutError('Исчерпан бюджет закрытия контуров.')
        trial = mm.Mesh(part)
        try:
            if method == 'universal_metric':
                params = mm.FillHoleParams()
                params.metric = mm.getUniversalMetric(trial)
                mm.fillHole(trial, ring.edge, params)
            elif method == 'planar_projection':
                centered = ring.points-ring.points.mean(axis=0)
                normal = np.linalg.svd(centered, full_matrices=False)[2][-1]
                trial, _ = projected_cap(part, normal, mm)
            elif method == 'triangulate_only':
                params = mm.FillHoleNicelySettings()
                params.triangulateOnly = True
                mm.fillHoleNicely(trial, ring.edge, params)
            else:
                mm.fillHoleTrivially(trial, ring.edge)
        except (RuntimeError, ValueError, np.linalg.LinAlgError):
            continue
        patch = trial.topology.getValidFaces()-part.topology.getValidFaces()
        if not patch.any() or not trial.topology.isClosed() or not trial.topology.checkValidity():
            continue
        hits = patch_collisions(part, trial, patch, mm).count()
        if not hits:
            return trial, method, 0
        if method == 'centroid_fan':
            # A concave outline can fold the fan across itself. Inherited
            # defects do not justify sending such a lid to the solid solver.
            continue
        if best is None or hits < best[2]:
            best = trial, method, hits
    # A crossing cap on an already damaged operand is only input to a
    # subsequent checked solid solver. Preserve the strict rule for clean bodies.
    if best is not None and mm.findSelfCollidingTriangles(mm.MeshPart(part), outCollidingPairs=None):
        return best
    raise ValueError('Нет подходящей заплатки для оставшегося контура.')


def cap_remaining_rims(mesh, mm, settings, tracker, emit, max_loops=256, budget_seconds=40.):
    start = time.monotonic()
    deadline = math.inf if budget_seconds > 0 else start
    from .work import limit
    n = mesh.topology.numValidFaces()
    max_loops = max(max_loops, math.isqrt(n))
    if mesh.topology.findNumHoles() > max_loops:
        limit('rims:contours', mesh.topology.findNumHoles(), max_loops, 'surface_recovery')
    report = {'attempted': True, 'accepted': False, 'loops': 0, 'methods': {}}
    try:
        surface = mm.MeshPart(mesh)
        count = mm.MeshComponents.getNumComponents(surface)
        report['bodies'] = count
        if (mesh.topology.findNumHoles() > max_loops or count*((mesh.topology.numValidFaces()+7)//8) > 128*1024**2):
            raise ValueError('Слишком много контуров для поверхностного закрытия.')
        regions = mm.MeshComponents.getAllComponents(surface) if count > 1 else (None,)
        assembly = mm.Mesh()
        edge_budget = 65536
        for region in regions:
            if time.monotonic() >= deadline:
                raise TimeoutError('Исчерпан бюджет закрытия контуров.')
            part = mesh.cloneRegion(region) if region is not None else mm.Mesh(mesh)
            rings = _rims(part, mm, edge_budget)
            edge_budget -= sum(len(ring.vertices) for ring in rings)
            if rings:
                plane = _supporting_plane(part, rings, settings.quality_mm)
                method = None
                if plane is not None:
                    try:
                        part, _, method = _cap(part, rings, plane, None, mm, settings.quality_mm)
                    except (RuntimeError, ValueError):
                        if len(rings) > 1:
                            raise
                if method is None and len(rings) == 1:
                    part, method, hits = _cap_loop(part, rings[0], mm, deadline)
                    if hits:
                        report['caps_cutting_own_body'] = report.get('caps_cutting_own_body', 0)+1
                elif method is None:
                    raise ValueError('Для нескольких контуров не подтверждена общая задняя плоскость.')
                report['loops'] += len(rings)
                report['methods'][method] = report['methods'].get(method, 0)+1
            if not part.topology.isClosed() or not part.topology.checkValidity():
                raise ValueError('После закрытия контуров тело разомкнуто.')
            volume = part.volume()
            if not math.isfinite(volume) or volume == 0:
                raise ValueError('После закрытия контуров тело не ограничивает объём.')
            if volume < 0:
                part.topology.flipOrientation()
            assembly.addMesh(part)
        assembly.pack()
        report['accepted'] = True
        emit(f"Закрыто контуров перед поверхностным ремонтом: {report['loops']}.")
        return assembly, report
    except (TimeoutError, RuntimeError, ValueError, MemoryError, np.linalg.LinAlgError) as exc:
        report['reason'] = str(exc)
        return None, report
    finally:
        report['elapsed_seconds'] = time.monotonic()-start
