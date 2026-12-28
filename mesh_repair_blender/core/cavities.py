"""Preserve closed, oppositely wound void walls across solid repair.

Read the component winding before orientation turns each body positive. Work
on the exterior alone, then put the original, unmodified inner walls back.
The only decisions made from boxes are exclusions, never containment.
"""
from dataclasses import dataclass
import time

import numpy as np


def signed_volumes(mesh, groups, bounds):
    from meshlib import mrmeshnumpy as mn
    points, faces = mn.getNumpyVerts(mesh), mn.getNumpyFaces(mesh.topology)
    origin = (bounds[0]+bounds[1])*.5
    volumes = np.zeros(len(origin))
    for start in range(0, len(faces), 65536):
        sl = slice(start, start+65536)
        ids = groups[sl]
        tri = points[faces[sl]]-origin[ids, None]
        six = np.einsum('ij,ij->i', tri[:, 0], np.cross(tri[:, 1], tri[:, 2]))
        volumes += np.bincount(ids, weights=six, minlength=len(volumes))
    return volumes/6.


def _separate(a, b, mm):
    # Triangle intersections do not include every coplanar contact. Also
    # test for zero distance, with a tiny upper bound for early BVH pruning.
    return (not mm.findCollidingTriangles(a, b, firstIntersectionOnly=True)
            and mm.findDistance(a, b, upDistLimitSq=1e-12).distSq > 0.)


def _may_nest(mesh, mm, count):
    # Avoid exporting all coordinates and triangles for ordinary solids and
    # open reliefs. MeshLib allocates a face bitset per region, so fall back
    # to the linear-size face map for fragmented meshes.
    if count == 1:
        return False
    if count*((mesh.topology.faceSize()+7)//8) > 32*1024**2 or count > 256:
        return True
    boundary = mesh.topology.findBdFaces()
    closed = [region for region in mm.MeshComponents.getAllComponents(mm.MeshPart(mesh))
              if not (boundary & region).any()]
    if len(closed) < 2:
        return False
    signs = set()
    for region in closed:
        signs.add(mesh.volume(region) < 0)
        if len(signs) > 1:
            return True
    return False


@dataclass
class Protected:
    source: object
    interior: object
    summary: dict
    shells: list
    witnesses: list

    def fits(self, surface, mm):
        outer = mm.MeshPart(surface)
        if not _separate(outer, mm.MeshPart(self.interior), mm):
            return False
        # With disjoint closed surfaces a single point per connected wall
        # suffices. A winding test also works for multiple outer bodies.
        opt = mm.SignedDistanceToMeshOptions()
        opt.signMode = mm.SignDetectionMode.WindingRule
        return all(mm.signedDistanceToMesh(outer, point, opt) < 0 for point in self.witnesses)

    def keep_enclosing_shells(self, mesh, small, mm):
        # A twelve-triangle box can be an essential wall too. Keep cleanup
        # enabled for unrelated small islands in the very same selection.
        for region in mm.MeshComponents.getAllComponents(mm.MeshPart(mesh, small)):
            body = mm.MeshPart(mesh, region)
            if any(mm.findSignedDistance(p, body).dist < 0 for p in self.witnesses):
                small -= region
        return small


def identify(mesh, mm, report, *, geometry=None, shells=None, check_only=False):
    """Partition only unambiguous cavities. Return the unchanged mesh otherwise."""
    from meshlib import mrmeshnumpy as mn
    from .inspection import shell_summary
    start = time.monotonic()
    audit = report['cavities'] = dict(found=0, preserved=0, islands=0)
    if geometry is None or not check_only:
        count = mm.MeshComponents.getNumComponents(mm.MeshPart(mesh))
        if not _may_nest(mesh, mm, count):
            return mesh, None
        geometry = {}
        summary, shells = shell_summary(mesh, mm, component_count=count, geometry=geometry)
    if 'groups' not in geometry or np.count_nonzero(geometry['closed_shells']) < 2:
        return mesh, None
    groups = geometry['groups']
    lo, hi = geometry['bounds']
    volume = signed_volumes(mesh, groups, (lo, hi))
    closed = geometry['closed_shells'] & (volume != 0)
    negative = volume < 0
    if not (np.any(closed & negative) and np.any(closed & ~negative)):
        return mesh, None

    # Process parents first. Normalising by the root sign handles a globally
    # inverted object without turning an ordinary nested solid into a void.
    order = np.argsort(-(hi-lo).prod(axis=1))
    inverted = negative.copy()
    inside = np.zeros_like(closed)
    walls, islands = [], []
    all_faces = mesh.topology.getValidFaces()
    # Every descendant we retain has an opposite-winding ancestor. Discard
    # disjoint groups before comparing boxes or building any region bitsets.
    candidates = closed.copy()
    for sign in (True, False):
        ancestors = closed & (negative != sign)
        fits = np.all(lo > lo[ancestors].min(axis=0), axis=1) & np.all(hi < hi[ancestors].max(axis=0), axis=1)
        candidates[negative == sign] &= fits[negative == sign]
    for i in order[candidates[order]]:
        possible = closed & np.all(lo < lo[i], axis=1) & np.all(hi > hi[i], axis=1)
        if not np.any(possible & (inside | (negative != negative[i]))):
            continue
        region = mn.faceBitSetFromBools(groups == i)
        part = mm.MeshPart(mesh, region)
        if not _separate(part, mm.MeshPart(mesh, all_faces-region), mm):
            continue
        for parent in order[possible[order]][::-1]:
            enclosing = mn.faceBitSetFromBools(groups == parent)
            if mm.isNonIntersectingInside(part, mm.MeshPart(mesh, enclosing)) != (volume[parent] > 0):
                continue
            inverted[i] = inverted[parent]
            opposite = negative[i] != negative[parent]
            inside[i] = opposite or inside[parent]
            if opposite:
                (walls if negative[i] != inverted[i] else islands).append(i)
            break

    audit['detection_seconds'] = time.monotonic()-start
    if not walls:
        return mesh, None
    retain = np.zeros_like(closed)
    retain[walls+islands] = True
    protected = mn.faceBitSetFromBools(retain[groups])
    if mm.findSelfCollidingTriangles(mm.MeshPart(mesh, protected), outCollidingPairs=None):
        raise ValueError('Внутренняя стенка имеет самопересечения. Исправьте её отдельно.')
    audit.update(found=len(walls), islands=len(islands), protected_triangles=protected.count(),
                 void_volume_mm3=float(np.abs(volume[walls]).sum()-np.abs(volume[islands]).sum()))
    for entry in shells:
        i = entry['id']-1
        if retain[i] and negative[i] != inverted[i]:
            entry['kind'] = 'внутренняя полость'
    if check_only:
        return mesh, None

    # Drop redundant same-winding boundaries within a protected group, just
    # as an exterior solid union removes redundant internal sheets.
    external = mesh.cloneRegion(mn.faceBitSetFromBools(~inside[groups]))
    flips = retain & inverted
    if flips.any():
        reverse = mn.faceBitSetFromBools(flips[groups])
        interior = mesh.cloneRegion(reverse, flipOrientation=True)
        if reverse.count() < protected.count():
            interior.addMesh(mesh.cloneRegion(protected-reverse))
    else:
        interior = mesh.cloneRegion(protected)
    first = np.full(len(volume), len(groups), dtype=np.int64)
    np.minimum.at(first, groups, np.arange(len(groups)))
    faces = mn.getNumpyFaces(mesh.topology)
    witnesses = [mesh.points[mm.VertId(int(faces[first[i], 0]))] for i in walls]
    external.pack()
    interior.pack()
    return external, Protected(mesh, interior, summary, shells, witnesses)


def restore(protected, final, baseline, mm, report):
    from .engine import diagnostics, topology_info, valid, _revert_adaptive_reduction
    from .transfer import indexable
    started = time.monotonic()
    audit = report['cavities']
    if not protected.fits(final, mm):
        if baseline is None or baseline is final or not protected.fits(baseline, mm):
            raise ValueError('После ремонта наружная оболочка не вмещает внутренние полости. Результат отклонён.')
        final = baseline
        _revert_adaptive_reduction(report, topology_info(final, mm), 'cavity_clearance')
        audit['reduction_reverted'] = True
    combined = mm.Mesh(final)
    combined.addMesh(protected.interior)
    combined.pack()
    info = diagnostics(combined, mm)
    if not valid(info) or not indexable(combined, mm):
        raise ValueError('Не удалось сохранить внутренние стенки без дефектов.')
    audit.update(preserved=audit['found'], material_components=info['components']-audit['found'])
    report['before'].update(topology_info(protected.source, mm), **protected.summary, area_mm2=protected.source.area())
    report['source_shells'] = protected.shells
    report['after'] = info
    report['steps'].append({'name': 'Сохранение внутренних полостей',
                            'elapsed_seconds': time.monotonic()-started+audit['detection_seconds'], **audit})
    return combined
