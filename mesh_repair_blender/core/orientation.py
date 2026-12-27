"""Exact welding and consistent winding, without resampling the surface.

A two-sheet parity graph solves orientation in native SciPy code. Unlike a Python
BFS per shell it is linear in graph size even for thousands of tiny components.
Non-manifold edges are not traversed. Open components never use signed volume.
"""
import time
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from .compute import component_ids


def finite_vertices(verts):
    count = int(np.count_nonzero(~np.isfinite(verts).all(axis=1)))
    if count:
        raise ValueError(f'В координатах сетки обнаружены NaN/inf: {count} вершин. Исправьте координаты в исходном файле.')


def unique_rows(rows):
    """Exact lexicographic grouping of finite XYZ or triangle triples.

    Sort native numeric keys instead of comparing Python record fields. Keep
    the first occurrence (including signed zero), as in unique(axis=0).
    """
    order = np.lexsort(rows.T[::-1])
    arranged = rows[order]
    start = np.ones(len(order), dtype=bool)
    start[1:] = np.any(arranged[1:] != arranged[:-1], axis=1)
    indices = np.flatnonzero(start)
    inverse = np.empty(len(order), dtype=np.int32)
    inverse[order] = np.cumsum(start, dtype=np.int32)-1
    return arranged[start], order[indices], inverse, np.diff(np.r_[indices, len(order)])


def clean_triangles(verts, faces, *, grouped=None):
    """Weld exact coordinates, then remove null and repeated triangles before building adjacency."""
    finite_vertices(verts)
    unique, _, inverse, _ = grouped if grouped is not None else unique_rows(verts)
    welded = inverse.reshape(-1)[faces].astype(np.int32)
    keep = np.empty(len(welded), dtype=bool)
    for start in range(0, len(welded), 65536):
        block = slice(start, start + 65536)
        tri = unique[welded[block]].astype(np.float64)
        keep[block] = np.any(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]) != 0, axis=1)
    degenerate = int(np.count_nonzero(~keep))
    if degenerate:
        welded = welded[keep]
    if not len(welded):
        raise ValueError('Все треугольники имеют нулевую площадь.')
    keys = np.sort(welded, axis=1).view(np.dtype((np.void, 3 * welded.itemsize))).ravel()
    _, indices = np.unique(keys, return_index=True)
    duplicates = len(welded) - len(indices)
    if duplicates:
        welded = welded[np.sort(indices)]  # Retain the original winding and ordering.
    return unique, welded, degenerate, duplicates


def is_flat_input(vertices, faces):
    """Test represented geometry, using round-off only (independent of the voxel step)."""
    # Pick a well-conditioned reference triangle. All inputs here are packed.
    sample = faces[np.linspace(0, len(faces) - 1, min(32, len(faces)), dtype=np.intp)]
    tri = vertices[sample].astype(np.float64)
    normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    lengths = np.linalg.norm(normals, axis=1)
    index = int(np.argmax(lengths))
    if not lengths[index]:
        return False  # clean_triangles handles zero-area inputs.
    normal = normals[index] / lengths[index]
    origin = tri[index, 0]
    for start in range(0, len(vertices), 65536):
        delta = vertices[start:start + 65536].astype(np.float64) - origin
        # Dot-product rounding bound; does not scale with absolute scene position.
        rounding = 32 * np.finfo(float).eps * np.abs(delta).sum(axis=1)
        if np.any(np.abs(np.einsum('ij,j->i', delta, normal)) > rounding):
            return False
    return True


def edge_pairs(faces, nv):
    # Flatten edge-major to avoid a 3N x 2 intermediate plus a repeated face-id array.
    a = faces.T.reshape(-1)
    b = faces[:, [1, 2, 0]].T.reshape(-1)
    key = np.minimum(a, b).astype(np.int64) * nv + np.maximum(a, b)
    order = np.argsort(key, kind='stable')
    sorted_key = key[order]
    first = np.r_[0, np.flatnonzero(sorted_key[1:] != sorted_key[:-1]) + 1]
    count = np.diff(np.r_[first, len(order)])
    pairs = first[count == 2]
    x, y = order[pairs], order[pairs + 1]
    # All fans incident to a non-manifold edge are open, not just the
    # first fan. Reuse the sorted incidence list for this classification.
    boundary = order[np.repeat(count != 2, count)] if count.max() > 2 else order[first[count == 1]]
    return x, y, a[x] == a[y], boundary, count


def orient_consistently(verts, faces):
    n = len(faces)
    if not n:
        raise ValueError('Сетка не содержит невырожденных треугольников.')
    x, y, bad, boundary, edge_counts = edge_pairs(faces, len(verts))
    fa, fb = x % n, y % n
    # Vertices i and i+n encode the two possible orientations of face i.
    # Connected components of this double cover encode all parity constraints.
    row = np.concatenate((fa, fa + n)).astype(np.int32)
    col = np.concatenate((fb + bad * n, fb + (~bad) * n)).astype(np.int32)
    graph = coo_matrix((np.ones(len(row), np.int8), (row, col)), shape=(2*n, 2*n)).tocsr()
    _, parity = connected_components(graph, directed=False)
    conflict = parity[:n] == parity[n:]
    # A non-orientable component joins the two sheets. Leave only those
    # faces untouched; the other components still have a valid parity solution.
    flip = (parity[:n] > parity[n:]) & ~conflict
    _, labels = np.unique(np.minimum(parity[:n], parity[n:]), return_inverse=True)
    labels = labels.astype(np.int32)
    ncomp = int(labels.max()) + 1
    closed = np.ones(ncomp, bool)
    unoriented = np.zeros(ncomp, bool)
    unoriented[labels[conflict]] = True
    closed[unoriented] = False
    closed[labels[boundary % n]] = False
    out = faces.copy()
    out[flip] = out[flip][:, [0, 2, 1]]
    volume = np.zeros(ncomp)
    area = np.zeros(ncomp)
    changed_area = np.zeros(ncomp)
    # Translation improves volume conditioning; closed volume is origin-independent.
    origin = (verts.min(axis=0).astype(float) + verts.max(axis=0)) * .5
    for start in range(0, n, 131072):
        sl = slice(start, start+131072)
        tri = verts[out[sl]].astype(np.float64) - origin
        normal = np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0])
        weight = np.linalg.norm(normal, axis=1)
        area += np.bincount(labels[sl], weights=weight, minlength=ncomp)
        changed_area += np.bincount(labels[sl], weights=weight*flip[sl], minlength=ncomp)
        volume += np.bincount(labels[sl], weights=np.einsum('ij,ij->i', tri[:, 0], normal)/6, minlength=ncomp)
    # Closed shells become positive solids; open patches keep the area-majority
    # input orientation (a heuristic, explicitly not an inside/outside proof).
    reverse = np.where(closed, volume < 0, changed_area > area*.5)
    mask = reverse[labels] & ~conflict
    out[mask] = out[mask][:, [0, 2, 1]]
    return out, {'accepted': True, 'partial': bool(conflict.any()),
                 'conflicting_faces': int(conflict.sum()),
                 'unoriented_components': int(unoriented.sum()),
                 'unoriented_component_faces': np.bincount(labels, minlength=ncomp)[unoriented].tolist(),
                 'disoriented_edges': int(bad.sum()),
                 'components': ncomp, 'closed_components': int(closed.sum()),
                 'open_components': int((~closed).sum()),
                 'nonmanifold_edges': int(np.count_nonzero(edge_counts > 2)),
                 'negative_closed_components': int(np.count_nonzero(closed & (volume < 0)))}


def _boundary(mesh):
    topology = mesh.topology
    if topology.isClosed():
        return (0, 0)
    return topology.findNumHoles(), topology.findLeftBdEdges().count()


def _opens_surface(before, candidate, report, operation):
    """A smaller face count does not justify turning shared edges into open rims."""
    after = _boundary(candidate)
    if after[0] <= before[0] and after[1] <= before[1]:
        return False
    report.setdefault('rejected_edits', []).append({
        'operation': operation, 'reason': 'increased_boundary', 'holes_before': before[0], 'holes_after': after[0],
        'boundary_edges_before': before[1], 'boundary_edges_after': after[1]})
    return True


def _prune_fins(vertices, faces, tolerance):
    """Remove a zero-thickness tab after either Blender or clean_triangles dropped its reverse.

    The tip belongs to one triangle and its opposite edge already has two
    other incident faces. A real triangular aperture lacks such a free tip.
    """
    degree = np.bincount(faces.ravel(), minlength=len(vertices))
    tips = degree[faces] == 1
    ids = np.flatnonzero(tips.sum(axis=1) == 1)
    if not len(ids):
        return faces, 0.
    rows = faces[ids]
    tip = rows[tips[ids]]
    a, b = rows[~tips[ids]].reshape(-1, 2).T
    base = vertices[b]-vertices[a]
    delta = vertices[tip]-vertices[a]
    t = np.einsum('ij,ij->i', base, delta)/np.einsum('ij,ij->i', base, base)
    distances = np.linalg.norm(delta-np.clip(t, 0, 1)[:, None]*base, axis=1)
    near = distances <= tolerance
    if not near.any():
        return faces, 0.

    def keys(u, v):
        return np.minimum(u, v).astype(np.int64)*len(vertices)+np.maximum(u, v)

    candidates, inverse, counts = np.unique(keys(a[near], b[near]), return_inverse=True, return_counts=True)
    total = np.zeros(len(candidates), dtype=np.int64)
    for j in range(3):
        edge = keys(faces[:, j], faces[:, (j+1) % 3])
        idx = np.searchsorted(candidates, edge).clip(max=len(candidates)-1)
        total += np.bincount(idx[edge == candidates[idx]], minlength=len(candidates))
    remove = ((total == 3) & (counts == 1))[inverse]
    if not remove.any():
        return faces, 0.
    return np.delete(faces, ids[near][remove], axis=0), float(distances[near][remove].max())


def _collapsed_islands(mesh, mm, remap):
    """Report only entire small components whose every face collapsed during welding."""
    from meshlib import mrmeshnumpy as mn
    groups, count = mm.MeshComponents.getAllComponentsMap(mm.MeshPart(mesh))
    labels = component_ids(groups)
    small = np.bincount(labels, minlength=count)[labels] < 50
    if not small.any() or small.sum() > 4096:
        return []
    faces = mn.getNumpyFaces(mesh.topology)[small]
    mapped = component_ids(remap)[faces]
    collapsed = np.any(mapped == np.roll(mapped, 1, axis=1), axis=1)
    labels = labels[small]
    lost = np.setdiff1d(labels, labels[~collapsed])
    points = mn.getNumpyVerts(mesh)
    results = []
    for group in lost:
        region = faces[labels == group]
        ids = np.unique(region)
        results.append({'triangles': len(region), 'vertex_ids': ids.tolist(),
                        'positions_mm': points[ids].tolist()})
    return results


def prepare_orientation(mesh, mm, progress=lambda value: None, weld_tolerance=0, *, sheet_settings=None,
                        fin_tolerance=0.):
    from meshlib import mrmeshnumpy as mn
    started = time.monotonic()
    mesh = mm.Mesh(mesh)
    original = True
    mesh.pack()
    before = mm.MeshComponents.getNumComponents(mm.MeshPart(mesh))
    verts, faces = mn.getNumpyVerts(mesh), mn.getNumpyFaces(mesh.topology)
    finite_vertices(verts)
    boundary = _boundary(mesh)
    progress(.05)
    sheets = {}
    grouped = None
    if sheet_settings is not None:
        from .sheets import separate
        try:
            grouped = unique_rows(verts)
            recovered = separate(mesh, mm, sheet_settings.quality_mm, sheet_settings.remove_small_shells, sheets,
                                 grouped=grouped)
        except (RuntimeError, ValueError, MemoryError) as exc:
            sheets['reason'] = str(exc)
            recovered = None
        if recovered is not None:
            mesh = recovered
            sheets['accepted'] = True
    # MeshLib already has consistent halfedges inside each closed body. At
    # coincident interfaces, welding by coordinates discards that pairing.
    # Keep even collinear connector faces until the topology-aware solid solver.
    if sheets.get('accepted') or (before > 1 and not boundary[0] and mesh.topology.checkValidity()):
        flipped = sheets['flipped'] if sheets.get('accepted') else orient_closed_components(mesh, mm)
        after = sheets.get('bodies', before)
        progress(1)
        return mesh, {'accepted': True, 'method': 'shared_sheets' if sheets.get('accepted') else 'closed_indexed_bodies',
                      'unchanged': not sheets.get('accepted') and not flipped,
                      'shared_sheets': sheets, 'partial': False,
                      'conflicting_faces': 0, 'unoriented_components': 0, 'unoriented_component_faces': [],
                      'disoriented_edges': 0, 'components': after, 'closed_components': after,
                      'open_components': 0, 'nonmanifold_edges': None, 'negative_closed_components': flipped,
                      'components_before': before, 'components_after': after, 'closed_after': True,
                      'removed_degenerate_faces': 0, 'removed_duplicate_faces': 0,
                      'approximate_weld_mm': weld_tolerance, 'approximate_weld_united_vertices': 0,
                      'elapsed_seconds': time.monotonic()-started}
    # The halfedge representation already gives opposite directions at
    # every interior edge. For a unique, closed fan there is no parity
    # graph to solve. Coincident vertices, zero-area triangles, duplicate
    # faces and multiple edges must still go through reconstruction.
    if (before == 1 and not boundary[0] and mesh.topology.checkValidity()
            and not mm.hasMultipleEdges(mesh.topology)
            and not mm.findInnerVertsOfDegree(mesh.topology, 2).any()
            and not mm.findDegenerateFaces(mm.MeshPart(mesh)).any()
            and not mm.findCloseVertices(mesh, 0.).any()):
        flipped = int(mesh.volume() < 0)
        if flipped:
            mesh.topology.flipOrientation()
        progress(1)
        return mesh, {'accepted': True, 'method': 'closed_indexed_body', 'unchanged': not flipped,
                      'partial': False, 'conflicting_faces': 0, 'unoriented_components': 0,
                      'unoriented_component_faces': [], 'disoriented_edges': 0, 'components': 1,
                      'closed_components': 1, 'open_components': 0, 'nonmanifold_edges': 0,
                      'negative_closed_components': flipped, 'components_before': 1, 'components_after': 1,
                      'closed_after': True, 'removed_degenerate_faces': 0, 'removed_duplicate_faces': 0,
                      'approximate_weld_mm': weld_tolerance, 'approximate_weld_united_vertices': 0,
                      'elapsed_seconds': time.monotonic()-started}
    verts, faces, degenerate, duplicates = clean_triangles(verts, faces, grouped=grouped)
    del grouped
    fins = 0
    if fin_tolerance and boundary[0] and mm.hasMultipleEdges(mesh.topology):
        count = len(faces)
        faces, displacement = _prune_fins(verts, faces, fin_tolerance)
        fins = count-len(faces)
    progress(.3)
    faces, report = orient_consistently(verts, faces)
    if sheets:
        report['shared_sheets'] = dict(sheets, accepted=False)
    report.update(components_before=before, components_after=before,
                  removed_degenerate_faces=0, removed_duplicate_faces=0, approximate_weld_mm=weld_tolerance)
    progress(.7)
    if report['accepted']:
        settings = mm.MeshBuilder.BuildSettings()
        skipped = mm.int_output()
        settings.skippedFaceCount = skipped
        candidate = mn.meshFromFacesVerts(faces, verts, settings)
        if skipped.value or candidate.topology.numValidFaces() != len(faces):
            report.update(accepted=False, reason='orientation_rebuild_dropped_faces')
        else:
            after = mm.MeshComponents.getNumComponents(mm.MeshPart(candidate))
            if _opens_surface(boundary, candidate, report, 'triangle_cleanup'):
                # Rebuilding from triangle coordinates can tear a closed fan
                # or leave a single skin of a duplicated internal interface.
                report.update(method='preserve_connectivity', retained_degenerate_faces=degenerate,
                              retained_duplicate_faces=duplicates,
                              negative_closed_components=orient_closed_components(mesh, mm))
            elif after < before or report['disoriented_edges'] or report['negative_closed_components'] or degenerate or duplicates or fins or (candidate.topology.isClosed() and not mesh.topology.isClosed()):
                mesh = candidate
                original = False
                mesh.pack()
                report.update(removed_degenerate_faces=degenerate, removed_duplicate_faces=duplicates)
                if fins:
                    report['removed_fins'] = {'triangles': fins, 'max_distance_mm': displacement,
                                              'limit_mm': fin_tolerance}
            if weld_tolerance and not mesh.topology.isClosed():
                count_before = mesh.topology.numValidFaces()
                welded = mm.Mesh(mesh)
                # IDs refer to the loaded, packed input only before any rebuild.
                remap = mm.VertMap() if before > 1 and original and count_before < 1_000_000 else None
                united = mm.uniteCloseVertices(welded, weld_tolerance, True, remap)
                report['approximate_weld_united_vertices'] = united
                if united:
                    welded, followup = prepare_orientation(welded, mm)
                    if _opens_surface(_boundary(mesh), welded, report, 'approximate_weld'):
                        report['approximate_weld_united_vertices'] = 0
                    else:
                        if remap is not None and followup['components_after'] < before:
                            vanished = _collapsed_islands(mesh, mm, remap)
                            if vanished:
                                report['collapsed_by_weld'] = vanished
                        mesh = welded
                        original = False
                        report['approximate_weld_followup'] = followup
                report['approximate_weld_removed_faces'] = count_before-mesh.topology.numValidFaces()
            report['components_after'] = mm.MeshComponents.getNumComponents(mm.MeshPart(mesh))
            report['closed_after'] = mesh.topology.isClosed()
    progress(1)
    report['unchanged'] = original and not report.get('negative_closed_components') and report['accepted']
    report['elapsed_seconds'] = time.monotonic() - started
    return mesh, report


def orient_closed_components(mesh, mm):
    """Safety pass for winding reconstruction: never flip an open component."""
    from meshlib import mrmeshnumpy as mn
    mesh.pack()
    mapping, count = mm.MeshComponents.getAllComponentsMap(mm.MeshPart(mesh))
    if count == 1:
        if mesh.topology.isClosed() and mesh.volume() < 0:
            mesh.topology.flipOrientation()
            return 1
        return 0
    labels = component_ids(mapping)
    closed = np.ones(count, bool)
    edges = mesh.topology.findLeftBdEdges()
    adjacent = np.fromiter((int(mesh.topology.right(e)) for e in edges), dtype=np.int32, count=edges.count())
    closed[labels[adjacent]] = False
    verts, faces = mn.getNumpyVerts(mesh), mn.getNumpyFaces(mesh.topology)
    origin = (verts.min(axis=0).astype(float)+verts.max(axis=0))*.5
    volume = np.zeros(count)
    for start in range(0,len(faces),131072):
        sl = slice(start,start+131072)
        tri = verts[faces[sl]].astype(float)-origin
        values = np.einsum('ij,ij->i',tri[:,0],np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]))/6
        volume += np.bincount(labels[sl], weights=values, minlength=count)
    negative = closed & (volume < 0)
    if negative.any():
        region = mn.faceBitSetFromBools(negative[labels])
        mesh.topology.flipOrientation(mm.getIncidentEdges(mesh.topology,region))
    return int(negative.sum())
