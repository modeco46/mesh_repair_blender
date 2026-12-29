"""Standalone exact triangle arrangement helper. Inputs and outputs are indexed NPY arrays.

SPDX-License-Identifier: GPL-3.0-or-later
"""
from pathlib import Path
import sys
import os


def manifold_union(vertices, faces, groups):
    """Union of separately validated, consistently wound solids in double precision."""
    import numpy as np
    import manifold3d as md

    if len(groups) != len(faces) or groups.min() < 0:
        raise ValueError('invalid_solid_groups')
    order = np.argsort(groups, kind='stable')
    cuts = np.flatnonzero(np.diff(groups[order])) + 1
    if not 1 <= len(cuts) < 128:
        raise ValueError('unsupported_solid_count')
    parts = []
    for indices in np.split(order, cuts):
        points, inverse = np.unique(faces[indices].ravel(), return_inverse=True)
        body = md.Manifold(md.Mesh64(vert_properties=vertices[points],
                                     tri_verts=inverse.reshape(-1, 3).astype(np.uint64),
                                     face_id=indices.astype(np.uint64)))
        if body.status() != md.Error.NoError or body.is_empty() or not body.volume() > 0:
            raise ValueError('invalid_solid_operand')
        parts.append(body)
    import heapq
    def entry(part, serial):
        bounds = np.array(part.bounding_box())
        return (float(np.prod(bounds[3:]-bounds[:3])), tuple(bounds), serial, part)
    queue = [entry(part, i) for i, part in enumerate(parts)]
    heapq.heapify(queue)
    serial = len(parts)
    while len(queue) > 1:
        left, right = heapq.heappop(queue)[-1], heapq.heappop(queue)[-1]
        combined = left + right
        if combined.status() != md.Error.NoError or combined.is_empty():
            raise ValueError('invalid_partial_union')
        heapq.heappush(queue, entry(combined, serial))
        serial += 1
    result = queue[0][-1]
    if result.status() != md.Error.NoError or result.is_empty():
        raise ValueError('invalid_solid_union')
    data = result.to_mesh64()
    return data.vert_properties[:, :3], data.tri_verts, np.asarray(data.face_id, dtype=np.int64)


def main(folder, operation):
    vendor = Path(__file__).resolve().parent / 'vendor'
    if vendor.is_dir():
        sys.path.insert(0, str(vendor))
    dlls = None
    if os.name == 'nt' and (vendor/'bin').is_dir():
        dlls = os.add_dll_directory(str(vendor/'bin'))
    import numpy as np
    if operation != 'manifold':
        from igl.copyleft import cgal

    vertices = np.load(folder / 'vertices.npy', allow_pickle=False)
    faces = np.load(folder / 'faces.npy', allow_pickle=False)
    if operation in ('union', 'manifold'):
        if operation == 'manifold':
            points, triangles, origins = manifold_union(vertices, faces, np.load(folder/'groups.npy', allow_pickle=False))
        else:
            empty_v = np.empty((0, 3), dtype=np.float64)
            empty_f = np.empty((0, 3), dtype=np.int64)
            points, triangles, origins = cgal.mesh_boolean(vertices, faces, empty_v, empty_f, 'union')
        for name in ('interior_faces', 'trace_faces'):
            path = folder / (name+'.npy')
            if not path.exists():
                continue
            watched = np.load(path, allow_pickle=False)
            if (len(origins) != len(triangles) or len(origins) == 0 or origins.min() < 0 or origins.max() >= len(faces)
                    or watched.min() < 0 or watched.max() >= len(faces)):
                raise ValueError('invalid_union_face_provenance')
            exposed = np.flatnonzero(np.isin(origins, watched))
            if name == 'trace_faces':
                np.save(folder/'exposed.npy', exposed)
            elif len(exposed):
                raise ValueError('interior_cap_on_boundary')
    elif operation == 'exterior':
        # Exterior facets reachable from the unbounded cell, including concavities.
        points, triangles, _, _ = cgal.outer_hull(vertices, faces)
    else:
        raise ValueError('Unknown surface operation')
    if not 0 < len(triangles) <= max(5_000_000, 4 * len(faces)):
        raise ValueError('Exact arrangement exceeded the surface output budget')
    if (points.ndim != 2 or points.shape[1] != 3 or triangles.shape[1] != 3 or
            not np.isfinite(points).all() or triangles.min() < 0 or triangles.max() >= len(points)):
        raise ValueError('Invalid exact arrangement')
    # Order the faces around a crossing before rounding near-coincident
    # intersection points to Blender's float32 coordinates.
    dtype = np.float64 if operation == 'exterior' else np.float32
    np.save(folder / 'points.npy', np.ascontiguousarray(points, dtype=dtype))
    np.save(folder / 'triangles.npy', np.ascontiguousarray(triangles, dtype=np.int32))
    if dlls is not None:
        dlls.close()


if __name__ == '__main__':
    main(Path(sys.argv[-2]), sys.argv[-1])
