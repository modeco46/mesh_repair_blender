"""Standalone exact triangle arrangement helper. Inputs and outputs are indexed NPY arrays.

SPDX-License-Identifier: GPL-3.0-or-later
"""
from pathlib import Path
import sys
import os


def main(folder, operation):
    vendor = Path(__file__).resolve().parent / 'vendor'
    if vendor.is_dir():
        sys.path.insert(0, str(vendor))
    dlls = None
    if os.name == 'nt' and (vendor/'bin').is_dir():
        dlls = os.add_dll_directory(str(vendor/'bin'))
    import numpy as np
    from igl.copyleft import cgal

    vertices = np.load(folder / 'vertices.npy', allow_pickle=False)
    faces = np.load(folder / 'faces.npy', allow_pickle=False)
    if operation == 'union':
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
    np.save(folder / 'points.npy', np.ascontiguousarray(points, dtype=np.float32))
    np.save(folder / 'triangles.npy', np.ascontiguousarray(triangles, dtype=np.int32))
    if dlls is not None:
        dlls.close()


if __name__ == '__main__':
    main(Path(sys.argv[-2]), sys.argv[-1])
