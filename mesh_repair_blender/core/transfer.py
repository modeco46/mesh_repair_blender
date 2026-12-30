"""Deliver a checked native mesh to Blender with its indexed topology intact."""
import numpy as np


def indexable(mesh, mm):
    """A closed halfedge mesh need not be representable by Blender face indices.

    A repeated endpoint pair is one edge in Blender. A degree-two vertex
    in a closed triangulation belongs to two copies of the same triangle.
    Coincident points with *different* indices are allowed.
    """
    return not (mm.hasMultipleEdges(mesh.topology) or mm.findInnerVertsOfDegree(mesh.topology, 2).any())


def stable_faces(vertices, faces, canonical=None):
    """Preserve winding and all coordinates, avoid Newell float cancellation in BMesh."""
    from .canonical import ordered_snapshot
    faces, (digest, grid) = ordered_snapshot(vertices, faces)
    if canonical is not None:
        canonical.update(sha256_out=digest, output_grid=grid)
    rotations = 0
    for start in range(0, len(faces), 65536):
        block = faces[start:start+65536]
        tri = vertices[block]
        nxt = tri[:, (1, 2, 0)]
        terms = (tri-nxt)*(tri+nxt)[:, :, (1, 2, 0)]
        # Blender accumulates p0->p1, p1->p2, p2->p0 in binary32.
        bad = np.flatnonzero(~np.any(terms.sum(axis=1), axis=1))
        for shift in (1, 2):
            if not len(bad):
                break
            good = np.any(np.roll(terms[bad], -shift, axis=1).sum(axis=1), axis=1)
            chosen = bad[good]
            block[chosen] = np.roll(block[chosen], -shift, axis=1)
            rotations += len(chosen)
            bad = bad[~good]
    return faces, rotations


def write_indexed_mesh(mesh, paths, *, canonical=None):
    from meshlib import mrmeshpy as mm, mrmeshnumpy as mn

    mesh.pack()
    if not indexable(mesh, mm):
        raise ValueError('Остались кратные рёбра или двойные грани. Blender не сможет сохранить связность сетки.')
    # Native Vector3f coordinates are promoted to float64 by the NumPy binding.
    vertices = np.asarray(mn.getNumpyVerts(mesh), dtype=np.float32)
    faces, rotations = stable_faces(vertices, mn.getNumpyFaces(mesh.topology), canonical)
    created = []
    try:
        for path, data in zip(paths, (vertices, faces)):
            # These job-private files become visible to Blender via the atomic
            # worker result message only after both have been verified.
            with path.open('xb') as stream:
                created.append(path)
                np.save(stream, data, allow_pickle=False)
            restored = np.load(path, mmap_mode='r', allow_pickle=False)
            try:
                if restored.shape != data.shape or restored.dtype != data.dtype:
                    raise OSError('Изменился формат записанной сетки.')
                for start in range(0, len(data), 131072):
                    block = slice(start, start + 131072)
                    if not np.array_equal(restored[block], data[block]):
                        raise OSError('Записанные координаты или индексы отличаются от проверенной сетки.')
            finally:
                del restored  # Close the Windows mapping before rollback.
    except BaseException:
        for path in created:
            path.unlink(missing_ok=True)
        raise
    return {'format': 'indexed_arrays', 'exact_roundtrip': True, 'unique_edges_and_faces': True,
            'vertices': len(vertices), 'triangles': len(faces), 'newell_rotations': rotations}
