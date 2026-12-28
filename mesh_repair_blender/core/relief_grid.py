"""Conforming adaptive triangles for an orthographic relief, including cut cells.

Grid points hold the visible height or NaN outside the footprint. A diamond is
two right triangles sharing their hypotenuse. Both triangles must split at the
same midpoint, including across tile boundaries, or the shell would have cracks.
"""
import numpy as np


TILE = 32  # power of two, in sample intervals
MAX_FACES = 5_000_000


def _refinements(z, limit):
    """Propagate height residuals and mandatory silhouette splits from fine to coarse."""
    # Each discarded midpoint is at most its own interpolation residual plus
    # the largest error inherited from its endpoints. Accumulating the bounds
    # over the longest refinement path also limits error on long gentle curves.
    error = np.zeros(z.shape, dtype=np.float32)
    left, mid, right = slice(None, -1, 2), slice(1, None, 2), slice(2, None, 2)
    stride = 1
    while stride < TILE:
        h = z[::stride, ::stride]
        e = error[::stride, ::stride]
        x, y = e[::2, mid], e[mid, ::2]
        if stride > 1:
            # The four finer diagonal midpoints next to each axial edge.
            children = error[stride//2::stride, stride//2::stride]
            row = np.maximum(children[:, ::2], children[:, 1::2])
            x[:-1] = row[::2]
            np.maximum(x[1:], row[1::2], out=x[1:])
            col = np.maximum(children[::2], children[1::2])
            y[:, :-1] = col[:, ::2]
            np.maximum(y[:, 1:], col[:, 1::2], out=y[:, 1:])
        valid = np.isfinite(h)
        mixed = np.zeros((h.shape[0]//2, h.shape[1]//2), dtype=bool)
        for i in (left, mid, right):
            for j in (left, mid, right):
                mixed |= valid[i, j] != valid[mid, mid]
        if limit:
            x += np.fmax(0., np.abs(h[::2, mid] - .5*(h[::2, left]+h[::2, right])))
            y += np.fmax(0., np.abs(h[mid, ::2] - .5*(h[left, ::2]+h[right, ::2])))
        # Every cut cell is evaluated on the original lattice. This also
        # guarantees identical perimeter IDs for the independently coarsened lid.
        x[:-1][mixed] = x[1:][mixed] = np.inf
        y[:, :-1][mixed] = y[:, 1:][mixed] = np.inf
        center = e[mid, mid]
        np.maximum(x[:-1], x[1:], out=center)
        np.maximum(center, y[:, :-1], out=center)
        np.maximum(center, y[:, 1:], out=center)
        if limit:
            delta = np.maximum(np.abs(h[mid, mid] - .5*(h[left, left]+h[right, right])),
                               np.abs(h[mid, mid] - .5*(h[right, left]+h[left, right])))
            center += np.where(valid[mid, mid] & ~mixed, delta, 0)
        stride *= 2
    return (error > limit).ravel()


def _triangles(z, limit):
    split = _refinements(z, limit)
    width = z.shape[1]
    a = (np.arange(0, z.shape[0]-1, TILE, dtype=np.int32)[:, None]*width
         + np.arange(0, width-1, TILE, dtype=np.int32)).ravel()
    b = a+TILE*(width+1)
    work = np.column_stack((np.r_[a, b], np.r_[b, a], np.r_[a+width*TILE, a+TILE]))
    valid = np.isfinite(z.ravel())
    leaves = []
    size = 0
    for level in range(2*(TILE.bit_length()-1)+1):
        if level == 2*(TILE.bit_length()-1):
            leaves.append(work)
            break
        middle = (work[:, 0]+work[:, 1])//2
        refine = split[middle]
        done = work[~refine]
        leaves.append(done[valid[done[:, 0]]])
        size += len(leaves[-1])
        a, b, c = work[refine].T
        if size+2*len(a) > MAX_FACES:
            raise ValueError('Слишком много деталей для закрытия плоскостью. Увеличьте допуск.')
        m = middle[refine]
        work = np.column_stack((np.r_[c, b], np.r_[a, c], np.r_[m, m]))
    return np.concatenate(leaves)


def _clip(z, limit):
    """Clip partially occupied triangles. One crossing ID per unordered grid edge."""
    triangles = _triangles(z, limit)
    hits = np.isfinite(z.ravel()[triangles])
    counts = np.sum(hits, axis=1)
    # A checkerboard cell is ambiguous. Keep the two *empty* corners
    # connected on the diagonal. Otherwise a slit open to the outside can
    # become a chain of artificial through-holes. Both faces flip together.
    pair = np.flatnonzero((counts == 2) & ~hits[:, 2])
    a, b, c = triangles[pair].T
    opposite = a+b-c
    flip = ~np.isfinite(z.ravel()[opposite])
    rows = pair[flip]
    triangles[rows] = np.column_stack((c[flip], opposite[flip], b[flip]))
    hits[rows] = (False, False, True)
    counts[rows] = 1
    solid = triangles[counts == 3]
    codes, groups = [], []
    for count in (1, 2):
        # Rotate so 'a' is the sole inside or sole outside corner. Always
        # encode a crossing as (inside, outside), independent of the face.
        mask = counts == count
        index = np.nonzero(hits[mask] == (count == 1))[1]
        order = (index[:, None]+np.arange(3)) % 3
        a, b, c = np.take_along_axis(triangles[mask], order, axis=1).astype(np.int64).T
        groups.append((a, b, c))
        if count == 1:
            codes.extend((a*z.size+b, a*z.size+c))
        else:
            codes.extend((b*z.size+a, c*z.size+a))
    contour, ids = np.unique(np.concatenate(codes), return_inverse=True)
    if not len(contour):
        raise ValueError('В проекции не найден внешний контур.')
    a = groups[0][0]
    _, b, c = groups[1]
    u, v, p, r = np.split(ids.ravel()+z.size, [len(a), 2*len(a), 2*len(a)+len(b)])
    faces = np.vstack((solid, np.column_stack((a, u, v)), np.column_stack((p, b, c)), np.column_stack((p, c, r))))
    edges = np.column_stack((np.r_[u, r], np.r_[v, p]))
    used, compact = np.unique(faces.ravel(), return_inverse=True)
    perimeter = np.searchsorted(used, edges)
    return used[:-len(contour)], contour, compact.reshape(-1, 3), perimeter


def build_solid(z, origin, step, limit, base, trace, audit):
    """Join the sampled front to a flat lid, including walls of every visible bore."""
    top, contour, front, edges = _clip(z, limit)
    bottom, other, back, _ = _clip(z, 0.)
    if not np.array_equal(other, contour):
        raise ValueError('Контуры лицевой и задней поверхностей не совпали.')
    if len(front)+len(back)+2*len(edges) > MAX_FACES:
        raise ValueError('Сетка рельефа слишком велика. Увеличьте допуск.')
    width = z.shape[1]

    def xy(ids):
        return origin+np.column_stack((ids % width, ids//width))*step

    inside, outside = np.divmod(contour, z.size)
    ring, height = trace(xy(inside), xy(outside), z.ravel()[inside])
    upper = np.column_stack((np.vstack((xy(top), ring)), np.r_[z.ravel()[top], height]))
    lower = np.column_stack((np.vstack((xy(bottom), ring)), np.full(len(bottom)+len(ring), base)))
    a, b = edges.T
    low_a, low_b = edges.T+len(upper)+len(bottom)-len(top)
    # Use the shorter diagonal of each wall. On a cliff, the opposite
    # diagonal makes the short vertical side nearly collinear with two
    # long edges after float32 conversion.
    higher = upper[a, 2] >= upper[b, 2]
    walls = np.vstack((np.column_stack((b, a, np.where(higher, low_a, low_b))),
                       np.column_stack((np.where(higher, b, a), low_a, low_b))))
    faces = np.vstack((front, back[:, ::-1]+len(upper), walls)).astype(np.int32)
    audit.update(front_triangles=len(front), back_triangles=len(back), side_triangles=len(walls),
                 contour_edges=len(edges), front_vertices=len(upper), max_interpolation_mm=limit)
    return np.vstack((upper, lower)), faces
