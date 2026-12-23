"""Procedural open-backed relief with a fold above the rim, optionally perforated."""
import numpy as np


def folded_relief_arrays(*, bore):
    count = 48
    angles = np.arange(count)*(2*np.pi/count)
    circle = np.column_stack((np.cos(angles), np.sin(angles)))
    rim = .00015*np.sin(angles*3)
    one = np.ones(count)
    layers = ((2, rim), (1, rim if bore else .25*one), (2, one), (1, one))
    vertices = np.vstack([np.column_stack((radius*circle,height)) for radius,height in layers])
    faces = []
    for i in range(count):
        j = (i+1)%count
        faces.extend(((i,j,2*count+j),(i,2*count+j,2*count+i),
                      (count+j,count+i,3*count+i),(count+j,3*count+i,3*count+j),
                      (2*count+i,2*count+j,3*count+j),(2*count+i,3*count+j,3*count+i)))
        if not bore:
            faces.append((count+i,count+j,4*count))
    if not bore:
        vertices = np.vstack((vertices, [0., 0., .25]))
    # The folded outer wall crosses the bore by 0.002 mm. Its exposed tip
    # is within the 0.005 mm budget even when STL rounding changes its sign.
    vertices[2*count] = (.998 if bore else .8, 0, .5)
    return vertices.astype(np.float32), np.asarray(faces,np.int32)


def uneven_annulus_arrays(count=48):
    # The two rims are cut at different, non-constant heights.
    theta = np.arange(count)*2*np.pi/count
    xy = np.column_stack((np.cos(theta), np.sin(theta)))
    outer = np.column_stack((3*xy, .12*np.cos(3*theta)))
    inner = np.column_stack((xy, .4+.13*np.sin(2*theta)))
    top = np.vstack((outer, inner))
    top[:, 2] = 2.
    faces = []
    for i in range(count):
        j = (i+1) % count
        a, b = i+count, j+count
        u, v, s, t = i+2*count, j+2*count, a+2*count, b+2*count
        faces.extend([(i,j,v), (i,v,u), (b,a,s), (b,s,t), (u,v,t), (u,t,s)])
    return np.vstack((outer, inner, top)).astype(np.float32), np.array(faces, np.int32)


def forked_frame_arrays(offset=.003, *, islands=False, tabs_only=False):
    outer = [(0., 0.), (4., 0.), (4., 4.), (0., 4.)]
    inner = [(1., 1.), (3., 1.), (3., 3.), (1., 3.)]
    coords = [(x, y, z) for ring in (outer, inner) for z in (0., 1.) for x, y in ring]
    faces = []
    for i in range(4):
        j = (i+1) % 4
        faces += [(i, j, j+4), (i, j+4, i+4), (i+4, j+4, j+12), (i+4, j+12, i+12),
                  (j+8, i+8, i+12), (j+8, i+12, j+12)]
    # An extra folded strip sits over one wall. It shares both uprights
    # and a thin bottom triangle with the proper, open annulus.
    coords += [(2., -offset, 0.), (2., -offset, 1.)]
    faces.append((1, 0, 16))
    if not tabs_only:
        faces += [(16, 0, 4), (16, 4, 17), (1, 16, 17), (1, 17, 5)]
    if islands:
        coords.extend([(5., 0., 0.), (5., .0001, 0.), (5., 0., .2), (5., .0001, .2)])
        faces.extend([(18, 19, 20), (19, 21, 20)])
    faces = np.array(faces, dtype=np.int32)
    return np.asarray(coords, np.float32), faces
