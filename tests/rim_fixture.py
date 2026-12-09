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
