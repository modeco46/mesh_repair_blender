import numpy as np


def crossed_tube(n=241, m=29, r=.4):
    """One continuous tube that crosses itself transversely, with no shared seam vertices."""
    t = (np.arange(n) + .17)*2*np.pi/n
    theta = (np.arange(m) + .27)*2*np.pi/m
    x, y = 3*np.sin(t), 1.3*np.sin(2*t)
    dx, dy = 3*np.cos(t), 2.6*np.cos(2*t)
    length = np.hypot(dx, dy)
    offset = r*np.cos(theta)
    points = np.stack((x[:, None] - np.outer(dy/length, offset), y[:, None] + np.outer(dx/length, offset),
                       np.tile(r*np.sin(theta), (n, 1))), axis=2)
    a = np.arange(n*m).reshape(n, m)
    b = np.roll(a, -1, axis=0)
    c, d = np.roll(b, -1, axis=1), np.roll(a, -1, axis=1)
    faces = np.array([a, c, b, a, d, c]).reshape(2, 3, -1).transpose(0, 2, 1).reshape(-1, 3)
    return points.reshape(-1, 3), faces
