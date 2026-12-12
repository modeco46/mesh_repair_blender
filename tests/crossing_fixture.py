import numpy as np


def crossed_tube(n=241, m=29, r=.4):
    """One continuous tube that crosses itself transversely, with no shared seam vertices."""
    t = (np.arange(n) + .17)*2*np.pi/n
    theta = (np.arange(m) + .27)*2*np.pi/m
    x, y = 3*np.sin(t), 1.3*np.sin(2*t)
    dx, dy = 3*np.cos(t), 2.6*np.cos(2*t)
    return _sweep(x, y, dx, dy, theta, np.full(n, r), 1.)


def rosette(lobes, n=277, m=19):
    """A twice-wound closed curve with several overlaps and a varying elliptical profile."""
    t = (np.arange(n)+.1951)*2*np.pi/n
    theta = (np.arange(m)+.0761)*2*np.pi/m
    radius = 2+.65*np.cos(lobes*t)
    x, y = radius*np.cos(2*t), radius*np.sin(2*t)
    dr = -lobes*.65*np.sin(lobes*t)
    dx, dy = -2*y+dr*np.cos(2*t), 2*x+dr*np.sin(2*t)
    return _sweep(x, y, dx, dy, theta, .238+.026*np.cos((lobes+1)*t), .82)


def _sweep(x, y, dx, dy, theta, radius, aspect):
    n, m = len(x), len(theta)
    length = np.hypot(dx, dy)
    points = np.stack((x[:, None] - np.outer(dy/length*radius, np.cos(theta)),
                       y[:, None] + np.outer(dx/length*radius, np.cos(theta)),
                       np.outer(aspect*radius, np.sin(theta))), axis=2)
    a = np.arange(n*m).reshape(n, m)
    b = np.roll(a, -1, axis=0)
    c, d = np.roll(b, -1, axis=1), np.roll(a, -1, axis=1)
    faces = np.array([a, c, b, a, d, c]).reshape(2, 3, -1).transpose(0, 2, 1).reshape(-1, 3)
    return points.reshape(-1, 3), faces
