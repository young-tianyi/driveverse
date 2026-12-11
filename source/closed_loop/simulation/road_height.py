"""Local road elevation for 2D motion, preserving each body's source clearance."""
from functools import lru_cache

import numpy as np
from scipy.spatial import cKDTree


class RoadHeight:
    def __init__(self, geometry):
        points = []
        for line in geometry:
            xyz = np.asarray(line.get('xyz_m', []), float)
            if xyz.ndim != 2 or xyz.shape[1] != 3:
                continue
            # Uniform spacing prevents dense source polylines dominating a fit.
            for a, b in zip(xyz[:-1], xyz[1:]):
                length = np.linalg.norm(b[:2] - a[:2])
                n = max(1, int(np.ceil(length / 2.)))
                points.extend(a + (b-a)*u for u in np.linspace(0., 1., n, endpoint=False))
            points.append(xyz[-1])
        self.points = np.unique(np.asarray(points).reshape(-1, 3), axis=0)
        self.tree = cKDTree(self.points[:, :2]) if len(self.points) else None

    @lru_cache(maxsize=8192)
    def plane(self, x, y, reference_z):
        if self.tree is None:
            return reference_z, 0., 0.
        distance, indices = self.tree.query([x, y], k=min(64, len(self.points)))
        p = self.points[np.atleast_1d(indices)]
        distance = np.atleast_1d(distance)
        # Select the local road level before fitting; overpasses must not be
        # averaged with the road underneath. The anchor predicts the level.
        seed = np.argmin(distance**2 + 4.*(p[:, 2]-reference_z)**2)
        keep = np.abs(p[:, 2]-p[seed, 2]) < 2.
        p = p[keep]; distance = distance[keep]
        delta = p[:, :2] - [x, y]
        weight = np.exp(-(distance**2-distance.min()**2)/72.)
        design = np.column_stack((np.ones(len(p)), delta))
        # Tiny slope regularization also handles a single available road line.
        matrix = design.T @ (weight[:, None]*design) + np.diag([0., 1e-4, 1e-4])
        fit = np.linalg.solve(matrix, design.T @ (weight*p[:, 2]))
        return tuple(fit)

    def height(self, xy, anchor_xyz, half_height):
        anchor = np.asarray(anchor_xyz, float)
        if np.array_equal(xy, anchor[:2]):
            return float(anchor[2])
        z0, dx, dy = self.plane(*anchor[:2], anchor[2]-half_height)
        reference = z0 + np.dot(np.asarray(xy)-anchor[:2], [dx, dy])
        z, _, _ = self.plane(*xy, float(reference))
        return float(anchor[2] + z-z0)
