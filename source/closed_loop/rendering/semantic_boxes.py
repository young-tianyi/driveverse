"""Pinhole obstacle raster with the Ludus v3 front/back colour convention.

The two category colours encode the actor's local +X/-X ends. They are
not a fill/outline pair. Interpolate that coordinate across each face and
depth-test pixels, including partially near-clipped boxes.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from closed_loop.rendering.omnidream_hdmap import project

BOX_FACES = ((0, 1, 2, 3), (4, 5, 6, 7), (0, 1, 5, 4),
             (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7))
BOX_EDGES = ((0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6),
             (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7))
BOX_SIGNS = np.array([(x, y, z) for z in (-1, 1)
                      for x, y in ((-1, -1), (-1, 1), (1, 1), (1, -1))])


def _clip(vertices, near):
    result = []
    for a, b in zip(vertices, np.roll(vertices, -1, axis=0)):
        inside_a, inside_b = a[2] >= near, b[2] >= near
        if inside_a:
            result.append(a)
        if inside_a != inside_b:
            result.append(a + (b-a) * ((near-a[2]) / (b[2]-a[2])))
    return np.asarray(result)


def _triangle(image, depth_buffer, vertices, camera, front, back):
    uv = project(vertices[:, :3], camera)
    height, width = depth_buffer.shape
    lo = np.maximum(np.floor(uv.min(axis=0)), 0).astype(int)
    hi = np.minimum(np.ceil(uv.max(axis=0)), [width-1, height-1]).astype(int)
    if np.any(lo > hi):
        return
    a, b, c = uv
    denominator = (b[1]-c[1])*(a[0]-c[0]) + (c[0]-b[0])*(a[1]-c[1])
    if abs(denominator) < 1e-10:
        return
    x, y = np.meshgrid(np.arange(lo[0], hi[0]+1)+.5,
                       np.arange(lo[1], hi[1]+1)+.5)
    u = ((b[1]-c[1])*(x-c[0]) + (c[0]-b[0])*(y-c[1])) / denominator
    v = ((c[1]-a[1])*(x-c[0]) + (a[0]-c[0])*(y-c[1])) / denominator
    w = 1-u-v
    inverse_depth = u/vertices[0, 2] + v/vertices[1, 2] + w/vertices[2, 2]
    inside = (u >= -1e-8) & (v >= -1e-8) & (w >= -1e-8) & (inverse_depth > 0)
    depth = np.full_like(inverse_depth, np.inf)
    np.divide(1., inverse_depth, out=depth, where=inside)
    target = depth_buffer[lo[1]:hi[1]+1, lo[0]:hi[0]+1]
    visible = inside & (depth < target)
    if not visible.any():
        return
    numerator = (u*vertices[0, 3]/vertices[0, 2]
                 + v*vertices[1, 3]/vertices[1, 2]
                 + w*vertices[2, 3]/vertices[2, 2])
    t = np.zeros_like(numerator)
    np.divide(numerator, inverse_depth, out=t, where=inside)
    colors = back + np.clip(t[visible], 0., 1.)[:, None]*(front-back)
    pixels = image[lo[1]:hi[1]+1, lo[0]:hi[0]+1]
    pixels[visible] = np.rint(colors).clip(0, 255).astype(np.uint8)
    target[visible] = depth[visible]


def render_actor_boxes(state, camera_points, actor_colors, *, near=.3, far=150.):
    """Return RGB boxes with pixel depth occlusion and neutral wireframes."""
    camera = state['camera']
    height, width = camera['height_px'], camera['width_px']
    image = np.zeros((height, width, 3), np.uint8)
    depth_buffer = np.full((height, width), np.inf)
    edges = []
    for actor in state['actors']:
        if actor.get('conditioning_eligible') is False:
            continue
        local = BOX_SIGNS * (np.asarray(actor['dimensions_m'])/2)
        world = Rotation.from_quat(actor['orientation_xyzw']).apply(local)
        world += actor['position_xyz_m']
        points = camera_points(world, state)
        if points[:, 2].max() < near or points[:, 2].min() > far:
            continue
        vertices = np.column_stack([points, (BOX_SIGNS[:, 0]+1)/2])
        front, back = (np.asarray(c, float) for c in actor_colors(actor))
        for indices in BOX_FACES:
            polygon = _clip(vertices[list(indices)], near)
            for j in range(1, len(polygon)-1):
                _triangle(image, depth_buffer, polygon[[0, j, j+1]], camera, front, back)
        edges.extend((points[a].copy(), points[b].copy()) for a, b in BOX_EDGES)

    # Ludus obstacle wireframes are neutral grey, not the back-face colour.
    # Test against all boxes so hidden back edges do not show through fronts.
    for a, b in edges:
        if max(a[2], b[2]) < near:
            continue
        if a[2] < near:
            a += (b-a)*(near-a[2])/(b[2]-a[2])
        if b[2] < near:
            b += (a-b)*(near-b[2])/(a[2]-b[2])
        uv = project(np.array([a, b]), camera)
        # Clip in screen space before sampling to bound near-plane work.
        delta = uv[1]-uv[0]
        lo, hi = 0., 1.
        for axis, limit in ((0, width-1), (1, height-1)):
            if abs(delta[axis]) < 1e-12:
                if not 0 <= uv[0, axis] <= limit:
                    hi = -1.
                    break
                continue
            s0, s1 = sorted(((0-uv[0, axis])/delta[axis],
                             (limit-uv[0, axis])/delta[axis]))
            lo, hi = max(lo, s0), min(hi, s1)
        if lo > hi:
            continue
        steps = max(2, int(np.ceil(np.max(np.abs(delta))*(hi-lo))*2)+1)
        alpha = np.linspace(lo, hi, steps)
        xy = np.rint(uv[0] + alpha[:, None]*delta).astype(int)
        depth = 1 / ((1-alpha)/a[2] + alpha/b[2])
        x, y = xy[:, 0].clip(0, width-1), xy[:, 1].clip(0, height-1)
        visible = depth <= depth_buffer[y, x] + np.maximum(.01, .002*depth)
        image[y[visible], x[visible]] = 200
    return image
