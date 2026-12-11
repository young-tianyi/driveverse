"""Shared motion prediction and footprint clearance (pure numpy, no simulator imports).

CTRV = constant turn rate and velocity: captures vehicles curving through junctions, which a
constant-velocity line misses (the dominant 2091 failure). Footprints are 3 circles along the heading.
"""
import math

import numpy as np

MAX_YAW_RATE = 0.8  # rad/s clip against noisy angular velocity


def ctrv(x, y, heading, speed, yaw_rate, ts):
    """Positions/headings along constant turn rate + speed. heading rad, yaw_rate rad/s (CARLA sign)."""
    w = max(-MAX_YAW_RATE, min(MAX_YAW_RATE, yaw_rate))
    ts = np.asarray(ts, dtype=float)
    if abs(w) < 1e-3:
        return x + speed * math.cos(heading) * ts, y + speed * math.sin(heading) * ts, heading + 0 * ts
    hs = heading + w * ts
    return (x + speed / w * (np.sin(hs) - math.sin(heading)),
            y - speed / w * (np.cos(hs) - math.cos(heading)), hs)


def circles(xs, ys, hs, ex, ey):
    """(T,3,2) circle centres covering a ex x ey (half extents) box, plus radius."""
    off = max(0.0, ex - ey)
    k = np.array([-1.0, 0.0, 1.0])
    cx = xs[:, None] + off * k[None] * np.cos(hs)[:, None]
    cy = ys[:, None] + off * k[None] * np.sin(hs)[:, None]
    return np.stack([cx, cy], -1), 1.25 * ey


def clearance(a, ra, b, rb):
    """Per-time minimum clearance between two circle sets (T,3,2) -> (T,)."""
    d = np.linalg.norm(a[:, :, None, :] - b[:, None, :, :], axis=-1)
    return d.min(axis=(1, 2)) - ra - rb


def mover_path(m, ts):
    """m: dict(x,y,vx,vy,yaw_rate_dps,ex,ey,walker). Walkers move at constant velocity."""
    speed = math.hypot(m['vx'], m['vy'])
    heading = math.atan2(m['vy'], m['vx']) if speed > 0.2 else math.radians(m.get('yaw', 0.0))
    w = 0.0 if m.get('walker') else math.radians(m.get('yaw_rate_dps', 0.0))
    xs, ys, hs = ctrv(m['x'], m['y'], heading, speed, w, ts)
    if speed <= 0.2:
        hs = np.full_like(xs, math.radians(m.get('yaw', 0.0)))
    return xs, ys, hs


def actor_extents(actor):
    """Half extents (along heading, lateral) of an actor's footprint. Parked cars spawned by the route as
    `static.prop.mesh` report their bounding box with the axes swapped (about 2.5 m long x 3.9 m wide, while the
    car really lies along the kerb). Taken at face value they stick ~0.7 m into the driving lane, so the lead guard
    braked for them and the driver swerved into the oncoming lane to pass parked cars that were not in the lane."""
    bb = actor.bounding_box
    ex, ey = bb.extent.x, bb.extent.y
    if actor.type_id == 'static.prop.mesh':
        return max(ex, ey), min(ex, ey)
    return ex, ey
