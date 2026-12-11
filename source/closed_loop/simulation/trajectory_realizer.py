"""Pure numeric trajectory realization; no collision repair or actor selection."""
from __future__ import annotations
from typing import Any, Mapping
import numpy as np


def smoothstep5(u):
    u = np.clip(np.asarray(u, float), 0.0, 1.0)
    return u ** 3 * (10.0 - 15.0 * u + 6.0 * u ** 2)


def realize_command(command: Mapping[str, Any], times: np.ndarray) -> dict[str, np.ndarray]:
    """Materialize explicit initial state and velocity/lateral control windows.

    Constant cruise or quintic velocity ramps are integrated analytically.
    Thus the same command yields identical poses regardless of actor iteration
    order; no leader caps, position floors, or post-hoc projections occur here.
    """
    times = np.asarray(times, float)
    initial = command['initial_state']
    s = float(initial['route_s_m']) + float(initial['speed_mps']) * times
    v = np.full(times.shape, float(initial['speed_mps']))
    accel = np.zeros(times.shape)
    jerk = np.zeros(times.shape)
    previous_speed = float(initial['speed_mps'])
    for ramp in command.get('speed_windows', []):
        start, duration = float(ramp['start_s']), float(ramp['duration_s'])
        if duration <= 0:
            raise ValueError('speed ramp duration must be positive')
        dv = float(ramp['target_mps']) - previous_speed
        elapsed = np.maximum(times - start, 0.0)
        u = np.clip(elapsed / duration, 0.0, 1.0)
        # Integral of 10u^3-15u^4+6u^5 and the subsequent constant speed.
        integral = duration * (2.5*u**4 - 3.0*u**5 + u**6)
        integral += np.maximum(elapsed - duration, 0.0)
        s += dv * integral
        v += dv * smoothstep5(u)
        active = (times >= start) & (times <= start + duration)
        accel += np.where(active, dv / duration * (30*u**2 - 60*u**3 + 30*u**4), 0.0)
        jerk += np.where(active, dv / duration**2 * (60*u - 180*u**2 + 120*u**3), 0.0)
        previous_speed = float(ramp['target_mps'])
    lat = np.full(times.shape, float(initial['lateral_m']))
    for window in command.get('lateral_windows', []):
        start, duration = float(window['start_s']), float(window['duration_s'])
        if duration <= 0:
            raise ValueError('lateral window duration must be positive')
        before = float(window['from_m']); after = float(window['to_m'])
        lat += (after - before) * smoothstep5((times - start) / duration)
    result = {'s': s, 'lat': lat, 'speed': v, 'acceleration': accel, 'jerk': jerk}
    path = command.get('path_geometry')
    if path:
        from scipy.interpolate import CubicSpline
        points = np.asarray(path['route_frame_points'], float)
        if points.ndim != 2 or points.shape[1] != 2 or len(points) < 4 or not np.isfinite(points).all():
            raise ValueError('path_geometry needs >=4 finite route-frame points')
        distances = np.linalg.norm(np.diff(points,axis=0),axis=1)
        if np.any(distances <= 1e-6):
            raise ValueError('path_geometry points must be distinct')
        station = np.r_[0.,np.cumsum(distances)]
        spline = CubicSpline(station,points,axis=0,
            bc_type=((1,(points[1]-points[0])/distances[0]),
                     (1,(points[-1]-points[-2])/distances[-1])))
        progress = s-float(initial['route_s_m'])+float(path.get('initial_progress_m',0.))
        clipped = np.clip(progress,0.,station[-1])
        pose = spline(clipped);tangent = spline(clipped,1);second = spline(clipped,2)
        # Continue along the terminal lane instead of freezing at the path end.
        pose += np.minimum(progress,0.)[:,None]*((points[1]-points[0])/distances[0])
        pose += np.maximum(progress-station[-1],0.)[:,None]*((points[-1]-points[-2])/distances[-1])
        curvature = (tangent[:,0]*second[:,1]-tangent[:,1]*second[:,0]) / np.maximum(np.linalg.norm(tangent,axis=1)**3,1e-9)
        third=spline(clipped,3);norm=np.maximum(np.linalg.norm(tangent,axis=1),1e-9)
        curvature_rate=((tangent[:,0]*third[:,1]-tangent[:,1]*third[:,0])/norm**3
                        -3*curvature*np.sum(tangent*second,axis=1)/norm**2)
        curvature[(progress<0.) | (progress>station[-1])] = 0.
        curvature_rate[(progress<0.) | (progress>station[-1])] = 0.
        result.update(s=pose[:,0],lat=pose[:,1],path_progress=progress,path_curvature=curvature,
                      path_heading=tangent/np.maximum(np.linalg.norm(tangent,axis=1)[:,None],1e-9),
                      physical_acceleration=np.hypot(accel,v*v*curvature),
                      physical_jerk=np.hypot(jerk-v**3*curvature**2,3*v*accel*curvature+v**3*curvature_rate))
    return result
