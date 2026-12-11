"""Causal vehicle steering and arc-length spline paths for WS execution.

These operate on world states before collision checks or rendering. Longitudinal
commands are unchanged; no future ego states or model calls are involved.
"""
from __future__ import annotations
import math

import numpy as np
from scipy.interpolate import CubicSpline


MODEL = 'smooth_v3'


class SmoothPath:
    def __init__(self, points, initial_heading):
        points = np.asarray(points, float)
        station = np.r_[0., np.cumsum(np.linalg.norm(np.diff(points[:, :2], axis=0), axis=1))]
        initial = (points[1]-points[0]) / (station[1]-station[0])
        initial[:2] = initial_heading
        self.curve = CubicSpline(station, points, bc_type=((1, initial), (2, np.zeros(points.shape[1]))))
        self.parameter = np.linspace(0., station[-1], max(100, math.ceil(station[-1]/.04)+1))
        derivative = self.curve(self.parameter, 1)
        speed = np.linalg.norm(derivative[:, :2], axis=1)
        self.arc = np.r_[0., np.cumsum((speed[1:]+speed[:-1])*.5*np.diff(self.parameter))]
        self.length = float(self.arc[-1])

    def pose(self, distance):
        parameter = np.interp(distance, self.arc, self.parameter)
        point = self.curve(parameter)
        tangent = self.curve(parameter, 1)[:2]
        return point, tangent/np.linalg.norm(tangent)


def extended_route_pose(route, stations, station):
    """Continue endpoint tangents for a body already travelling beyond the clip."""
    from closed_loop.simulation.global_base_pipeline import route_pose
    point, tangent = route_pose(route, stations, station)
    outside = station if station < 0. else max(0., station-stations[-1])
    return point+outside*tangent, tangent


def advance_lane(state, vehicle, command, speed, distance, dt, route, stations, station, target_lateral,
                 *, lateral_bounds=None, lateral_correction=0., max_lateral_speed=1.2):
    """Track a lateral velocity intent with a persistent bicycle steering state."""
    point, tangent = extended_route_pose(route, stations, station)
    start, _ = extended_route_pose(route, stations, float(vehicle['s0']))
    normal = np.array([-tangent[1], tangent[0]])
    position = np.asarray(state['position_xy'], float)
    reference = np.asarray(vehicle['initial_xyz_m'][:2]) + point-start
    lateral = float(vehicle['offset'] + (position-reference)@normal)
    low, high = (sorted((vehicle['offset'], target_lateral)) if lateral_bounds is None
                 else lateral_bounds)
    desired_lateral = float(np.clip(command['lateral_speed_mps']+lateral_correction, -.3*speed, .3*speed))
    # Brake lateral motion before the destination, rather than snapping its
    # velocity to zero at a clipped position. Predict only our own short motion.
    predicted = lateral + state['lateral_speed']*.35
    desired_lateral = float(np.clip(desired_lateral,
        -math.sqrt(4.*max(0., predicted-low)), math.sqrt(4.*max(0., high-predicted))))
    # Once close to a boundary, small tracking corrections settle an overshoot
    # through steering; the body is never projected back to a lane coordinate.
    desired_lateral += 2.*(float(np.clip(predicted, low, high))-predicted)
    desired_lateral = float(np.clip(desired_lateral, -max_lateral_speed, max_lateral_speed))
    direction = float(vehicle['direction'])
    velocity = speed*direction*tangent + desired_lateral*normal
    heading = np.asarray(state['heading_xy'], float)
    yaw = math.atan2(heading[1], heading[0])
    desired_yaw = math.atan2(velocity[1], velocity[0]) if speed > 1e-8 else yaw
    error = math.atan2(math.sin(desired_yaw-yaw), math.cos(desired_yaw-yaw))
    wheelbase = float(vehicle['appearance']['length_m'])*.6
    curvature = error/max(1., speed*.22)
    curvature_limit = min(1/4.5, 3.5/max(speed*speed, .5))
    target_steering = math.atan(wheelbase*float(np.clip(curvature, -curvature_limit, curvature_limit)))
    steering = state['steering_rad']
    change = (target_steering-steering)*(1.-math.exp(-dt/.12))
    next_steering = steering+float(np.clip(change, -dt, dt))
    curvature = math.tan((steering+next_steering)*.5)/wheelbase
    angle = distance*curvature
    mid = yaw+angle*.5
    # Exact circular-arc displacement, including the straight-line limit.
    move = distance*np.sinc(angle/(2*math.pi))*np.array([math.cos(mid), math.sin(mid)])
    state.update(position_xy=(position+move).tolist(),
        heading_xy=[math.cos(yaw+angle), math.sin(yaw+angle)], steering_rad=next_steering,
        lateral=float(vehicle['offset']+(position+move-reference)@normal),
        lateral_speed=float(move@normal/dt))
    return float(move@tangent)


def advance_ego(state, command, speed, distance, dt, route, stations, station, bounds, max_lateral_speed):
    """Track ego's requested offset through the same continuous vehicle steering.

    Only the reference offset is bounded; the physical pose is never clipped.
    Keeping this reference also corrects gradual drift on a curved route.
    """
    vehicle = state['vehicle']
    point, tangent = extended_route_pose(route, stations, station)
    start, _ = extended_route_pose(route, stations, vehicle['s0'])
    normal = np.array([-tangent[1], tangent[0]])
    reference = np.array(vehicle['initial_xyz_m'][:2])+point-start
    lateral = vehicle['offset']+float((np.array(state['position_xy'])-reference)@normal)
    low, high = bounds if bounds is not None else (-math.inf, math.inf)
    intent = float(np.clip(command['lateral_speed_mps'], -.3*speed, .3*speed))
    state['target_lateral'] = float(np.clip(state['target_lateral']+intent*dt, low, high))
    progress = advance_lane(state, vehicle, command, speed, distance, dt, route, stations,
        station, state['target_lateral'], lateral_bounds=(low, high),
        lateral_correction=.8*(state['target_lateral']-lateral), max_lateral_speed=max_lateral_speed)
    point, tangent = extended_route_pose(route, stations, station+progress)
    normal = np.array([-tangent[1], tangent[0]])
    reference = np.array(vehicle['initial_xyz_m'][:2])+point-start
    state['lateral'] = vehicle['offset']+float((np.array(state['position_xy'])-reference)@normal)
    return progress
