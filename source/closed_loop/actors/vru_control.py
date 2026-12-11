"""Short-horizon VRU speed controller using current geometry only.

Keeps the recorded velocity direction; yields to predicted overlap, then
recovers toward the initial speed. Does not spawn, teleport, script crossing,
read future tracks, or change the ego action. It is not a sidewalk planner.
"""
import numpy as np


def is_vru(category):
    return category.startswith('human.pedestrian') or category == 'vehicle.bicycle'


def speed_command(position, direction, speed, desired_speed, category, obstacles):
    pedestrian = category.startswith('human.pedestrian')
    acceleration_limit, brake_limit = (0.8, 2.0) if pedestrian else (1.5, 3.5)
    target = desired_speed
    blocking = None
    velocity = direction * speed
    for actor_id, other_position, other_velocity, radius in obstacles:
        delta = np.asarray(other_position) - position
        relative_velocity = np.asarray(other_velocity) - velocity
        denominator = float(relative_velocity @ relative_velocity)
        t = float(np.clip(-delta @ relative_velocity / denominator, 0, 1.5)) if denominator > 1e-9 else 0.
        closest = float(np.linalg.norm(delta + t * relative_velocity))
        # Do not brake for a vehicle already behind and receding, or a
        # parallel neighbour outside the footprints' separation reserve.
        if (closest < radius and delta @ direction > 0
                and delta @ relative_velocity < 0):
            target = 0.
            blocking = actor_id
            break
    acceleration = float(np.clip((target - speed) * 2, -brake_limit, acceleration_limit))
    return acceleration, {'desired_speed_mps': desired_speed, 'target_speed_mps': target,
                          'acceleration_mps2': acceleration, 'yield_to_actor_id': blocking,
                          'controller': 'current_geometry_yield_v1'}
