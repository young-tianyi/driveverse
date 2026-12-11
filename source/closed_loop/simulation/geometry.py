"""Shared geometric helpers for executed trajectories."""
import copy

import numpy as np
from shapely.geometry import Polygon


def body_polygon(position, heading, length, width):
    heading = np.asarray(heading,float)
    heading = heading / np.linalg.norm(heading)
    left = np.array([-heading[1],heading[0]])
    return Polygon([np.asarray(position)+x*length/2*heading+y*width/2*left
                    for x,y in ((1,1),(1,-1),(-1,-1),(-1,1))])


def actor_commands(schedule, t):
    for entry in schedule['entries']:
        if entry['start_s']-1e-7 <= t < entry['end_s']-1e-7:
            action = entry['action']
            if action['schema_version']=='actor.actions.v1':
                return copy.deepcopy(action['actions'])
            return [{k:action[k] for k in ('actor_id','acceleration_mps2','lateral_speed_mps')}]
    raise ValueError(f'preserved actor schedule does not cover t={t}')
