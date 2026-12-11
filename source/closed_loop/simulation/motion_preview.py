"""Read-only, short control forecasts for the live Director's candidate choice."""
from __future__ import annotations

import copy
import math

import numpy as np

from closed_loop.simulation.traffic_occupancy import TrafficOccupancy, body_separation


CONTROL_FIELDS = ('path_mode','path_remaining_m','motion_model',
    'steering_angle_rad','speed_mps','lateral_m','lateral_bounds_m','limits')

PREVIEW_SEMANTICS = ('Read-only two-second tests of actual takeover/steering and initial occupancy adjustment. '
    'Hold the listed applied controls for this short forecast; later traffic may change them. '
    'Current ego/peer motion only, not future policy decisions. Lateral speed is an intent capped by '
    '0.3 times longitudinal speed; displacement also depends on steering and body length. '
    'A blocked start or tiny displacement cannot substantiate a rapid cut-in.')


def candidate_motion_context(core,i,motion):
    """Use the real takeover compiler and executor, without changing live state."""
    from closed_loop.director.live_director import apply_update, continuation

    view=copy.copy(core)
    view._roster=[v.copy() for v in core._roster]
    view.multi_specs=core.multi_specs.copy();view.multi_states=core.multi_states.copy()
    view.multi_commands=copy.deepcopy(core.multi_commands)
    view._director_update_ids=core._director_update_ids.copy()
    if i not in view.multi_specs:
        change=dict(actor_id=core._roster[i]['id'],motion=motion,
            instruction='Preview available motion from the current state.',role='pressure')
        if motion['mode']=='path':
            change['path_xy_m']=continuation(motion['path_xy_m'],core._npc_poses()[0][i])
        apply_update(view,dict(update_id='motion-preview',time_s=core.time_s,changes=[change]))
    control=view.actor_control_snapshot(i)
    result=dict(executable_controls={k:control[k] for k in CONTROL_FIELDS if k in control})
    if 'pedestrian_interaction' in control:
        result.update(pedestrian_interaction=control['pedestrian_interaction'],walking_route=control['walking_route'])
        return result
    if view.multi_specs[i].get('native_policy'):return result

    low,high=control['limits']['acceleration_mps2'];speed=float(core.npc_speed[i])
    ceiling=control['limits']['speed_mps'][1]
    accel=max(0.,min(2.,high,(ceiling-speed)/2.))
    lateral=0.
    if control['path_mode']=='route_lateral':
        target=float(view.multi_specs[i].get('target_lateral_m',0.))
        delta=target-control['lateral_m']
        if abs(delta)>.05:lateral=math.copysign(1.2,delta)
    f=core.ego_heading;left=np.array([-f[1],f[0]])
    previews=[]
    actions=[('maintain',0.,0.),('start_or_accelerate',accel,lateral)]
    if speed>.3:actions.append(('brake',max(low,-4.),0.))
    for name,a,lat in actions:
        view.multi_commands[i]=dict(acceleration_mps2=a,lateral_speed_mps=lat)
        occupancy=TrafficOccupancy(view,view._submitted_accelerations())
        occupancy.times=np.arange(0.,2.01,.1)
        others=occupancy.others(i)
        score,blocker,_=occupancy.score(i,a,others)
        applied=occupancy.adjust(i,a)
        p,h=occupancy.predict(i,applied)
        q,g=occupancy.predict(occupancy.ego,0.)
        gap=body_separation(p,h,occupancy.sizes[i],q,g,occupancy.sizes[occupancy.ego])
        displacement=p[-1]-p[0]
        previews.append(dict(motion=name,requested_acceleration_mps2=a,lateral_intent_mps=lat,
            initial_applied_acceleration_mps2=applied,
            requested_motion_blocker=core._roster[blocker]['id'] if score<0 and blocker is not None else None,
            displacement_ego_forward_left_m=np.round([displacement@f,displacement@left],3).tolist(),
            minimum_ego_body_gap_m=round(float(gap.min()),3)))
    result['motion_preview']=dict(horizon_s=2.,profiles=previews)
    return result
