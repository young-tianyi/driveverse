"""Bounded NPC-only plans and deterministic, continuous cut-in trajectories."""
from __future__ import annotations
import math
import numpy as np
from closed_loop.simulation.global_base_pipeline import route_pose

PLAN_SCHEMA='actor.intervention.v1'


def right_cutin_candidates(env):
    positions,headings=env._npc_poses()
    forward=env.ego_heading;left=np.array([-forward[1],forward[0]])
    candidates=[]
    for i,actor in enumerate(env._roster):
        delta=positions[i]-env.ego_position
        x,y=float(delta@forward),float(delta@left)
        if (actor['category']!='automobile' or actor['parked'] or actor['direction']!=1
            or headings[i]@forward<.9 or not 8<=x<=40 or not -5.5<=y<=-2.4):continue
        candidates.append({'actor_id':actor['id'],'forward_m':x,'left_m':y,
            'speed_mps':float(env.npc_speed[i]),'dimensions_m':[
                actor['appearance'][k] for k in ('length_m','width_m','height_m')]})
    return candidates


def compile_plan(raw,env):
    """Reject arbitrary actor IDs, ego commands, unbounded parameters and stale plans."""
    fields={'schema_version','primitive','actor_id','start_time_s','duration_s',
            'target_lateral_m','desired_speed_mps','reason'}
    if not isinstance(raw,dict) or set(raw)!=fields or raw['schema_version']!=PLAN_SCHEMA:
        raise ValueError('expected exact actor.intervention.v1 NPC-only plan fields')
    if raw['primitive']!='right_cutin':raise ValueError('v1 only supports right_cutin')
    candidates={c['actor_id']:c for c in right_cutin_candidates(env)}
    if raw['actor_id'] not in candidates:raise ValueError('cut-in actor must be an existing moving right-side forward vehicle')
    values={}
    for key in ['start_time_s','duration_s','target_lateral_m','desired_speed_mps']:
        v=raw[key]
        if isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v):
            raise ValueError(f'{key} must be finite numeric')
        values[key]=float(v)
    start=values['start_time_s'];duration=values['duration_s'];speed=values['desired_speed_mps']
    if not .5<=start<=2.:raise ValueError('cut-in start must be between 0.5 and 2 seconds')
    if not 2.5<=duration<=4.:raise ValueError('cut-in duration must be between 2.5 and 4 seconds')
    if start+duration>env.config.duration_s+1e-8:raise ValueError('cut-in must finish within episode')
    if values['target_lateral_m']!=0.:raise ValueError('cut-in target is the fixed navigation route, offset 0; never chase ego')
    if not 3.<=speed<=14.:raise ValueError('actor desired speed must be between 3 and 14 m/s')
    if abs(speed-candidates[raw['actor_id']]['speed_mps'])>3.:
        raise ValueError('cut-in desired speed must stay within 3 m/s of initial actor speed')
    if not isinstance(raw['reason'],str) or not raw['reason'].strip():raise ValueError('plan needs a reason')
    return {**raw,**values}


def phase(plan,time_s):
    if not plan:return 'disabled'
    if time_s<plan['start_time_s']:return 'waiting'
    if time_s<plan['start_time_s']+plan['duration_s']:return 'cutting_in'
    return 'completed'


def smooth_progress(plan,time_s):
    u=float(np.clip((time_s-plan['start_time_s'])/plan['duration_s'],0.,1.))
    # Zero lateral velocity and acceleration at both endpoints.
    return u**3*(10.-15.*u+6.*u*u)


def cutin_position(env,index,station,time_s):
    actor=env._roster[index]
    heading=np.asarray(actor['initial_heading_xy'])
    nominal=np.asarray(actor['initial_xyz_m'][:2])+(station-actor['s0'])*heading
    center,_=route_pose(env.route,env.route_s,float(np.clip(station,0,env.route_s[-1])))
    progress=smooth_progress(env.actor_plan,time_s)
    # Blend the real source trajectory into the fixed navigation route. The
    # target is independent of ego speed/offset and no initial pose is moved.
    return (1-progress)*nominal+progress*center


def apply_pose(env,positions,headings):
    if not env.actor_plan:return positions,headings
    index=env.actor_index;s=float(env.npc_s[index]);t=env.time_s
    positions[index]=cutin_position(env,index,s,t)
    epsilon=1e-3;speed=float(env.npc_speed[index])
    derivative=(cutin_position(env,index,s+speed*epsilon,t+epsilon)
                -cutin_position(env,index,s-speed*epsilon,t-epsilon))
    norm=np.linalg.norm(derivative)
    if norm>1e-8:headings[index]=derivative/norm
    return positions,headings
