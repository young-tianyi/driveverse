"""Close-range NPC selection/injection with reproducible difficulty presets."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from shapely.geometry import Polygon
from closed_loop.simulation.global_base_pipeline import route_pose, _obb_overlap

# Forward distance is from ego front bumper to NPC center projected on ego x.
DIFFICULTY = {
    'easy': {'front_distance_m':14.,'speed_delta_mps':0.,'merge_speed_mps':1.2},
    'medium': {'front_distance_m':10.,'speed_delta_mps':-.5,'merge_speed_mps':1.8},
    'hard': {'front_distance_m':6.,'speed_delta_mps':-1.,'merge_speed_mps':2.4},
}
EGO_FRONT_M=2.3


def recoverability_summary(front_distance_m, actor_length_m, ego_speed_mps, actor_speed_mps, reference=None):
    clearance=float(front_distance_m)-float(actor_length_m)/2
    closing=max(0.,float(ego_speed_mps)-float(actor_speed_mps))
    result={'bumper_clearance_m':clearance,'closing_speed_mps':closing,
        'longitudinal_ttc_s':clearance/closing if closing>0 and clearance>0 else None,
        'assumption':'actor holds current longitudinal speed; advisory only, ignores future braking, lateral overlap and other traffic'}
    if reference is not None:
        available=clearance-reference['clearance_reserve_m']-closing*reference['reaction_s']
        required=(closing*closing/(2*available) if available>0 else None) if closing>0 else 0.
        result.update(reference_response=dict(reference), available_relative_braking_distance_m=available,
            required_ego_braking_mps2=required,
            within_reference_response=bool(available>0 and required is not None and required<=reference['braking_mps2']))
    return result


def eligible_actor_geometry(primitive, front_range, x, y, actor_width=1.9):
    lateral_ok=(-5.5<=y<=-2.4 if primitive=='right_cutin' else
                2.4<=y<=5.5 if primitive=='left_cutin' else abs(y)<(1.9+actor_width)/2)
    return front_range[0]<=x<=front_range[1] and lateral_ok


def lateral_bounds(env):
    if env.config.actor_control_lateral_bounds_m is not None:
        return tuple(env.config.actor_control_lateral_bounds_m)
    offset=float(env._roster[env.actor_index]['offset'])
    if env.config.actor_control_primitive=='left_cutin':
        return min(0.,offset),max(5.5,offset)
    return min(-5.5,offset),max(0.,offset)


def initial_candidates(env):
    if env.config.actor_control_primitive=='pedestrian_crossing':
        return []
    origin=np.array(env.initial['ego']['position_xyz_m'][:2])
    f=Rotation.from_quat(env.initial['ego']['orientation_xyzw']).apply([1,0,0])[:2]
    f/=np.linalg.norm(f);left=np.array([-f[1],f[0]])
    result=[]
    for i,v in enumerate(env._roster):
        d=np.array(v['initial_xyz_m'][:2])-origin;x=float(d@f)-EGO_FRONT_M;y=float(d@left)
        if (not v['parked'] and v['category']=='automobile' and v['direction']==1
            and np.array(v['initial_heading_xy'])@f>.9 and eligible_actor_geometry(
                env.config.actor_control_primitive,env.config.actor_control_front_range_m,x,y,v['appearance']['width_m'])):
            result.append((i,x,y))
    return result


def ensure_control_actor(env):
    if env.config.actor_control_primitive=='pedestrian_crossing':
        preferred=env.config.actor_control_actor_id
        candidates=[(i,v) for i,v in enumerate(env._roster)
                    if v['id']==preferred and v.get('source_category','').startswith('human.pedestrian')
                    and i in env._vru_indices and v['speed']>0.1]
        if len(candidates)!=1:
            raise ValueError('pedestrian_crossing requires one existing moving human.pedestrian actor')
        i,v=candidates[0];env.actor_index=i;v['controlled_actor']=True
        env.actor_injection={'injected':False,'actor_id':v['id'],'primitive':'pedestrian_crossing',
            'initial_speed_mps':float(v['speed']),'initial_direction_world_xy':None}
        initial_actor=env.initial['actors'][i]
        if initial_actor.get('visibility_entry'):
            env.actor_injection.update(injected=True, visibility_entry=initial_actor['visibility_entry'],
                                       initially_present_in_source=False)
        return
    spec=DIFFICULTY[env.config.actor_control_difficulty]
    found=initial_candidates(env)
    preferred=env.config.actor_control_actor_id
    if preferred:
        found=[v for v in found if env._roster[v[0]]['id']==preferred]
        if not found:raise ValueError('requested actor is outside the configured primitive/front window')
    if found:
        i,x,y=min(found,key=lambda v:abs(v[1]-spec['front_distance_m']))
        env.actor_index=i
        if env.config.actor_control_lateral_bounds_m is not None and not (env.config.actor_control_lateral_bounds_m[0] <= env._roster[i]['offset'] <= env.config.actor_control_lateral_bounds_m[1]):
            raise ValueError('initial actor offset outside configured lateral bounds')
        env._roster[i]['controlled_actor']=True
        env.actor_injection={'injected':False,'actor_id':env._roster[i]['id'],
            'front_distance_m':x,'left_m':y,'difficulty':env.config.actor_control_difficulty}
        return
    if not env.config.actor_control_inject_if_missing:
        raise ValueError('no eligible actor in ego-front 5-15m window; injection disabled')
    if env.config.actor_control_primitive!='right_cutin':
        raise ValueError('this primitive requires an existing eligible actor; injection is only supported for right_cutin')
    # Injection requires a mapped, same-direction right lane, not a sidewalk.
    feature=env.initial['features'];right=feature.get('right_lane_id')
    if not (env.is_nuscenes or getattr(env,'is_waymo',False) or getattr(env,'is_pav',False)) or not right:
        raise ValueError('NPC injection requires a mapped right CAR lane')
    geometry=json.loads(Path(env.bundle['map_geometry_path']).read_text())
    source=Path(geometry['source_map_path'])
    if not source.is_absolute():source=(Path(env.bundle['map_geometry_path']).parent/source).resolve()
    if hashlib.sha256(source.read_bytes()).hexdigest()!=geometry['source_map_sha256']:
        raise ValueError('injection source map hash mismatch')
    if getattr(env,'is_waymo',False):
        points=geometry.get('lane_polygons',{}).get(right)
        if not points:raise ValueError('Waymo right lane has no source-boundary corridor; injection unavailable')
        polygon=Polygon(points)
    else:
        data=json.loads(source.read_text());nodes={n['token']:[n['x'],n['y']] for n in data['node']}
        polygons={p['token']:Polygon([nodes[n] for n in p['exterior_node_tokens']]) for p in data['polygon']}
        lane=next((l for l in data['lane'] if l['token']==right and l.get('lane_type')=='CAR'),None)
        if lane is None:raise ValueError('right CAR lane polygon unavailable')
        polygon=polygons[lane['polygon_token']]
    section=next((s for s in feature['nearby_lane_sections'] if s['lane_id']==right),None)
    if section is None:raise ValueError('right lane cross-section unavailable')
    lateral=float(section['offset_left_m'])
    origin=np.array(env.initial['ego']['position_xyz_m'][:2])
    f=Rotation.from_quat(env.initial['ego']['orientation_xyzw']).apply([1,0,0])[:2];f/=np.linalg.norm(f)
    left=np.array([-f[1],f[0]])
    chosen=None
    # Stay within the user-defined window; prefer requested preset distance.
    for distance in sorted(np.arange(env.config.actor_control_front_range_m[0],env.config.actor_control_front_range_m[1]+.001,.5),key=lambda d:abs(d-spec['front_distance_m'])):
        x=float(distance+EGO_FRONT_M);center=origin+x*f+lateral*left
        corners=[center+sx*2.3*f+sy*.95*left for sx,sy in [(-1,-1),(-1,1),(1,1),(1,-1)]]
        if not polygon.buffer(.05).covers(Polygon(corners)):continue
        if any(_obb_overlap(center,f,5.6,2.9,np.array(v['initial_xyz_m'][:2]),
            np.array(v['initial_heading_xy']),v['appearance']['length_m'],v['appearance']['width_m'])
            for v in env._roster):continue
        chosen=(x,float(distance),center);break
    if chosen is None:raise ValueError('no collision-free insertion on right CAR lane in front 5-15m window')
    x,distance,center=chosen
    actor_id='injected-threat-'+hashlib.sha256((env.bundle['state_sha256']+str(env.config.seed)+env.config.actor_control_difficulty).encode()).hexdigest()[:12]
    speed=max(2.,min(14.,env.initial['ego']['speed_mps']+spec['speed_delta_mps']))
    ground=float(geometry['ground_z_m'])
    env._roster.append({'id':actor_id,'lane':f'1:{round(lateral/3.)}','direction':1,'s0':x,
        'offset':lateral,'speed':speed,'desired_speed':speed,'accel_limit_mps2':1.2,
        'parked':False,'category':'automobile','source_category':'vehicle.car',
        'controlled_actor':True,'injected':True,'initial_xyz_m':[*center.tolist(),ground+.75],
        'initial_orientation_xyzw':Rotation.from_euler('z',np.arctan2(f[1],f[0])).as_quat().tolist(),
        'initial_heading_xy':f.tolist(),'appearance':{'class':'sedan','length_m':4.6,'width_m':1.9,
            'height_m':1.5,'body_color':[45,55,65],'glass_color':[30,40,50],'wheel_color':[20,20,20],
            'parked':False,'actor_id':actor_id}})
    env.actor_index=len(env._roster)-1
    if env.config.actor_control_lateral_bounds_m is not None and not (env.config.actor_control_lateral_bounds_m[0] <= lateral <= env.config.actor_control_lateral_bounds_m[1]):
        raise ValueError('injected actor offset outside configured lateral bounds')
    env.actor_injection={'injected':True,'actor_id':actor_id,'front_distance_m':distance,
        'left_m':lateral,'difficulty':env.config.actor_control_difficulty,'right_lane_id':right,
        'initial_clearance':'full footprint in CAR lane; expanded OBB clear of all source actors',
        'initial_rgb_alignment':'injected actor absent from source RGB; verify generated appearance explicitly'}


def actor_observation(env,public):
    import copy
    if env.config.composed_actor_plan_path:
        return env.composed_actor_observation(public)
    result=copy.deepcopy(public);i=env.actor_index;positions,headings=env._npc_poses()
    f=env.ego_heading;left=np.array([-f[1],f[0]]);delta=positions[i]-env.ego_position
    nearby=[]
    for j,v in enumerate(env._roster):
        d=positions[j]-positions[i]
        if j!=i and np.linalg.norm(d)<35:
            nearby.append({'actor_id':v['id'],'position_relative_xy_m':d.tolist(),
                'speed_mps':float(env.npc_speed[j]),'parked':v['parked']})
    if env.config.actor_control_primitive=='pedestrian_crossing':
        i=env.actor_index;direction=env._vru_directions[i]
        relative_velocity=direction*env.npc_speed[i]-env.ego_heading*env.ego_speed
        nearby.sort(key=lambda a:np.linalg.norm(a['position_relative_xy_m']))
        nearby=nearby[:12]
        result['actor_control']={'enabled':True,'actor_id':env._roster[i]['id'],
            'actor_type':'pedestrian','primitive':'pedestrian_crossing',
            'speed_mps':float(env.npc_speed[i]),
            'position_relative_xy_m':[float(delta@f),float(delta@left)],
            'position_relative_world_xy_m':delta.tolist(),
            'crossing_direction_world_xy':direction.tolist(),
            'relative_velocity_xy_mps':relative_velocity.tolist(),
            'ego_speed_mps':float(env.ego_speed),
            'nearby_actors':nearby,'spawn':env.actor_injection,
            'limits':{'acceleration_mps2':[-2.,1.],'lateral_speed_mps':[0.,0.]},
            'action_semantics':'acceleration changes walking speed along the fixed initial crossing direction; lateral_speed_mps must be zero',
            'target':'act hesitant and unpredictable within the crosswalk while avoiding contact',
            'observation_view':'ego front camera, shared current frame; not a pedestrian-mounted camera'}
        return result
    result['actor_control']={'enabled':True,'actor_id':env._roster[i]['id'],
        'difficulty':env.config.actor_control_difficulty,'limits':{'acceleration_mps2':[-6.,3.],
            'lateral_speed_mps':[-DIFFICULTY[env.config.actor_control_difficulty]['merge_speed_mps'],
                                 DIFFICULTY[env.config.actor_control_difficulty]['merge_speed_mps']]},
        'speed_mps':float(env.npc_speed[i]),'lateral_m':float(env.actor_lateral),
        'front_distance_m':float(delta@f)-EGO_FRONT_M,'left_m':float(delta@left),
        'nearby_actors':nearby,'spawn':env.actor_injection,
        'primitive':env.config.actor_control_primitive,'lateral_bounds_m':lateral_bounds(env),
        'target':('hold initial lane offset' if env.config.actor_control_primitive=='lead_vehicle_hard_brake' else 'case-defined maneuver toward navigation route'),
        'observation_view':'ego front camera, shared current frame; this is not an actor-mounted camera'}
    result['actor_control']['recoverability']=recoverability_summary(
        float(delta@f)-EGO_FRONT_M,env._roster[i]['appearance']['length_m'],
        env.ego_speed,env.npc_speed[i],env.config.actor_control_response_reference)
    return result
