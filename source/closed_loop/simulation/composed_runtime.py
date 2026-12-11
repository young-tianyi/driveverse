"""Opt-in existing-actor compositions; the original single-NPC runtime is unchanged.

Lane actors use the ego route with their original position preserved. Junction
actors follow explicitly stored metric paths. Independent short model controls
change speed/lateral motion; all actors advance against the same world snapshot.
"""
from __future__ import annotations
import copy
from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
from closed_loop.simulation.clipgt_runtime import ClipGTDrivingEnv
from closed_loop.agents.driving_contract import normalize_agent_action
from closed_loop.simulation.global_base_pipeline import route_pose
from closed_loop.simulation.interactive_env import InteractiveEgoEnv
from closed_loop.simulation.motion_smoothing import MODEL as SMOOTH_MODEL, SmoothPath, advance_lane


class ComposedDrivingEnv(ClipGTDrivingEnv):
    def _load_scene(self):
        original=self.config
        self.config=replace(original,actor_control_enabled=False,composed_actor_plan_path=None)
        try: super()._load_scene()
        finally: self.config=original
        self.composition=json.loads(Path(original.composed_actor_plan_path).read_text())
        if self.composition.get('schema_version')!='recorded.actor_composition.v1':
            raise ValueError('unsupported recorded composition')
        if self.composition['candidate_id']!=self.initial['candidate_id']:
            raise ValueError('composition belongs to another source frame')
        specs=self.composition['actors']
        if not specs or len({s['actor_id'] for s in specs})!=len(specs):
            raise ValueError('composition requires distinct existing actors')
        self.multi_specs={}
        if self.is_waymo:
            from closed_loop.rendering.actor_conditioning import annotate_roster
            annotate_roster(self.initial, [s['actor_id'] for s in specs])
            by_id = {a['actor_id']: a for a in self.initial['actors']}
            for vehicle in self._roster:
                vehicle['conditioning'] = {key:copy.deepcopy(value) for key,value in
                    by_id[vehicle['id']].items() if key in {
                        'origin','initially_present_in_source','initial_visibility','director_participant',
                        'entry_authorized','conditioning_eligible','conditioning_reason','visibility_entry'}}
        for spec in specs:
            if spec.get('native_policy'):
                from closed_loop.compatibility.native_control import resolve_policy_assets
                spec = dict(spec, native_policy=resolve_policy_assets(
                    spec['native_policy'], original.composed_actor_plan_path))
            indices=[i for i,v in enumerate(self._roster) if v['id']==spec['actor_id']]
            if len(indices)!=1: raise ValueError('composition actor absent from original roster')
            i=indices[0];v=self._roster[i]
            if spec.get('rendering') == 'world_state_only':
                v.setdefault('conditioning', {}).update(
                    conditioning_eligible=False, conditioning_reason='world_state_only_participant')
                next(a for a in self.initial['actors'] if a['actor_id']==v['id']).update(
                    conditioning_eligible=False, conditioning_reason='world_state_only_participant')
            from closed_loop.actors.vru_control import is_vru
            pedestrian = is_vru(v.get('source_category', v['category']))
            if v['category']!='automobile' and not pedestrian:
                raise ValueError('composition requires a vehicle or path-following VRU')
            if pedestrian and spec['mode']!='path':
                raise ValueError('composed VRU must follow an explicit path')
            if pedestrian:
                bounds=spec.get('acceleration_limits_mps2',[-2.,1.])
                if (len(bounds)!=2 or any(isinstance(x,bool) or not isinstance(x,(int,float))
                        or not math.isfinite(x) for x in bounds)
                        or not -3.<=bounds[0]<=0.<=bounds[1]<=2.5):
                    raise ValueError('invalid composed VRU acceleration limits')
                spec={**spec,'acceleration_limits_mps2':list(bounds)}
            speed_ceiling=spec.get('speed_ceiling_mps')
            if speed_ceiling is not None:
                if (isinstance(speed_ceiling,bool) or not isinstance(speed_ceiling,(int,float))
                        or not math.isfinite(speed_ceiling)
                        or speed_ceiling < v['speed']-1e-6
                        or speed_ceiling > original.max_speed_mps+1e-6):
                    raise ValueError('controlled actor speed ceiling must include its initial speed and stay within runtime max speed')
                v['desired_speed']=float(speed_ceiling)
                v['speed_ceiling_mps']=float(speed_ceiling)
                spec={**spec,'speed_ceiling_mps':float(speed_ceiling)}
            if pedestrian and (speed_ceiling is None or speed_ceiling>3.2):
                raise ValueError('composed VRU needs a speed ceiling at most 3.2 m/s')
            if spec['mode'] not in {'route_lateral','path'}: raise ValueError('unsupported actor path mode')
            if spec['mode']=='path':
                path=np.asarray(spec['path_xy_m'],float)
                if path.ndim!=2 or path.shape[1]!=2 or len(path)<3 or not np.isfinite(path).all():
                    raise ValueError('invalid junction path')
                if np.linalg.norm(path[0]-np.array(v['initial_xyz_m'][:2]))>1e-6:
                    raise ValueError('junction path must preserve initial actor position')
                lengths=np.linalg.norm(np.diff(path,axis=0),axis=1)
                if np.any(lengths<1e-7): raise ValueError('junction path has repeated samples')
                spec={**spec,'_path':path,'_arc':np.r_[0,np.cumsum(lengths)]}
                if 'path_xyz_m' in spec:
                    xyz=np.asarray(spec['path_xyz_m'],float)
                    if (xyz.shape!=(len(path),3) or not np.isfinite(xyz).all()
                            or not np.allclose(xyz[:,:2],path,atol=1e-8,rtol=0)
                            or abs(xyz[0,2]-v['initial_xyz_m'][2])>1e-6):
                        raise ValueError('junction XYZ path must match XY path and initial actor height')
                    spec['_path_xyz']=xyz
                if spec.get('motion_model')==SMOOTH_MODEL:
                    spec['_smooth_path']=SmoothPath(spec.get('_path_xyz',path),v['initial_heading_xy'])
            self.multi_specs[i]=spec
        if self.config.background_traffic_version>=6:
            from closed_loop.actors.pedestrian_motion import prepare_walking_spec
            for i,spec in self.multi_specs.items():prepare_walking_spec(self,i,spec,initial=True)
        self._scene_id=hashlib.sha256((self._scene_id+json.dumps(self.composition,sort_keys=True)).encode()).hexdigest()
        self.actor_injection={'injected':False,'multi_actor':True,'actor_ids':[s['actor_id'] for s in specs]}
        self._reset_multi()

    def _reset_multi(self):
        if not hasattr(self,'_initial_multi_specs'):
            self._initial_multi_specs=copy.deepcopy(self.multi_specs)
            self._initial_multi_roster=copy.deepcopy(self._roster)
        self.multi_specs=copy.deepcopy(self._initial_multi_specs)
        self._roster=copy.deepcopy(self._initial_multi_roster)
        self._director_update_ids=set()
        self.multi_states={i:dict(distance=0.,lateral=float(self._roster[i]['offset']),lateral_speed=0.) for i in self.multi_specs}
        for i,state in self.multi_states.items():
            if self.multi_specs[i].get('native_policy'):
                from closed_loop.compatibility.native_control import initial_state
                state.update(native=initial_state(self._roster[i]))
            if self.multi_specs[i]['mode']=='route_lateral' and self.multi_specs[i].get('motion_model') in {'continuous_v2',SMOOTH_MODEL}:
                state.update(position_xy=list(self._roster[i]['initial_xyz_m'][:2]),
                    heading_xy=list(self._roster[i]['initial_heading_xy']),steering_rad=0.)
        self.multi_commands={i:dict(acceleration_mps2=0.,lateral_speed_mps=0.) for i in self.multi_specs}
        self.native_commands={i:dict(steer=0.,throttle=0.,brake=0.)
            for i,spec in self.multi_specs.items() if spec.get('native_policy')}
        from closed_loop.compatibility.native_control import NativeTickClock
        self.native_clocks={i:NativeTickClock(spec['native_policy'])
            for i,spec in self.multi_specs.items() if spec.get('native_policy')}
        self.multi_envelope=None

    def reset(self,*,seed=None):
        self._reset_multi()
        result=super().reset(seed=seed)
        return result

    def normalize_actor_action(self,action):
        if not isinstance(action,dict) or action.get('schema_version')!='actor.actions.v1':
            raise ValueError('composition requires one actor.actions.v1 envelope every step')
        if action.get('director_update'):
            self.apply_director_update(action['director_update'])
        expected={v['actor_id'] for v in self.multi_specs.values()}
        commands=action.get('actions',[])
        if len(commands)!=len(expected) or {c.get('actor_id') for c in commands}!=expected:
            raise ValueError('composition action must cover each bound actor exactly once')
        checked={}
        for command in commands:
            i=next(i for i,s in self.multi_specs.items() if s['actor_id']==command['actor_id'])
            if self.multi_specs[i].get('native_policy'):
                from closed_loop.compatibility.native_control import validate_control
                if set(command)!={'actor_id','native_control'}:
                    raise ValueError('native Actor requires exact pedal/steering control')
                if action.get('observation_id')!=self.observation_id:
                    raise ValueError('native Actor observation mismatch')
                self.native_commands[i]=validate_control(command['native_control'])
                checked[i]=dict(acceleration_mps2=0.,lateral_speed_mps=0.)
                continue
            if set(command)!={'actor_id','acceleration_mps2','lateral_speed_mps'}:
                raise ValueError('unexpected composition control fields')
            i=next(i for i,s in self.multi_specs.items() if s['actor_id']==command['actor_id'])
            accel_bounds=self.multi_specs[i].get('acceleration_limits_mps2',[-6.,3.])
            bounds={'acceleration_mps2':accel_bounds,'lateral_speed_mps':(0.,0.) if self.multi_specs[i]['mode']=='path' else (-1.2,1.2)}
            for field,(low,high) in bounds.items():
                value=command[field]
                if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or not low<=value<=high:
                    raise ValueError('composition control exceeds actor limits')
            single={**{k:v for k,v in action.items() if k not in {'actions','director_update'}},
                'schema_version':'driving.action.v1',**{k:v for k,v in command.items() if k!='actor_id'}}
            checked[i]=normalize_agent_action(single,expected_observation_id=self.observation_id,
                control_period_s=self.config.dt_s,max_accel_mps2=accel_bounds[1],max_brake_mps2=-accel_bounds[0],
                max_lateral_speed_mps=0. if self.multi_specs[i]['mode']=='path' else 1.2,require_envelope=True)
        self.multi_commands=checked; self.multi_envelope=copy.deepcopy(action)
        # The base integrator's singleton branch stays inactive. Our advance
        # hook integrates every controlled actor in the same physics substep.
        return None

    def apply_director_update(self,update):
        """Apply a logged live mission/path revision without resetting any body.

        Included in the action envelope so ordinary frozen replay and rendering
        reproduce exactly the same takeover boundary. IDs make the live preview
        application and the subsequent step application one operation.
        """
        from closed_loop.director.live_director import apply_update
        apply_update(self,update)

    def _npc_accelerations(self,actor_action=None):
        result=super()._npc_accelerations(None)
        for i,command in self.multi_commands.items():result[i]=command['acceleration_mps2']
        if self.config.background_traffic_version >= 5:
            from closed_loop.simulation.traffic_occupancy import apply_traffic_occupancy
            result=apply_traffic_occupancy(self,result)
        return result

    def _advance_npcs(self,accelerations,dt):
        before=self.npc_s.copy()
        super()._advance_npcs(accelerations,dt)
        for i,state in self.multi_states.items():
            if self.multi_specs[i].get('native_policy'):
                previous=state['native'];current=self.native_clocks[i].advance(
                    previous,self.native_commands[i],dt)
                distance=math.hypot(current['x']-previous['x'],current['y']-previous['y'])
                state.update(native=current,distance=state['distance']+distance,lateral_speed=0.)
                self.npc_s[i]=before[i]+self._roster[i]['direction']*distance
                self.npc_speed[i]=math.hypot(current['vx'],current['vy'])
                continue
            distance=self._roster[i]['direction']*(self.npc_s[i]-before[i])
            state['distance']+=distance
            if self.multi_specs[i]['mode']=='path':continue
            if self.multi_specs[i].get('motion_model')==SMOOTH_MODEL:
                progress=advance_lane(state,self._roster[i],self.multi_commands[i],float(self.npc_speed[i]),
                    distance,dt,self.route,self.route_s,float(before[i]),
                    float(self.multi_specs[i].get('target_lateral_m',0.)))
                self.npc_s[i]=before[i]+progress
                continue
            if self.multi_specs[i].get('motion_model')=='continuous_v2':
                # Integrate an actual forward-moving body. A short ego route
                # must never pin an actor beyond its endpoint; zero speed must
                # not reset yaw to the recorded pose. Preserve old replay math
                # unless the composition explicitly opts into this model.
                v=self._roster[i]
                _,t0=route_pose(self.route,self.route_s,float(v['s0']))
                _,t=route_pose(self.route,self.route_s,float(self.npc_s[i]))
                angle=math.atan2(t[1],t[0])-math.atan2(t0[1],t0[0])
                initial=np.array(v['initial_heading_xy']);c,s=math.cos(angle),math.sin(angle)
                forward=np.array([c*initial[0]-s*initial[1],s*initial[0]+c*initial[1]])
                normal=np.array([-t[1],t[0]])
                desired=float(np.clip(self.multi_commands[i]['lateral_speed_mps'],-.3*self.npc_speed[i],.3*self.npc_speed[i]))
                low,high=sorted((v['offset'],float(self.multi_specs[i].get('target_lateral_m',0.))))
                desired=float(np.clip(desired,(low-state['lateral'])/dt,(high-state['lateral'])/dt))
                velocity=self.npc_speed[i]*forward+desired*normal
                previous=np.array(state['heading_xy']);yaw=math.atan2(previous[1],previous[0])
                if distance>1e-9 and np.linalg.norm(velocity)>1e-8:
                    target=math.atan2(velocity[1],velocity[0]);delta=math.atan2(math.sin(target-yaw),math.cos(target-yaw))
                    delta=float(np.clip(delta,-distance/4.5,distance/4.5))
                    mid=yaw+delta/2;move=distance*np.array([math.cos(mid),math.sin(mid)])
                    state['position_xy']=(np.array(state['position_xy'])+move).tolist()
                    state['heading_xy']=[math.cos(yaw+delta),math.sin(yaw+delta)]
                    lateral_delta=float((move-distance*forward)@normal)
                    state['lateral']+=lateral_delta;state['lateral_speed']=lateral_delta/dt
                else:state['lateral_speed']=0.
                continue
            desired=float(np.clip(self.multi_commands[i]['lateral_speed_mps'],-.3*self.npc_speed[i],.3*self.npc_speed[i]))
            state['lateral_speed']+=float(np.clip(desired-state['lateral_speed'],-2.*dt,2.*dt))
            initial=self._roster[i]['offset'];target=float(self.multi_specs[i].get('target_lateral_m',0.))
            low,high=min(initial,target),max(initial,target)
            state['lateral']=float(np.clip(state['lateral']+state['lateral_speed']*dt,low,high))
            if (state['lateral']<=low and state['lateral_speed']<0) or (state['lateral']>=high and state['lateral_speed']>0):
                state['lateral_speed']=0.

    def _npc_poses(self):
        positions,headings=super()._npc_poses()
        for i,state in getattr(self,'multi_states',{}).items():
            v=self._roster[i];spec=self.multi_specs[i]
            if spec.get('native_policy'):
                native=state['native']
                positions[i]=[native['x'],-native['y']]
                headings[i]=[math.cos(native['yaw']),-math.sin(native['yaw'])]
                continue
            if spec.get('motion_model') in {'continuous_v2',SMOOTH_MODEL} and spec['mode']=='route_lateral':
                positions[i]=state['position_xy'];headings[i]=state['heading_xy'];continue
            if (not spec.get('_live_path') and state['distance']<1e-9
                    and abs(state['lateral']-v['offset'])<1e-9):continue
            if spec['mode']=='path':
                if '_smooth_path' in spec:
                    if state['distance']>spec['_smooth_path'].length:
                        raise ValueError('junction actor exhausted its stored path')
                    point,heading=spec['_smooth_path'].pose(state['distance'])
                    positions[i]=point[:2];headings[i]=heading
                    continue
                arc=spec['_arc'];path=spec['_path'];distance=state['distance']
                if distance>arc[-1]:raise ValueError('junction actor exhausted its stored path')
                positions[i]=[np.interp(distance,arc,path[:,j]) for j in (0,1)]
                j=min(len(path)-2,max(0,np.searchsorted(arc,distance,side='right')-1))
                tangent=path[j+1]-path[j];headings[i]=tangent/np.linalg.norm(tangent)
            else:
                # Recorded navigation begins at ego, but rear participants
                # already move at negative route stations. Clamping these to
                # zero freezes the rear car until it reaches ego's start.
                def extended_pose(station):
                    p, tangent = route_pose(self.route, self.route_s, station)
                    if station < 0.:
                        p = p + station * tangent
                    return p, tangent
                p,tangent=extended_pose(float(self.npc_s[i]))
                p0,t0=extended_pose(float(v['s0']))
                normal=np.array([-tangent[1],tangent[0]])
                positions[i]=np.array(v['initial_xyz_m'][:2])+(p-p0)+(state['lateral']-v['offset'])*normal
                velocity=self.npc_speed[i]*tangent+state['lateral_speed']*normal
                if np.linalg.norm(velocity)>1e-8:headings[i]=velocity/np.linalg.norm(velocity)
        return positions,headings

    def _actor_control_info(self):
        return {'enabled':True,'multi_actor':True,'actors':[
            {'actor_id':self._roster[i]['id'],'speed_mps':float(self.npc_speed[i]),
             'speed_ceiling_mps':float(self.multi_specs[i].get('speed_ceiling_mps',
                 max(14.,self._roster[i]['speed'],self._roster[i]['desired_speed']))),
             'lateral_m':s['lateral'],'distance_m':s['distance'],'lateral_speed_mps':s['lateral_speed']}
            for i,s in getattr(self,'multi_states',{}).items()]}

    def _record(self,action):
        self.last_actor_action=copy.deepcopy(self.multi_envelope)
        super()._record(action)
        native={self.multi_specs[i]['actor_id']:copy.deepcopy(s['native'])
            for i,s in self.multi_states.items() if 'native' in s}
        if native:self.records[-1]['native_actor_states']=native
        if self.config.background_traffic_version >= 5:
            self.records[-1]['traffic_interactions']=copy.deepcopy(getattr(self,'_traffic_interactions',[]))

    def _detect_contact(self,old_ego,old_heading,old_npc,old_heads,dt):
        InteractiveEgoEnv._detect_contact(self,old_ego,old_heading,old_npc,old_heads,dt)
        if self.terminated:return
        from closed_loop.simulation.global_base_pipeline import _obb_overlap
        positions,heads=self._npc_poses()
        for i in self.multi_specs:
            own=self._roster[i]['appearance']
            for j,v in enumerate(self._roster):
                if i==j:continue
                other=v['appearance']
                for alpha in (.25,.5,.75,1.):
                    p=old_npc[i]*(1-alpha)+positions[i]*alpha;q=old_npc[j]*(1-alpha)+positions[j]*alpha
                    if np.linalg.norm(p-q)>15:continue
                    hi=old_heads[i]*(1-alpha)+heads[i]*alpha;hj=old_heads[j]*(1-alpha)+heads[j]*alpha
                    if _obb_overlap(p,hi,own['length_m'],own['width_m'],q,hj,other['length_m'],other['width_m']):
                        self.collisions.append({'actor_id':self._roster[i]['id'],'other_actor_id':v['id'],
                            'time_s':self.time_s-dt+alpha*dt,'kind':'controlled_actor_contact'})
                        if (not self.config.benchmark_continue_after_collision
                                and not self.config.benchmark_ego_collision_only):
                            self.terminated=True
                        return

    def actor_control_snapshot(self,i,*,occupancy=None):
        """The executable contract, shared by actors and prospective takeovers."""
        positions,headings=self._npc_poses()
        f=self.ego_heading;left=np.array([-f[1],f[0]])
        walking=occupancy
        if walking is None and self.config.background_traffic_version>=7:
            from closed_loop.simulation.traffic_occupancy import TrafficOccupancy
            walking=TrafficOccupancy(self,self._submitted_accelerations())
        spec=self.multi_specs[i];state=self.multi_states[i]
        d=positions[i]-self.ego_position
        lateral_target=float(spec.get('target_lateral_m',0.))
        return {'enabled':True,'actor_id':spec['actor_id'],'primitive':spec['event'],
                'participant_category':self._roster[i].get('source_category',self._roster[i]['category']),
                'path_mode':spec['mode'],'path_note':spec.get('path_note'),
                **({'motion_model':SMOOTH_MODEL,
                    'execution_note':'Continuous vehicle motion; lateral speed is an intent, limited by 0.3 times longitudinal speed; '
                        'actual lateral displacement also depends on steering and body length. '
                        'Plan lane arrival and heading recovery while moving; stopped bodies keep their heading.',
                    **({'steering_angle_rad':state['steering_rad']} if spec['mode']=='route_lateral' else {})}
                   if spec.get('motion_model')==SMOOTH_MODEL else {}),
                **({'path_remaining_m':float((spec['_smooth_path'].length if '_smooth_path' in spec
                    else spec['_arc'][-1])-state['distance'])}
                   if spec['mode']=='path' and not spec.get('native_policy') else {}),
                **({'native_policy':{k:v for k,v in spec['native_policy'].items() if k not in {'model'}},
                    'execution_note':'Original steer/throttle/brake and calibrated 20Hz dynamics; path is reference navigation, not a position constraint.'}
                    if spec.get('native_policy') else {}),
                **({'pedestrian_interaction':walking.pedestrian_interaction(i),
                    'walking_route':walking.walking_route_context(i)}
                   if walking is not None and walking.pedestrian(i) else {}),
                'speed_mps':float(self.npc_speed[i]),'lateral_m':state['lateral'],
                'ego_speed_mps':float(self.ego_speed),
                'front_distance_m':float(d@f)-2.3,'left_m':float(d@left),
                'target':spec['instruction'],'lateral_bounds_m':[
                    min(self._roster[i]['offset'],lateral_target),
                    max(self._roster[i]['offset'],lateral_target)],
                **({'traffic_execution':{
                    'semantics':('Walking footprint/arrival-order occupancy may reduce acceleration; '
                        'pedestrian-first pressure on ego is allowed.' if walking is not None and walking.pedestrian(i)
                        else 'Non-ego body occupancy may reduce acceleration; ego interaction remains your responsibility.'),
                    'last_adjustments':[copy.deepcopy(x) for x in getattr(self,'_traffic_interactions',[])
                                        if x['actor_id']==spec['actor_id']]}}
                   if self.config.background_traffic_version >= 5 else {}),
                'limits':{'acceleration_mps2':list(spec.get('acceleration_limits_mps2',[-6.,3.])),
                    'lateral_speed_mps':[-1.2,1.2] if spec['mode']=='route_lateral' else [0.,0.],
                    'speed_mps':[0.,float(spec.get('speed_ceiling_mps',
                        max(14.,self._roster[i]['speed'],self._roster[i]['desired_speed'])))]},
                'nearby_actors':[{'actor_id':v['id'],'position_relative_xy_m':(positions[j]-positions[i]).tolist(),
                    'speed_mps':float(self.npc_speed[j]),'dimensions_m':[v['appearance'][k] for k in ('length_m','width_m')]}
                    for j,v in enumerate(self._roster) if j!=i and np.linalg.norm(positions[j]-positions[i])<45.]}

    def _submitted_accelerations(self):
        accelerations=np.zeros(len(self._roster))
        for i,command in self.multi_commands.items():accelerations[i]=command['acceleration_mps2']
        return accelerations

    def composed_actor_observation(self,public):
        result=copy.deepcopy(public);occupancy=None
        if self.config.background_traffic_version>=7:
            from closed_loop.simulation.traffic_occupancy import TrafficOccupancy
            occupancy=TrafficOccupancy(self,self._submitted_accelerations())
        result['actor_controls']=[self.actor_control_snapshot(i,occupancy=occupancy) for i in self.multi_specs]
        return result

    def world_state(self,camera):
        state=super().world_state(camera);_,heads=self._npc_poses()
        for i in self.multi_specs:
            v=self._roster[i];yaw=np.arctan2(heads[i,1],heads[i,0])-np.arctan2(v['initial_heading_xy'][1],v['initial_heading_xy'][0])
            spec=self.multi_specs[i]
            if spec.get('native_policy'):
                state['actors'][i]['orientation_xyzw']=copy.deepcopy(self.multi_states[i]['native']['orientation_xyzw'])
                state['actors'][i]['dimensions_m']=copy.deepcopy(self.multi_states[i]['native']['dimensions_lwh_m'])
                state['actors'][i]['position_xyz_m'][2]=self._actor_height(i,
                    state['actors'][i]['position_xy_m'],v['initial_xyz_m'])
                continue
            state['actors'][i]['orientation_xyzw']=(Rotation.from_euler('z',yaw)*Rotation.from_quat(v['initial_orientation_xyzw'])).as_quat().tolist()
            if spec.get('_height_anchor') is not None:
                state['actors'][i]['position_xyz_m'][2]=self._actor_height(
                    i,state['actors'][i]['position_xy_m'],spec['_height_anchor'])
            elif '_path_xyz' in spec and not (self.config.road_height_version
                    and np.ptp(spec['_path_xyz'][:,2]) < 1e-6):
                state['actors'][i]['position_xyz_m'][2]=(float(spec['_smooth_path'].pose(self.multi_states[i]['distance'])[0][2])
                    if '_smooth_path' in spec else float(np.interp(
                        self.multi_states[i]['distance'],spec['_arc'],spec['_path_xyz'][:,2])))
        state['actor_composition']={'case_type':self.composition['case_type'],'actor_ids':[s['actor_id'] for s in self.multi_specs.values()]}
        return state
