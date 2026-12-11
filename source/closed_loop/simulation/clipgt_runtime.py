"""Recorded ClipGT initialization with causal ego control and basic NPC following."""
from __future__ import annotations
import copy
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq
from scipy.spatial.transform import Rotation

from closed_loop.simulation.interactive_env import InteractiveEgoEnv
from closed_loop.scenes.initial_scene_pool import PoseSeries
from closed_loop.simulation.global_base_pipeline import route_pose


class ClipGTDrivingEnv(InteractiveEgoEnv):
    def _load_scene(self):
        self.actor_plan=None;self.actor_index=None;self._actor_raw=None
        bundle_file=Path(self.config.initial_bundle_path).resolve()
        self.bundle = json.loads(bundle_file.read_text())
        for field in ('state_path','navigation_path','map_geometry_path','map_tables_dir','source_scene_state_path',
                      'source_visibility_path'):
            if self.bundle.get(field) and not Path(self.bundle[field]).is_absolute():
                self.bundle[field]=str((bundle_file.parent/self.bundle[field]).resolve())
        if self.bundle.get('image') and not Path(self.bundle['image']['path']).is_absolute():
            self.bundle['image']['path']=str((bundle_file.parent/self.bundle['image']['path']).resolve())
        if hashlib.sha256(Path(self.bundle['state_path']).read_bytes()).hexdigest()!=self.bundle['state_sha256']:
            raise ValueError('ClipGT state hash mismatch')
        self.initial = json.loads(Path(self.bundle['state_path']).read_text())
        if not self.bundle['image'] or self.bundle['image']['timestamp_us'] != self.bundle['source_timestamp_us']:
            raise ValueError('ClipGT runtime requires timestamp-matched initial RGB')
        if self.config.start_s_m != 0:
            raise ValueError('recorded bundle fixes initial ego position; use start_s_m=0')
        self._source_initial_speed=float(self.initial['ego']['speed_mps'])
        if self.config.initial_speed_mps is not None:
            # A counterfactual motion initialization keeps RGB and all poses intact.
            speed=float(self.config.initial_speed_mps)
            direction=Rotation.from_quat(self.initial['ego']['orientation_xyzw']).apply([1,0,0])
            direction=direction/np.linalg.norm(direction[:2])
            self.initial['ego'].update(speed_mps=speed,velocity_world_mps=(speed*direction).tolist())
        xyz = np.array(self.initial['ego']['position_xyz_m'])
        self.is_nuscenes=self.bundle.get('dataset')=='nuscenes'
        self.is_waymo=self.bundle.get('dataset')=='waymo'
        self.is_pav=self.bundle.get('dataset')=='pav'
        self.is_calibrated=self.is_nuscenes or self.is_waymo or self.is_pav
        if self.is_calibrated:
            for field in ['navigation','map_geometry']:
                if hashlib.sha256(Path(self.bundle[field+'_path']).read_bytes()).hexdigest()!=self.bundle[field+'_sha256']:
                    raise ValueError(f'nuScenes {field} hash mismatch')
            route=np.array(json.loads(Path(self.bundle['navigation_path']).read_text())['positions_xyz_m'])
        else:
            tables = Path(self.bundle['map_tables_dir'])
            rows = pq.read_table(tables/'egomotion_estimate.parquet').to_pylist()
            series = PoseSeries(rows, 'egomotion_estimate', 'location')
            anchor = self.bundle['source_timestamp_us']
            future = series.positions[series.times > anchor]
            # Recorded path is geometric navigation only; timestamps and speeds
            # are never used as the ego control policy.
            route = np.vstack((xyz, future))
        keep = np.r_[True, np.linalg.norm(np.diff(route[:, :2], axis=0), axis=1) > .02]
        route = route[keep]
        if len(route) < 2: raise ValueError('initial bundle has no usable navigation path')
        self.route = route[:, :2]
        self.route_s = np.r_[0., np.cumsum(np.linalg.norm(np.diff(self.route, axis=0), axis=1))]
        self.route_z = route[:, 2]
        self._initial_speed = self.initial['ego']['speed_mps']
        if self._initial_speed > self.config.max_speed_mps:
            raise ValueError('max_speed_mps must include recorded initial ego speed')
        self._initial_lateral = 0.
        self._roster = []
        self._vru_indices = []
        from closed_loop.actors.vru_control import is_vru
        forward = Rotation.from_quat(self.initial['ego']['orientation_xyzw']).apply([1,0,0])[:2]
        forward /= np.linalg.norm(forward)
        left = np.array([-forward[1], forward[0]])
        lane_sections=self.initial.get('features',{}).get('nearby_lane_sections',[])
        lane_extent=max((abs(float(x['offset_left_m']))+float(x.get('width_m',3.5))/2
                         for x in lane_sections),default=3.5)
        # Include one opposing-flow lane beyond the known same-direction lanes.
        # A slow car inside this road corridor is queued traffic, not a parked
        # obstacle. Let it resume ordinary flow when its leader moves.
        waymo_road_half_width=lane_extent+3.5
        for a in self.initial['actors']:
            rotation = Rotation.from_quat(a['orientation_xyzw'])
            heading = rotation.apply([1,0,0])[:2]; heading /= np.linalg.norm(heading)
            relative = np.array(a['position_xyz_m'])[:2] - xyz[:2]
            x, y = float(relative@forward), float(relative@left)
            direction = 1 if heading@forward >= 0 else -1
            length,width,height = a['dimensions_lwh_m']
            speed = a['speed_mps']
            vru = self.is_calibrated and is_vru(a.get('source_category', a['category']))
            velocity = np.asarray(a.get('velocity_world_mps', [0., 0., 0.]), float)[:2]
            if vru:
                speed = float(np.linalg.norm(velocity))
                self._vru_indices.append(len(self._roster))
            parked=speed<.05 if vru else speed<1.
            desired_speed=speed
            if self.is_waymo and not vru and self.config.background_traffic_version >= 2:
                parked=bool(speed<1. and abs(y)>waymo_road_half_width)
                if self.config.background_traffic_version >= 3 and speed<.05:
                    # Zero-speed source vehicles must not be automatically
                    # started by the broad road-corridor free-flow policy.
                    # Explicit Actor commands can still accelerate these cars.
                    parked=True
                if not parked:desired_speed=max(speed,3.8)
            self._roster.append({'id':a['actor_id'], 'lane':f'{direction}:{round(y/3.)}',
                'direction':direction,'s0':x,'offset':y,'speed':speed,'desired_speed':desired_speed,
                'accel_limit_mps2':1.2,'parked':parked,'category':a['category'],
                'velocity_world_mps':velocity.tolist(), 'vru_controlled':a['actor_id'] in self.config.vru_actor_ids,
                'source_category':a.get('source_category',a['category']),
                'initial_xyz_m':a['position_xyz_m'],'initial_orientation_xyzw':a['orientation_xyzw'],
                'initial_heading_xy':heading.tolist(),
                    'appearance':{'class':'sedan','length_m':length,'width_m':width,'height_m':height,
                    'body_color':[100,130,160],'glass_color':[48,68,82],'wheel_color':[24,25,28],
                    'parked':parked if self.config.background_traffic_version >= 2 else speed<1.,
                    'actor_id':a['actor_id']}})
        known_vrus={self._roster[i]['id'] for i in self._vru_indices}
        if set(self.config.vru_actor_ids)-known_vrus:
            raise ValueError('vru_actor_ids must refer to existing nuScenes pedestrians/bicycles')
        # Preserve legacy scene identities when no VRU control is requested.
        for v in self._roster:
            if not self.config.vru_actor_ids:
                v.pop('velocity_world_mps');v.pop('vru_controlled')
        self._background_traffic = None
        if self.is_waymo and self.config.background_traffic_version >= 4:
            from closed_loop.simulation.background_traffic import BackgroundTraffic, LaneNetwork
            self._background_traffic = BackgroundTraffic(self._roster,LaneNetwork.from_bundle(self.bundle))
        if self.config.actor_control_enabled:
            from closed_loop.actors.actor_control import ensure_control_actor
            ensure_control_actor(self)
        if self.is_waymo:
            from closed_loop.rendering.actor_conditioning import annotate_roster
            initial_ids = {a['actor_id'] for a in self.initial['actors']}
            for vehicle in self._roster:
                if vehicle['id'] not in initial_ids and vehicle.get('injected'):
                    appearance = vehicle['appearance']
                    self.initial['actors'].append({'actor_id':vehicle['id'], 'origin':'synthetic',
                        'initially_present_in_source':False, 'source_category':vehicle['source_category'],
                        'category':vehicle['category'], 'position_xyz_m':vehicle['initial_xyz_m'],
                        'orientation_xyzw':vehicle['initial_orientation_xyzw'],
                        'dimensions_lwh_m':[appearance['length_m'],appearance['width_m'],appearance['height_m']]})
            selected = set(self.config.vru_actor_ids)
            selected.update(a['actor_id'] for a in self.initial['actors'] if a.get('director_participant'))
            if self.config.actor_control_actor_id:
                selected.add(self.config.actor_control_actor_id)
            if self.config.composed_actor_plan_path:
                selected.update(a['actor_id'] for a in json.loads(
                    Path(self.config.composed_actor_plan_path).read_text())['actors'])
            if self.config.actor_intervention_plan_path:
                selected.add(json.loads(Path(self.config.actor_intervention_plan_path).read_text())['actor_id'])
            selected.update(v['id'] for v in self._roster if v.get('controlled_actor'))
            visibility_path = self.bundle.get('source_visibility_path')
            if visibility_path:
                # A distributed case can carry the archived detector output.
                # Only RGB annotations come from it; poses and motion still use state.json.
                payload = Path(visibility_path).read_bytes()
                if hashlib.sha256(payload).hexdigest() != self.bundle.get('source_visibility_sha256'):
                    raise ValueError('source visibility hash mismatch')
                annotations = json.loads(payload)
                if annotations.keys() != {a['actor_id'] for a in self.initial['actors']}:
                    raise ValueError('source visibility must match the initial state actor IDs')
                for actor in self.initial['actors']:
                    actor['initial_visibility'] = annotations[actor['actor_id']]
            annotate_roster(self.initial, selected, [] if visibility_path else [
                {'actor_id':a['actor_id'], 'initially_visible':a.get('initial_visibility', {}).get('rgb_confirmed')}
                for a in self.initial['actors']])
            if visibility_path:
                for actor in self.initial['actors']:
                    annotation = actor['initial_visibility']
                    if annotation.get('evidence') == 'local_vehicle_detection_matched_to_calibrated_source_box':
                        if not actor['director_participant']:
                            actor['conditioning_reason'] = ('source_vehicle_matched_in_initial_rgb'
                                if annotation.get('rgb_confirmed') else 'source_vehicle_visibility_unconfirmed')
            if (not visibility_path and not self.initial['actor_conditioning'].get('source_vehicle_visibility')
                    and self.initial.get('camera', {}).get('intrinsics')):
                from closed_loop.rendering.vehicle_visual_validation import confirm_source_visibility
                pixels = cv2.imread(self.bundle['image']['path'])
                if pixels is None: raise ValueError('could not read initial RGB for actor visibility checks')
                confirm_source_visibility(self.initial, cv2.cvtColor(pixels, cv2.COLOR_BGR2RGB))
            by_id = {a['actor_id']: a for a in self.initial['actors']}
            for vehicle in self._roster:
                vehicle['conditioning'] = {key: copy.deepcopy(value) for key, value in
                    by_id.get(vehicle['id'], {}).items() if key in {
                        'origin', 'initially_present_in_source', 'initial_visibility',
                        'director_participant', 'entry_authorized', 'conditioning_eligible',
                        'conditioning_reason', 'visibility_entry'}}
        self._render_meta = {'lane_count':self.initial['features']['same_direction_lane_count'],
                             'one_way':True,'road_profile':{},'ego_lane_id':self.initial['features']['ego_lane_id']}
        self.roads = []
        self._road_height = None
        if self.is_calibrated:
            geometry=json.loads(Path(self.bundle['map_geometry_path']).read_text())['geometry']
            if self.config.road_height_version:
                from closed_loop.simulation.road_height import RoadHeight
                self._road_height = RoadHeight(geometry)
            self.roads=[{'id':str(i),'xy':np.array(g['xy_m']),'width':.15,'tags':{'role':g['role']}} for i,g in enumerate(geometry)]
            self._camera_metadata={'front_wide':dict(copy.deepcopy(self.initial['camera']),
                view='front_wide',encoding='jpeg_base64',color_space='RGB after decoding',renderer='recorded_nuscenes_calibration')}
            if self.is_waymo:
                self._camera_metadata['front_wide']['renderer']='recorded_waymo_rectified_calibration'
        else:
            for row in pq.read_table(tables/'lane.parquet').to_pylist():
                for name in ('left_rail','right_rail'):
                    p = np.array([[v['x'],v['y']] for v in row['lane'][name]])
                    if len(p)>1:self.roads.append({'id':str(row['key']['map_id']), 'xy':p,'width':.15,'tags':{}})
            sensor=self.initial['camera'];props=sensor['properties']
            self._camera_metadata={'front_wide':{'view':'front_wide','encoding':'jpeg_base64',
                'color_space':'RGB after decoding','width_px':int(props['width']),'height_px':int(props['height']),
                'model':'ftheta','clipgt_sensor':copy.deepcopy(sensor),'renderer':'recorded_clipgt_calibration'}}
        self._background_walking_paths={}
        if self.config.background_traffic_version>=6:
            from closed_loop.actors.pedestrian_motion import walking_path,vehicle_obstacles
            from closed_loop.simulation.motion_smoothing import SmoothPath
            for i in self._vru_indices:
                v=self._roster[i]
                if not v['source_category'].startswith('human.pedestrian') or v['speed']<.05:continue
                velocity=np.asarray(self.initial['actors'][i].get('velocity_world_mps',[0.,0.]),float)[:2]
                heading=velocity/np.linalg.norm(velocity) if np.linalg.norm(velocity)>1e-8 else v['initial_heading_xy']
                length=max(40.,v['speed']*self.config.duration_s+10.)
                points=np.array([np.asarray(v['initial_xyz_m'][:2])+d*heading for d in (0.,length/2,length)])
                a=v['appearance'];planned=walking_path(points,heading,[a['length_m'],a['width_m']],
                    vehicle_obstacles(self,i,initial=True))
                if not np.array_equal(planned,points):self._background_walking_paths[i]=SmoothPath(planned,heading)
        identity=hashlib.sha256()
        identity.update(Path(self.bundle['state_path']).read_bytes());identity.update(self.route.tobytes())
        identity_roster=self._roster
        if not self.config.scene_identity_version:
            # Early saved cases predate visibility annotations in scene hashes.
            # Their dynamics are identical; select only by an exact saved hash.
            identity_roster=[{k:v for k,v in row.items() if k!='conditioning'} for row in self._roster]
        identity.update(json.dumps(identity_roster,sort_keys=True).encode())
        if self.config.background_traffic_version>=6:
            identity.update(b'pedestrian_body_avoidance_v6')
        if self.config.road_height_version:
            identity.update(f'road_height_v{self.config.road_height_version}'.encode())
        if self.config.initial_speed_mps is not None:
            identity.update(json.dumps({'initial_speed_mps':float(self.config.initial_speed_mps)},sort_keys=True).encode())
        if self.config.actor_intervention_plan_path:
            self._actor_raw=json.loads(Path(self.config.actor_intervention_plan_path).read_text())
            identity.update(json.dumps(self._actor_raw,sort_keys=True).encode())
        self._scene_id=identity.hexdigest()

    def reset(self, *, seed=None):
        self._vru_positions={i:np.array(v['initial_xyz_m'][:2],float)
                             for i,v in enumerate(self._roster) if i in self._vru_indices}
        self._vru_directions={}
        self._vru_decisions={}
        for i in self._vru_indices:
            a=self.initial['actors'][i]
            velocity=np.array(a.get('velocity_world_mps',[0.,0.,0.]),float)[:2]
            speed=float(np.linalg.norm(velocity))
            self._vru_directions[i]=(velocity/speed if speed>1e-8
                                     else np.array(self._roster[i]['initial_heading_xy']))
            if (self.config.actor_control_enabled and self.actor_index==i
                    and self.config.actor_control_primitive=='pedestrian_crossing'):
                self.actor_injection['initial_direction_world_xy']=self._vru_directions[i].tolist()
        super().reset(seed=seed)
        # nuScenes parked annotations can contain small velocity-estimation
        # noise (e.g. 0.1--0.2 m/s). Once classified as parked, they must not
        # drift merely because that residual source velocity is integrated.
        for i, vehicle in enumerate(self._roster):
            if vehicle.get('parked'):
                self.npc_speed[i] = 0.
                self.npc_s[i] = vehicle['s0']
        self.ego_position=np.array(self.initial['ego']['position_xyz_m'][:2])
        h=Rotation.from_quat(self.initial['ego']['orientation_xyzw']).apply([1,0,0])[:2]
        self.ego_heading=h/np.linalg.norm(h)
        if self._actor_raw:
            from closed_loop.director.actor_intervention import compile_plan
            self.actor_plan=None
            self.actor_plan=compile_plan(self._actor_raw,self)
            self.actor_index=next(i for i,v in enumerate(self._roster) if v['id']==self.actor_plan['actor_id'])
        if self.config.actor_control_enabled and self.actor_index is None:
            self.actor_index=next((i for i,v in enumerate(self._roster)
                                   if v.get('controlled_actor')), None)
        if self.actor_index is not None:
            self.actor_lateral=float(self._roster[self.actor_index].get('offset',-3.5))
        self.records=[];self._record(None)
        return self.observe(),self.info()

    def _coordinate_frames(self):
        if self.is_waymo:
            return {'world':self.initial['coordinate_frame'],
                'route':'recorded ego path geometry only, s forward and lateral left',
                'ego':'navigation x forward, y left, meters','camera':'rectified RDF; sensor-to-ego calibration',
                'image':'pixels x right, y down'}
        if self.is_nuscenes:
            return {'world':'nuScenes global metric; orientation xyzw',
                'route':'recorded ego path geometry only, s forward and lateral left',
                'ego':'navigation x forward, y left, meters','camera':'RDF optical axes; sensor-to-ego calibration',
                'image':'pixels x right, y down'}
        return {'world':'original ClipGT world metric FLU; orientation xyzw',
                'route':'recorded ego path geometry only, s forward and lateral left',
                'ego':'navigation x forward, y left, meters','image':'pixels x right, y down'}

    def _npc_accelerations(self, actor_action=None):
        traffic=self._background_traffic
        result=traffic.accelerations(self) if traffic else super()._npc_accelerations(actor_action)
        if not traffic and (self.actor_plan or self.config.actor_control_enabled):
            from closed_loop.simulation.global_base_pipeline import front_vehicle_speed_policy
            positions,headings=self._npc_poses()
            for i,v in enumerate(self._roster):
                if v['parked']:continue
                forward=headings[i];left=np.array([-forward[1],forward[0]])
                leaders=[]
                for j,other in enumerate(self._roster):
                    if i==j:continue
                    delta=positions[j]-positions[i];gap=float(delta@forward)
                    if gap>0 and abs(delta@left)<(v['appearance']['width_m']+other['appearance']['width_m'])/2+.3:
                        leaders.append((gap,float(self.npc_speed[j])))
                delta=self.ego_position-positions[i]
                if delta@forward>0 and abs(delta@left)<(v['appearance']['width_m']+1.9)/2+.3:
                    leaders.append((float(delta@forward),self.ego_speed))
                gap,speed=min(leaders) if leaders else (None,None)
                desired=(self.actor_plan['desired_speed_mps'] if self.actor_plan and i==self.actor_index and self.time_s>=self.actor_plan['start_time_s']
                         else v['desired_speed'])
                policy=front_vehicle_speed_policy(self.npc_speed[i],desired,gap,speed)
                result[i]=np.clip((policy['target_speed_mps']-self.npc_speed[i])*1.5,-6.,v['accel_limit_mps2'])
        for i,v in enumerate(self._roster):
            if v['parked']:result[i]=0
        if self._vru_indices:
            from closed_loop.actors.vru_control import speed_command
            positions,headings=self._npc_poses()
            for i in self._vru_indices:
                result[i]=0.
                if self.config.background_traffic_version>=6:
                    result[i]=float(np.clip((self._roster[i]['desired_speed']-self.npc_speed[i])*2.,-2.,.8))
                if self._roster[i]['id'] not in self.config.vru_actor_ids:
                    continue
                obstacles=[]
                own=self._roster[i]['appearance']
                own_radius=.5*np.hypot(own['length_m'],own['width_m'])
                for j,v in enumerate(self._roster):
                    if j==i:continue
                    a=v['appearance']
                    obstacles.append((v['id'],positions[j],headings[j]*self.npc_speed[j],
                        own_radius+.5*np.hypot(a['length_m'],a['width_m'])+.3))
                obstacles.append(('ego',self.ego_position,self.ego_heading*self.ego_speed,
                                  own_radius+.5*np.hypot(4.6,1.9)+.3))
                result[i],self._vru_decisions[i]=speed_command(positions[i],self._vru_directions[i],
                    self.npc_speed[i],self._roster[i]['desired_speed'],
                    self._roster[i]['source_category'],obstacles)
        if actor_action is not None and self.actor_index is not None:
            result[self.actor_index]=float(actor_action['acceleration_mps2'])
        if self.config.background_traffic_version >= 5 and not hasattr(self,'multi_specs'):
            from closed_loop.simulation.traffic_occupancy import apply_traffic_occupancy
            result=apply_traffic_occupancy(self,result)
        return result

    def _advance_npcs(self, accelerations, dt):
        old_s=self.npc_s.copy()
        super()._advance_npcs(accelerations,dt)
        for i in self._vru_indices:
            distance=self._roster[i]['direction']*(self.npc_s[i]-old_s[i])
            if i in self._background_walking_paths:
                total=self._roster[i]['direction']*(self.npc_s[i]-self._roster[i]['s0'])
                point,heading=self._background_walking_paths[i].pose(total)
                self._vru_positions[i]=point[:2];self._vru_directions[i]=heading
            else:
                self._vru_positions[i]+=self._vru_directions[i]*distance

    def _npc_poses(self):
        headings=np.array([v['initial_heading_xy'] for v in self._roster])
        distances=np.array([v['direction']*(self.npc_s[i]-v['s0']) for i,v in enumerate(self._roster)])
        positions=np.array([v['initial_xyz_m'][:2] for v in self._roster])+distances[:,None]*headings
        if self._background_traffic:
            positions,headings=self._background_traffic.poses(self,positions,headings)
        for i in self._vru_indices:
            positions[i]=self._vru_positions[i]
            if self.time_s>0 and self.npc_speed[i]>1e-8:
                headings[i]=self._vru_directions[i]
        if (self.config.actor_control_enabled and self.actor_index is not None and not self.actor_plan
                and self.actor_index not in self._vru_indices):
            i=self.actor_index
            v=self._roster[i]
            p,tangent=route_pose(self.route,self.route_s,float(self.npc_s[i]))
            p0,t0=route_pose(self.route,self.route_s,float(np.clip(v['s0'],0,self.route_s[-1])))
            normal=np.array([-tangent[1],tangent[0]])
            start=np.array(v['initial_xyz_m'][:2])-p0-v['offset']*np.array([-t0[1],t0[0]])
            residual=float(self.actor_lateral)/v['offset']
            positions[i]=p+float(self.actor_lateral)*normal+residual*start
            velocity=self.npc_speed[i]*tangent+self.actor_lateral_speed*(normal+start/v['offset'])
            if np.linalg.norm(velocity)>1e-8:headings[i]=velocity/np.linalg.norm(velocity)
        from closed_loop.director.actor_intervention import apply_pose
        return apply_pose(self,positions,headings)

    def _actor_height(self, i, xy, anchor=None):
        vehicle = self._roster[i]
        anchor = vehicle['initial_xyz_m'] if anchor is None else anchor
        if self._road_height is None:
            return float(anchor[2])
        return self._road_height.height(xy, anchor, vehicle['appearance']['height_m']/2.)

    def world_state(self,camera):
        positions,headings=self._npc_poses();actors=[]
        for i,v in enumerate(self._roster):
            a=v['appearance']
            actors.append({'actor_id':v['id'],'category':v['category'],
                **copy.deepcopy(v.get('conditioning', {})),
                'source_category':v.get('source_category',v['category']),'position_xy_m':positions[i].tolist(),
                'position_xyz_m':[*positions[i].tolist(),self._actor_height(i, positions[i])],
                'orientation_xyzw':(Rotation.from_euler('z',np.arctan2(headings[i,1],headings[i,0])
                    -np.arctan2(v['initial_heading_xy'][1],v['initial_heading_xy'][0]))
                    *Rotation.from_quat(v['initial_orientation_xyzw'])).as_quat().tolist() if (
                        ((self.actor_plan or self.config.actor_control_enabled) and i==self.actor_index)
                        or (self._background_traffic is not None and i in self._background_traffic.plans
                            and self._background_traffic.plans[i]['path'] is not None and self.time_s>0)
                        or (i in self._vru_indices and self.time_s>0 and self.npc_speed[i]>1e-8))
                    else v['initial_orientation_xyzw'],'heading_xy':headings[i].tolist(),
                'route_s_m':float(self.npc_s[i]),'speed_mps':float(self.npc_speed[i]),'lane':v['lane'],
                'dimensions_m':[a['length_m'],a['width_m'],a['height_m']],'appearance':copy.deepcopy(a)})
        ego=self.ego_state
        if self.time_s==0:
            q=self.initial['ego']['orientation_xyzw'];z=self.initial['ego']['position_xyz_m'][2]
        else:
            # Preserve initial rig roll/pitch instead of jumping to a flat rig
            # at the first physics tick.
            initial_rotation=Rotation.from_quat(self.initial['ego']['orientation_xyzw'])
            initial_heading=initial_rotation.apply([1,0,0])
            yaw_delta=np.arctan2(self.ego_heading[1],self.ego_heading[0])-np.arctan2(initial_heading[1],initial_heading[0])
            q=(Rotation.from_euler('z',yaw_delta)*initial_rotation).as_quat().tolist()
            z=float(np.interp(self.ego_s,self.route_s,self.route_z))
        ego.update(position_xyz_m=[*self.ego_position.tolist(),z],orientation_xyzw=q)
        return {'time_s':self.time_s,'ego':ego,'actors':actors,'camera':camera,
                **({'actor_conditioning':copy.deepcopy(self.initial['actor_conditioning'])}
                   if self.is_waymo else {}),
                **({'initial_scene_edit':copy.deepcopy(self.initial['initial_scene_edit'])}
                   if 'initial_scene_edit' in self.initial else {}),
                'action':copy.deepcopy(self.last_action),'actor_intervention':self._actor_info(),
                'actor_control':self._actor_control_info(), 'vru_control':self._vru_info(),
                'source_timestamp_us':self.bundle['source_timestamp_us']+round(self.time_s*1e6)}

    def _actor_info(self):
        from closed_loop.director.actor_intervention import phase,smooth_progress
        return {'enabled':bool(self.actor_plan),'plan':copy.deepcopy(self.actor_plan),
            'phase':phase(self.actor_plan,self.time_s),
            'progress':smooth_progress(self.actor_plan,self.time_s) if self.actor_plan else 0.}

    def info(self):
        result={**super().info(),'actor_intervention':self._actor_info(),'actor_control':self._actor_control_info(),
                'vru_control':self._vru_info()}
        if self.config.initial_speed_mps is not None:
            result['ego_initial_speed_override']={'source_speed_mps':self._source_initial_speed,
                'effective_speed_mps':self._initial_speed,'initial_rgb_and_poses_preserved':True}
        return result

    def _vru_info(self):
        return {'controller':'current_geometry_yield_v1', 'actors':[
            {'actor_id':self._roster[i]['id'],'source_category':self._roster[i]['source_category'],
             'position_xy_m':self._vru_positions[i].tolist(),'speed_mps':float(self.npc_speed[i]),
             'velocity_world_mps':(self._vru_directions[i]*self.npc_speed[i]).tolist(),
             'decision':copy.deepcopy(self._vru_decisions.get(i))}
            for i in self._vru_indices if self._roster[i]['id'] in self.config.vru_actor_ids]}

    def snapshot(self):
        result=super().snapshot()
        result['vru_positions']={str(i):p.tolist() for i,p in self._vru_positions.items()}
        result['vru_decisions']=copy.deepcopy(self._vru_decisions)
        return result

    def restore(self,snapshot):
        self._vru_positions={int(i):np.array(p,float) for i,p in snapshot['vru_positions'].items()}
        self._vru_decisions={int(i):d for i,d in snapshot['vru_decisions'].items()}
        result=super().restore(snapshot)
        for i,path in self._background_walking_paths.items():
            distance=self._roster[i]['direction']*(self.npc_s[i]-self._roster[i]['s0'])
            self._vru_directions[i]=path.pose(distance)[1]
        return result

    def _actor_control_info(self):
        if not self.config.actor_control_enabled:return {'enabled':False}
        i=self.actor_index;positions,_=self._npc_poses();d=positions[i]-self.ego_position
        return {'enabled':True,'actor_id':self._roster[i]['id'],'spawn':self.actor_injection,
            'difficulty':self.config.actor_control_difficulty,'front_distance_m':float(d@self.ego_heading)-2.3,
            'lateral_m':float(self.actor_lateral),'lateral_speed_mps':self.actor_lateral_speed,
            'speed_mps':float(self.npc_speed[i]),'action':copy.deepcopy(self.last_actor_action)}

    def _detect_contact(self,old_ego,old_heading,old_npc,old_heads,dt):
        super()._detect_contact(old_ego,old_heading,old_npc,old_heads,dt)
        if self.terminated:return
        controlled=[i for i in self._vru_indices if self._roster[i]['id'] in self.config.vru_actor_ids]
        if self.actor_plan or self.config.actor_control_enabled:
            controlled.append(self.actor_index)
        if not controlled:return
        from closed_loop.simulation.global_base_pipeline import _obb_overlap
        positions,headings=self._npc_poses()
        for i in controlled:
            actor=self._roster[i]['appearance']
            for j,v in enumerate(self._roster):
                if i==j:continue
                other=v['appearance']
                for alpha in (.25,.5,.75,1.):
                    a=old_npc[i]*(1-alpha)+positions[i]*alpha
                    b=old_npc[j]*(1-alpha)+positions[j]*alpha
                    if np.linalg.norm(a-b)>15:continue
                    ah=old_heads[i]*(1-alpha)+headings[i]*alpha
                    bh=old_heads[j]*(1-alpha)+headings[j]*alpha
                    if _obb_overlap(a,ah,actor['length_m'],actor['width_m'],b,bh,other['length_m'],other['width_m']):
                        self.collisions.append({'actor_id':self._roster[i]['id'],'other_actor_id':v['id'],
                            'type':'actor_actor','time_s':self.time_s-dt+alpha*dt})
                        if not self.config.benchmark_ego_collision_only:
                            self.terminated=True
                        return

    def _record(self,action):
        super()._record(action)
        if self._background_traffic or self.actor_plan or self.config.actor_control_enabled or self.config.vru_actor_ids:
            positions,headings=self._npc_poses()
            self.records[-1].update(npc_position_xy_m=positions.tolist(),npc_heading_xy=headings.tolist(),
                                   actor_intervention=self._actor_info())
            if self.config.actor_control_enabled:
                self.records[-1]['actor_control']=self._actor_control_info()
            if self.config.vru_actor_ids:
                self.records[-1]['vru_control']=self._vru_info()

    def render(self,view='topdown'):
        if view=='front_wide':
            # Debug bootstrap; generated policy pixels are supplied by the backend.
            return cv2.resize(cv2.imread(self.bundle['image']['path']),(960,540))
        if view!='topdown':raise ValueError('ClipGT supports front_wide and topdown')
        image=np.full((720,720,3),28,np.uint8)
        f=self.ego_heading;left=np.array([-f[1],f[0]])
        def pixels(p):
            delta=np.asarray(p)-self.ego_position
            return np.column_stack((360-delta@left*4,500-delta@f*4)).astype(np.int32)
        for road in self.roads:cv2.polylines(image,[pixels(road['xy'])],False,(100,100,100),1)
        positions,headings=self._npc_poses()
        for i,(p,h,v) in enumerate(zip(positions,headings,self._roster)):
            a=v['appearance'];l=np.array([-h[1],h[0]])
            corners=[p+sx*a['length_m']/2*h+sy*a['width_m']/2*l for sx,sy in [(-1,-1),(-1,1),(1,1),(1,-1)]]
            category=v.get('source_category',v['category'])
            if category.startswith('human.pedestrian'):
                cv2.circle(image,tuple(pixels([p])[0]),3,(220,130,245),-1)
            else:
                color=((220,210,60) if category=='vehicle.bicycle' else
                    (60,80,255) if (self.actor_plan or self.config.actor_control_enabled) and i==self.actor_index else (190,145,70))
                cv2.fillConvexPoly(image,pixels(corners),color)
        cv2.circle(image,(360,500),7,(80,210,80),-1)
        label='Waymo online' if self.is_waymo else 'PAV online' if self.is_pav else 'nuScenes online' if self.is_nuscenes else 'ClipGT online'
        cv2.putText(image,f'{label} | t={self.time_s:.2f}s | ego={self.ego_speed:.2f}m/s',
                    (10,25),cv2.FONT_HERSHEY_SIMPLEX,.55,(235,235,235),1)
        return image
