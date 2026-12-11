"""Place a causal single-camera generation backend behind reset/step/observe."""
from __future__ import annotations
import copy
import hashlib
import json
import math
from pathlib import Path
import time

import cv2
import numpy as np

from closed_loop.model_adapters.backends import REQUEST_SCHEMA, FRAME_SCHEMA
from closed_loop.runtime.transport import ProcessBackend
from closed_loop.simulation.interactive_env import create_interactive_env, InteractiveConfig
from closed_loop.simulation.global_base_pipeline import _profile_lane_rails, _route_lanes


def write_json(path, value):
    Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')


def file_hash(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class GeneratedDrivingEnv:
    """State truth stays in the runtime; only policy camera pixels are replaced.

    Generation failures stop the session after retaining the executed numeric
    action. Repeated observe/render calls reuse the current generated frame.
    """
    def __init__(self, scenario, wm_config, directory):
        scenario=copy.deepcopy(scenario)
        scenario_path=scenario.pop('path',None)
        scenario['observation_view']=None;scenario['observation_views']=()
        self.core=create_interactive_env(InteractiveConfig(**scenario),scenario_path=scenario_path)
        self.config=self.core.config
        self.wm_config=copy.deepcopy(wm_config)
        if self.config.initial_bundle_path:
            image=self.core.bundle['image']
            if file_hash(image['path'])!=image['sha256']:raise ValueError('initial bundle RGB hash mismatch')
            settings=self.wm_config.setdefault('settings',{})
            if settings.get('reference_image_path') and Path(settings['reference_image_path']).resolve()!=Path(image['path']).resolve():
                raise ValueError('reference must be the selected bundle RGB')
            settings['reference_image_path']=image['path']
            settings['reference_alignment']=('nuScenes timestamp-bound RGB and camera ego pose; actor boxes synchronized to camera time; original pinhole calibration'
                if self.core.bundle.get('dataset')=='nuscenes' else 'same ClipGT artifact, source timestamp, original FTheta calibration and recorded ego/actor initial states')
            if self.core.bundle.get('dataset')=='waymo':
                settings['reference_alignment']='Waymo matching frame-index FRONT/pose/boxes; rectified Brown-Conrady camera; first-frame source map; nominal 10Hz timestamps'
                from closed_loop.rendering.actor_conditioning import validate_reference_seed
                validate_reference_seed(self.core.initial, settings.get('initial_frame', {}),
                                        bundle=self.core.bundle)
                if self.core.bundle.get('initial_state_edit', {}).get('image_status') == 'edited RGB attached':
                    settings['reference_alignment']='Director-edited t0 RGB and WS; matching bundle image/state hashes; original Waymo FRONT calibration'
        self.directory=Path(directory).resolve()
        self.wm_dir=self.directory/'world_model';self.wm_dir.mkdir(parents=True,exist_ok=True)
        self.backend=ProcessBackend(self.wm_config,self.wm_dir/'worker')
        self.cache=None;self.history=[];self.generated_history=[];self.fault=None;self.ready=None
        self.calls=0;self.closed=False

    def __getattr__(self,name):return getattr(self.core,name)
    @property
    def done(self):return self.core.done or self.fault is not None

    def _camera(self):
        camera=self.core.interface_metadata()['cameras']['front_wide']
        width,height=self.wm_config['width_px'],self.wm_config['height_px']
        sx,sy=width/camera['width_px'],height/camera['height_px']
        if camera.get('model')=='ftheta':
            camera.update(width_px=width,height_px=height,renderer='world_model_conditioned.v1')
            camera['calibration_note']='Original ClipGT FTheta sensor and corrected mount; resized to model dimensions.'
            return camera
        for name in ('fx_px','cx_px'):camera['intrinsics'][name]*=sx
        for name in ('fy_px','cy_px'):camera['intrinsics'][name]*=sy
        camera.update(width_px=width,height_px=height,renderer='world_model_conditioned.v1')
        camera['calibration_note']=('Original nuScenes pinhole intrinsics and sensor-to-ego extrinsics, resized to model dimensions.'
            if camera.get('sensor_to_ego') else 'Approximate conditioning-camera calibration; backend must preserve view/FOV.')
        if getattr(self.core,'is_waymo',False):
            camera['calibration_note']='Waymo rectified FRONT intrinsics and sensor-to-ego extrinsics, resized to model dimensions.'
        return camera

    def interface_metadata(self):
        metadata=self.core.interface_metadata()
        metadata['cameras']={'front_wide':self._camera()}
        metadata['observation_backend']={'schema_version':'world_model.interface.v1',
            'factory':self.wm_config['factory'],'views':['front_wide'],
            'mode':'synchronous single-stream generation','ready':copy.deepcopy(self.ready),
            'cache':'one frame per observation_id; reset clears generation history'}
        return metadata

    def _state(self):
        if self.config.initial_bundle_path:
            from closed_loop.rendering.actor_conditioning import current_conditioning_state
            return current_conditioning_state(self.core.world_state(self._camera()))
        positions,headings=self.core._npc_poses()
        actors=[]
        for i,vehicle in enumerate(self.core._roster):
            if not np.isfinite(positions[i]).all():continue
            appearance=copy.deepcopy(vehicle.get('appearance',{}))
            actors.append({'actor_id':vehicle['id'],'position_xy_m':positions[i].tolist(),
                'heading_xy':headings[i].tolist(),'route_s_m':float(self.core.npc_s[i]),
                'speed_mps':float(self.core.npc_speed[i]),'lane':vehicle['lane'],
                'dimensions_m':[appearance.get('length_m',4.6),appearance.get('width_m',1.9)],
                'appearance':appearance})
        state={'time_s':self.core.time_s,'ego':self.core.ego_state,'actors':actors,
               'camera':self._camera(),'action':copy.deepcopy(self.core.last_action)}
        ego=self.core.ego_state
        state['camera']['pose']={'position_xyz_m':[*ego['position_xy_m'],1.6],
                                 'forward_xy':ego['heading_xy'],'up_xyz':[0.,0.,1.]}
        return state

    def _capture(self, force=False):
        if not force and self.core.time_s < self.next_condition_time-1e-9:return
        if self.history and abs(self.history[-1]['time_s']-self.core.time_s)<1e-9:return
        folder=self.episode_dir/'conditions'/f'{self.condition_index:06d}'
        folder.mkdir(parents=True,exist_ok=True)
        frame=cv2.resize(self.core.render('front_wide'),
                         (self.wm_config['width_px'],self.wm_config['height_px']))
        rgb_path=folder/'rgb.png';bev_path=folder/'topdown.png';state_path=folder/'state.json'
        if not cv2.imwrite(str(rgb_path),frame) or not cv2.imwrite(str(bev_path),self.core.render('topdown')):
            raise RuntimeError('could not write conditioning frame')
        state=self._state();write_json(state_path,state)
        condition={'condition_id':f'{self.core.episode_id}-c{self.condition_index:06d}',
                   'time_s':self.core.time_s,'rgb_path':str(rgb_path),'rgb_sha256':file_hash(rgb_path),
                   'topdown_path':str(bev_path),'state_path':str(state_path),'state':state}
        self.history.append(condition)
        self.history=self.history[-self.wm_config['history_frames']:]
        self.condition_index+=1
        while self.next_condition_time <= self.core.time_s+1e-9:
            self.next_condition_time+=self.wm_config['condition_period_s']

    def reset(self):
        if self.closed:raise RuntimeError('environment is closed')
        if self.backend.failed:raise RuntimeError('failed worker must be replaced with a new pipeline session')
        self.core.reset();self.cache=None;self.fault=None;self.history=[];self.generated_history=[]
        self.condition_index=0;self.next_condition_time=0.;self.calls=0
        self.episode_dir=self.wm_dir/self.core.episode_id
        self.episode_dir.mkdir(parents=True,exist_ok=True)
        profile=self.core._render_meta.get('road_profile')
        if self.config.initial_bundle_path:
            rails=[(road['xy'],'outer') for road in self.core.roads]
        elif profile:
            rails=_profile_lane_rails(self.core.route,self.core.route_s,0.,profile,
                                      look_back=0.,look_ahead=float(self.core.route_s[-1]))
        else:
            count=self.core._render_meta['lane_count']
            _,center,normal=_route_lanes(self.core.route,self.core.route_s,count,0.)
            half=max(3.5,count*3.5/2.)
            rails=[(center+offset*normal,'outer' if i in (0,count) else 'dash')
                   for i,offset in enumerate(np.linspace(-half,half,count+1))]
        lane_geometry=[]
        for points,role in rails:
            # Split inactive lane transitions rather than serializing NaN.
            start=0
            valid=np.isfinite(points).all(axis=1)
            for end in range(len(points)+1):
                if end==len(points) or not valid[end]:
                    if end-start>=2:lane_geometry.append({'role':role,'xy_m':points[start:end].tolist()})
                    start=end+1
        scene={'schema_version':'world_model.scene.v1','episode_id':self.core.episode_id,
               'scene_id':self.core._scene_id,'coordinate_frames':self.core._coordinate_frames(),
               'route_xy_m':self.core.route.tolist(),'route_s_m':self.core.route_s.tolist(),
               'roads':[{'id':road['id'],'xy_m':road['xy'].tolist(),'width_m':road['width'],
                         'tags':road['tags']} for road in self.core.roads],
               'roster':copy.deepcopy(self.core._roster),'camera':self._camera(),
               'lane_geometry':lane_geometry,'road_profile':copy.deepcopy(profile),
               'runtime':{'control_period_s':self.config.dt_s,'physics_dt_s':self.config.physics_dt_s,
                          'condition_period_s':self.wm_config['condition_period_s']},
               'seed':self.core.config.seed,'ego_control':'external driving agent',
               'emergency_events_enabled':False}
        if self.config.initial_bundle_path:
            scene['initial_bundle']=copy.deepcopy(self.core.bundle)
            scene['initial_state_policy']='recorded ego/actors at t=0; external ego actions and online basic NPC following for t>0'
            if self.config.initial_speed_mps is not None:
                scene['initial_speed_override']=copy.deepcopy(self.core.info()['ego_initial_speed_override'])
                scene['initial_state_policy']='recorded RGB/poses/actors at t=0; explicit counterfactual ego speed; external ego actions for t>0'
            scene['navigation_source']='recorded ego path geometry; no recorded ego speeds/timestamps used by control'
            scene['npc_model']='constant initial headings with online longitudinal following; no emergency events'
            if self.core.actor_plan:
                scene['actor_intervention']=copy.deepcopy(self.core.actor_plan)
                scene['npc_model']='online geometry-based following with one quintic right cut-in; ego remains external'
            if self.core.config.actor_control_enabled:
                scene['actor_control']=copy.deepcopy(self.core.actor_injection)
                scene['npc_model']='external actor agent controls one NPC; synchronous with independent ego action'
                if self.core.config.composed_actor_plan_path:
                    scene['actor_composition']=copy.deepcopy(self.core.composition)
                    scene['npc_model']='external composition agent controls bound existing NPCs against one shared snapshot'
        self.scene_path=self.episode_dir/'scene.json';write_json(self.scene_path,scene)
        try:
            started=time.perf_counter()
            self.ready=self.backend.request('reset',{'schema_version':'world_model.reset.v1',
                'episode_id':self.core.episode_id,'scene_path':str(self.scene_path),
                'scene_sha256':file_hash(self.scene_path),'camera':self._camera(),
                'seed':self.core.config.seed,'output_dir':str(self.episode_dir)})
            write_json(self.wm_dir/'startup_timing.json',{'reset_wall_s':time.perf_counter()-started})
            if not isinstance(self.ready,dict) or self.ready.get('schema_version')!='world_model.ready.v1' or self.ready.get('views')!=['front_wide']:
                raise ValueError('backend must acknowledge world_model.ready.v1 with exactly front_wide')
            if not isinstance(self.ready.get('generated'),bool) or not isinstance(self.ready.get('backend_name'),str) or not self.ready['backend_name']:
                raise ValueError('backend must acknowledge its name and generated flag')
            self._capture(force=True)
            return self.observe(),self.info()
        except Exception as exc:self.fault=f'{type(exc).__name__}: {exc}';raise

    def observe(self):
        if self.fault:raise RuntimeError(f'world-model session failed: {self.fault}')
        if self.cache is None or self.cache['observation_id'] != self.core.observation_id:
            self._generate()
        observation=self.core.observe()
        observation['image']=self.cache['image'].copy()
        observation['image_view']='front_wide';observation['camera']=self._camera()
        observation['observation_backend']={'name':self.cache['backend_name'],
            'generated':self.cache['generated'],'generation_latency_s':self.cache['latency_s'],
            'image_sha256':self.cache['sha256'],'source':'current executed world state'}
        return observation

    def _generate(self):
        self._capture(force=True)
        folder=self.episode_dir/'generated'/self.core.observation_id
        folder.mkdir(parents=True,exist_ok=True)
        request={'schema_version':REQUEST_SCHEMA,'episode_id':self.core.episode_id,
                 'observation_id':self.core.observation_id,'time_s':self.core.time_s,
                 'view':'front_wide','camera':self._camera(),'scene_path':str(self.scene_path),
                 'scene_sha256':file_hash(self.scene_path),
                 'conditions':copy.deepcopy(self.history[-self.wm_config['history_frames']:]),
                 'previous_generated_frames':copy.deepcopy(self.generated_history[-self.wm_config['history_frames']:]),
                 'output_dir':str(folder),'output_shape_hw':[self.wm_config['height_px'],self.wm_config['width_px']],
                 'executed_action_receipt':copy.deepcopy(self.core.info()['execution_receipt']),
                 'time_semantics':'all conditions are already executed; return only the current timestamp'}
        write_json(folder/'request.json',request)
        started=time.perf_counter();receipt={'observation_id':self.core.observation_id,'time_s':self.core.time_s}
        try:
            result=self.backend.request('generate',request)
            if not isinstance(result,dict) or result.get('schema_version')!=FRAME_SCHEMA:
                raise ValueError('expected world_model.frame.v1')
            for key in ('observation_id','episode_id','view'):
                if result.get(key)!=request[key]:raise ValueError(f'world-model frame {key} is stale or mismatched')
            timestamp=result.get('time_s')
            if isinstance(timestamp,bool) or not isinstance(timestamp,(float,int)) or not math.isfinite(timestamp) or abs(timestamp-request['time_s'])>1e-9:
                raise ValueError('world-model frame timestamp must equal current simulation time')
            path=Path(result['image_path']).resolve()
            if not path.is_relative_to(folder.resolve()) or not path.is_file():
                raise ValueError('image must be a new file under request.output_dir')
            image=cv2.imread(str(path),cv2.IMREAD_UNCHANGED)
            shape=(self.wm_config['height_px'],self.wm_config['width_px'],3)
            if image is None or image.shape!=shape or image.dtype!=np.uint8:
                raise ValueError(f'generated image must be uint8 RGB, shape {shape}; got {None if image is None else image.shape}')
            if not isinstance(result.get('generated'),bool) or not isinstance(result.get('backend_name'),str):
                raise ValueError('frame must identify backend_name and whether it is generated')
            if result['generated']!=self.ready.get('generated') or result['backend_name']!=self.ready.get('backend_name'):
                raise ValueError('frame backend identity does not match reset acknowledgement')
            if request['conditions'][-1]['time_s']!=request['time_s']:
                raise ValueError('current conditioning frame is missing')
            latency=time.perf_counter()-started
            self.cache={'observation_id':self.core.observation_id,'image':image,'latency_s':latency,
                        'sha256':file_hash(path),'backend_name':result['backend_name'],'generated':result['generated']}
            index={**receipt,'episode_id':self.core.episode_id,'image_path':str(path.relative_to(self.directory)),
                   'sha256':self.cache['sha256'],'backend_name':result['backend_name'],'generated':result['generated'],
                   'generation_latency_s':latency}
            with (self.wm_dir/'frame_index.jsonl').open('a') as f:f.write(json.dumps(index)+'\n')
            self.generated_history.append({'time_s':request['time_s'],'observation_id':request['observation_id'],
                                           'image_path':str(path),'sha256':self.cache['sha256']})
            self.generated_history=self.generated_history[-self.wm_config['history_frames']:]
            receipt.update(status='generated',result=result,latency_s=latency)
            self.calls+=1
            # Start each model block at the last executed decision boundary.
            # At 4 Hz the eighth condition is the actual .25 s endpoint,
            # following seven 1/30 s samples, rather than a future .2667 s state.
            if math.isclose(self.config.dt_s,.25,abs_tol=1e-9) or math.isclose(self.config.dt_s,.05,abs_tol=1e-9):
                self.next_condition_time=self.core.time_s+self.wm_config['condition_period_s']
        except Exception as exc:
            self.fault=f'{type(exc).__name__}: {exc}';receipt.update(status='error',error=self.fault,latency_s=time.perf_counter()-started)
            raise
        finally:
            with (self.wm_dir/'generation_trace.jsonl').open('a') as f:f.write(json.dumps(receipt,allow_nan=False)+'\n')

    def step(self, action, actor_action=None):
        if self.fault:raise RuntimeError('generation failed; do not advance this session')
        before_time=self.core.time_s
        try:
            self.core.step(action,actor_action=actor_action,on_physics_step=lambda _:self._capture())
            self.cache=None
            return self.observe(),0.,self.core.terminated,self.core.truncated,self.info()
        except Exception as exc:
            # Validation errors before physics do not invalidate the session.
            if self.core.time_s != before_time and not self.fault:
                self.fault=f'{type(exc).__name__}: {exc}'
            if self.fault:self.cache=None
            raise

    def render(self,view='front_wide'):
        if view=='topdown':return self.core.render('topdown')
        if view!='front_wide':raise ValueError('single-stream backend supports only front_wide; topdown is debug')
        return self.observe()['image']

    def info(self):
        return {**self.core.info(),'world_model':{'factory':self.wm_config['factory'],'generation_calls':self.calls,
                'ready':copy.deepcopy(self.ready),'error':self.fault},'runtime_error':self.fault}

    def snapshot(self):
        raise NotImplementedError('generative backend snapshot is not standardized; use recorded-observation replay')
    def restore(self,*args,**kwargs):
        raise NotImplementedError('reset creates a new model session; numeric-only restore cannot restore model history')
    def save_episode(self,directory):return self.core.save_episode(directory)
    def close(self):
        self.backend.close();self.closed=True
