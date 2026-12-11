"""CPU World Scenario rollouts, shared causal visual observations and frozen replay.

This is a privileged WS design preview. It is not a monocular policy evaluation.
No video-generation backend is created during a WS rollout.
"""
from __future__ import annotations

import base64
import copy
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np

from closed_loop.simulation.geometry import body_polygon
from closed_loop.simulation.environment import write_json
from closed_loop.agents.driving_agent import AgentRunner
from closed_loop.simulation.driving_replay import replay_episode
from closed_loop.evaluation.interaction_preflight import pair_measure, summarize_pairs, RISK_PROFILES
from closed_loop.simulation.interactive_env import InteractiveConfig, create_interactive_env
from closed_loop.agents.vlm_driving_agent import VLMDrivingAgent

WS_MAX_DURATION_S = 10.


def limit_ws_duration(config):
    """Use the requested WS horizon, with the shared ten-second budget."""
    import math
    scenario=config['scenario']
    scenario['duration_s']=min(float(scenario['duration_s']),WS_MAX_DURATION_S)
    config.setdefault('output',{})['max_steps']=math.ceil(scenario['duration_s']/scenario['dt_s']-1e-9)
    return scenario['duration_s']


EGO_PROMPT = """You drive the EGO in a closed-loop World Scenario design preview.
Read the supplied time-labelled bird's-eye WS history, current state and navigation.
The green rectangle is EGO. Orange A1/A2/A3 are independently controlled traffic;
blue rectangles are other physical participants, purple are pedestrians. Up is
ego forward, image left is ego left. Each image follows the ego at THAT timestamp.
Use current and past evidence to anticipate conflicts, brake or use a clear
adjacent lane within navigation bounds. Drive at the supplied cruise speed when
the road allows. Do not stop indefinitely merely because there is traffic.
There is no front camera in this mode. Do not assume hidden future trajectories,
Director plans or future actions: none are supplied to you. The WS is privileged
simulator input; this is scenario screening, not monocular policy evaluation.
Road bends are followed automatically. You control acceleration_mps2 and
route-relative lateral_speed_mps, positive LEFT. Negative acceleration brakes.
When the interface specifies continuous bicycle steering, lateral_speed_mps is
an intent: allow gradual steering and recover heading while moving; a stopped
body does not rotate in place. Use the observed position and steering state.
Inference pauses the simulation; one action lasts control_period_s. Respect the
interface limits. Return ONLY {"action":{"schema_version":"driving.action.v1",
"observation_id":the exact supplied ID,"acceleration_mps2":number,
"lateral_speed_mps":number,"valid_for_s":control_period_s},"reason":"brief visual evidence"}.
No tools, code, extra action fields, or deliberate contact."""


def jpeg(image):
    ok, encoded = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        raise RuntimeError('could not encode WS observation')
    return base64.b64encode(encoded).decode('ascii')


def physical(actor):
    return actor['category'] == 'automobile' or actor.get('source_category', '').startswith(
        ('vehicle.', 'human.'))


def ws_frame(core, labels, *, width=960, height=800, scale=8.):
    """Draw actual map geometry and metric body footprints, including rear actors."""
    canvas = np.full((height, width, 3), 27, np.uint8)
    f = core.ego_heading
    left = np.array([-f[1], f[0]])
    anchor = np.array([width/2, height*.74])

    def pixels(points):
        delta = np.asarray(points)-core.ego_position
        return np.column_stack((anchor[0]-delta@left*scale,
                                anchor[1]-delta@f*scale)).astype(np.int32)

    for road in core.roads:
        cv2.polylines(canvas, [pixels(road['xy'])], False, (90, 90, 90), 1, cv2.LINE_AA)
    cv2.polylines(canvas, [pixels(core.route)], False, (70, 110, 100), 1, cv2.LINE_AA)
    positions, headings = core._npc_poses()
    for i, v in enumerate(core._roster):
        if not physical(v) or not np.isfinite(positions[i]).all():
            continue
        a = v['appearance']; h = headings[i]; normal = np.array([-h[1], h[0]])
        corners = [positions[i]+sx*a['length_m']/2*h+sy*a['width_m']/2*normal
                   for sx, sy in ((-1,-1),(-1,1),(1,1),(1,-1))]
        selected = v['id'] in labels
        color = (60, 150, 255) if selected else (200, 145, 65)
        if v.get('source_category', '').startswith('human.'):
            color = (225, 125, 220)
        cv2.fillConvexPoly(canvas, pixels(corners), color, cv2.LINE_AA)
        center = pixels([positions[i]])[0]
        tip = pixels([positions[i]+h*max(1., a['length_m']/2)])[0]
        cv2.line(canvas, tuple(center), tuple(tip), (245,245,245), 1, cv2.LINE_AA)
        if selected:
            x, y = center
            cv2.putText(canvas, labels[v['id']], (int(x+8), int(y-8)),
                        cv2.FONT_HERSHEY_SIMPLEX, .48, (245,245,245), 1, cv2.LINE_AA)
    corners = [core.ego_position+sx*2.3*f+sy*.95*left
               for sx, sy in ((-1,-1),(-1,1),(1,1),(1,-1))]
    cv2.fillConvexPoly(canvas, pixels(corners), (80,215,80), cv2.LINE_AA)
    cv2.putText(canvas, 'EGO', (int(anchor[0]+13), int(anchor[1])),
                cv2.FONT_HERSHEY_SIMPLEX, .48, (110,240,110), 1, cv2.LINE_AA)
    cv2.rectangle(canvas, (0,0), (width,65), (27,27,27), -1)
    cv2.putText(canvas, f'WORLD SCENARIO | t={core.time_s:.2f}s | ego {core.ego_speed:.1f} m/s',
                (14,25), cv2.FONT_HERSHEY_SIMPLEX, .65, (240,240,240), 1, cv2.LINE_AA)
    cv2.putText(canvas, 'UP: ego forward | LEFT: ego left | orange: event actors | 10m',
                (14,52), cv2.FONT_HERSHEY_SIMPLEX, .46, (210,210,210), 1, cv2.LINE_AA)
    cv2.line(canvas, (width-100,43), (width-100+int(10*scale),43), (240,240,240), 2)
    return canvas


class WorldScenarioEnv:
    def __init__(self, scenario, directory, *, resume_episode=None, ego_view='bev', allow_single_actor=False,
                 core=None):
        scenario = copy.deepcopy(scenario)
        scenario_path = scenario.pop('path', None)
        scenario.update(observation_view=None, observation_views=())
        self.core = core if core is not None else create_interactive_env(InteractiveConfig(**scenario), scenario_path=scenario_path)
        if not scenario.get('composed_actor_plan_path') and not allow_single_actor:
            raise ValueError('WS multi-event preview requires an explicit actor composition')
        self.config = self.core.config
        self.video_fps=min(30.,1/self.config.physics_dt_s)
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.labels = {s['actor_id']: f'A{n+1}' for n,s in enumerate(getattr(self.core,'multi_specs',{}).values())}
        self.frames = []; self.samples = []; self.history = []; self.cache = None
        self.video = None
        self.resume_episode=Path(resume_episode) if resume_episode else None
        if ego_view not in ('bev','front_geometry'):raise ValueError('unknown WS ego view')
        self.ego_view=ego_view;self.front_history=[];self.front_video=None;self.front_renderer=None
        if ego_view=='front_geometry':
            from closed_loop.rendering.ws_front import FrontGeometry
            self.front_renderer=FrontGeometry(self.core)

    def ego_interface_metadata(self):
        value=self.interface_metadata()
        if self.front_renderer:
            value['cameras']={'ws_front_geometry':self.front_renderer.camera}
            value['observation_backend']={'name':'cpu_ws_front_geometry','generated':False}
        return value

    def ego_observation(self,observation):
        if not self.front_renderer:return observation
        from closed_loop.rendering.ws_front import ego_observation
        return ego_observation(observation,self.front_history,self.front_renderer.camera)

    def __getattr__(self, key):
        return getattr(self.core, key)

    def interface_metadata(self):
        value = self.core.interface_metadata()
        value['cameras'] = {'world_scenario': {'projection':'ego-centered metric bird-eye',
            'width_px':960, 'height_px':800, 'pixels_per_meter':8., 'front_camera':False}}
        value['observation_backend'] = {'name':'cpu_world_scenario', 'generated':False,
            'policy_input':'current/past WS geometry; no future actor states'}
        return value

    def _capture(self, core):
        if self.samples and abs(self.samples[-1]['time_s']-core.time_s)<1e-8:
            return
        state = core.world_state(None)
        self.samples.append(state)
        if (core.time_s < core.config.duration_s-1e-8
                and core.time_s >= len(self.frames)/self.video_fps-1e-8):
            image = ws_frame(core, self.labels)
            if self.video is None:
                self.video = cv2.VideoWriter(str(self.directory/'ws_raw.mp4'),
                    cv2.VideoWriter_fourcc(*'mp4v'), self.video_fps, (960,800))
                if not self.video.isOpened():
                    raise RuntimeError('WS video writer failed')
            self.video.write(image)
            if self.front_renderer:
                front=self.front_renderer.render(core)
                if self.front_video is None:
                    self.front_video=cv2.VideoWriter(str(self.directory/'front_geometry_raw.mp4'),
                        cv2.VideoWriter_fourcc(*'mp4v'),self.video_fps,(front.shape[1],front.shape[0]))
                    if not self.front_video.isOpened():raise RuntimeError('front WS video writer failed')
                self.front_video.write(front)
                self.front_history.append({'time_s':core.time_s,'frame':front})
                self.front_history=[h for h in self.front_history if h['time_s']>=core.time_s-2.]
            self.frames.append({'frame_index':len(self.frames), 'time_s':core.time_s,
                                'state_index':len(self.samples)-1})

    def reset(self):
        if self.samples:
            raise ValueError('use a new WS output directory for a new episode')
        self.core.reset(); self._capture(self.core)
        self.observe()
        if self.resume_episode:
            episode=json.loads(self.resume_episode.read_text())
            if episode['scene_id']!=self.core._scene_id:raise ValueError('resume scene assets changed')
            for record in episode['records'][1:]:
                action=copy.deepcopy(record['action']['requested']);action['observation_id']=self.core.observation_id
                actor=copy.deepcopy(record['actor_action']);actor['observation_id']=self.core.observation_id
                self.step(action,actor_action=actor)
            for key,value in episode['records'][-1]['ego'].items():
                if not np.allclose(value,self.core.ego_state[key],atol=1e-8,rtol=0):
                    raise ValueError('resume prefix changed ego.'+key)
            for key in ('npc_s_m','npc_speed_mps','npc_position_xy_m','npc_heading_xy'):
                if not np.allclose(episode['records'][-1][key],self.core.records[-1][key],atol=1e-8,rtol=0):
                    raise ValueError('resume prefix changed '+key)
        return self.observe(), self.info()

    def observe(self):
        if self.cache and self.cache['observation_id'] == self.core.observation_id:
            return copy.deepcopy(self.cache)
        current = self.core.observe()
        frame = ws_frame(self.core, self.labels)
        # Each image contains actual past frames, never a nominal future rollout.
        past = []
        for age in (1., .5):
            candidates = [x for x in self.history if x['time_s']<=self.core.time_s-age+1e-7]
            past.append(candidates[-1] if candidates else self.history[0] if self.history else
                        {'time_s':self.core.time_s,'frame':frame})
        montage = np.vstack((np.hstack([cv2.resize(x['frame'],(480,400)) for x in past]), frame))
        current.update(image=montage, image_view='world_scenario',
            camera=self.interface_metadata()['cameras']['world_scenario'],
            observation_backend=self.interface_metadata()['observation_backend'])
        f=self.core.ego_heading;left=np.array([-f[1],f[0]])
        positions, headings = self.core._npc_poses()
        participants=[]
        for i,v in enumerate(self.core._roster):
            delta=positions[i]-self.core.ego_position
            x,y=float(delta@f),float(delta@left)
            if not physical(v) or not (-26<=x<=74 and abs(y)<=60):
                continue
            a=v['appearance']
            participants.append({'actor_id':v['id'],'label':self.labels.get(v['id']),
                'category':v.get('source_category',v['category']),
                'position_ego_forward_left_m':[x,y], 'heading_ego_forward_left':[float(headings[i]@f),float(headings[i]@left)],
                'speed_mps':float(self.core.npc_speed[i]),'dimensions_lw_m':[a['length_m'],a['width_m']]})
        current['world_scenario']={'time_s':self.core.time_s, 'history_times_s':[x['time_s'] for x in past]+[self.core.time_s],
            'participants':participants, 'history_layout':'top row: older, newer; bottom: CURRENT',
            'input_semantics':'privileged current WS, all physical traffic including rear; no future trajectories'}
        actor_snapshot=(self.core.composed_actor_observation(current)
            if hasattr(self.core,'composed_actor_observation') else current)
        self.history.append({'time_s':self.core.time_s,'frame':frame,'observation':copy.deepcopy(actor_snapshot)})
        self.cache=current
        return copy.deepcopy(current)

    def step(self, action, *, actor_action=None):
        self.core.step(action,actor_action=actor_action,on_physics_step=self._capture)
        self._capture(self.core); self.cache=None
        return self.observe(),0.,self.core.terminated,self.core.truncated,self.info()

    def save_episode(self, directory):
        return self.core.save_episode(directory)

    def close(self):
        if self.video:
            self.video.release(); self.video=None
        if self.front_video:
            self.front_video.release();self.front_video=None

    def export(self):
        self.close()
        if not self.frames:
            raise ValueError('empty WS recording')
        self.frames=[f for f in self.frames if f['time_s']<self.core.time_s-1e-8]
        subprocess.run(['ffmpeg','-v','error','-y','-i',str(self.directory/'ws_raw.mp4'),
            '-frames:v',str(len(self.frames)),
            '-an','-c:v','libx264','-preset','fast','-crf','20','-pix_fmt','yuv420p',
            '-movflags','+faststart',str(self.directory.parent/'scenario_evolution.mp4')],check=True)
        (self.directory/'ws_raw.mp4').unlink()
        if self.front_renderer:
            subprocess.run(['ffmpeg','-v','error','-y','-i',str(self.directory/'front_geometry_raw.mp4'),
                '-frames:v',str(len(self.frames)),
                '-an','-c:v','libx264','-preset','fast','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',
                str(self.directory.parent/'scenario_front.mp4')],check=True)
            (self.directory/'front_geometry_raw.mp4').unlink()
            from closed_loop.rendering.ws_front import export_comparison
            export_comparison(self.directory.parent,
                ego_label=('HUMAN REVIEW - FRONT | EGO: HARNESS ORACLE'
                    if getattr(self,'ego_policy','vlm')=='harness' else 'EGO INPUT - GEOMETRIC FRONT'))
        write_json(self.directory/'trajectory_30hz.json',self.samples)
        write_json(self.directory.parent/'scenario_evolution.timeline.json',{
            'fps':self.video_fps,'physics_fps':1/self.config.physics_dt_s,'frames':self.frames,
            'source':'actual executed CPU world states; no video model'})


class WSEgoAgent(VLMDrivingAgent):
    def __init__(self, settings):
        super().__init__(model=settings.get('model','claude-opus-5-5'),
            log_dir=settings['log_dir'],config_prefix=settings.get('config_prefix','DRIVING'))
        prompt=EGO_PROMPT
        if settings.get('ego_view')=='front_geometry':
            from closed_loop.rendering.ws_front import PROMPT
            prompt=PROMPT
        self.system_prompt=prompt+f'\nCruise speed when clear: {settings["cruise_speed_mps"]:.2f} m/s.'


class WSActorAgent:
    """Every event actor replans from WS; no original executed schedule is replayed."""
    def __init__(self, settings):
        self.settings=settings

    def bind_environment(self, env):
        self.env=env

    def reset(self, metadata):
        self.metadata=metadata;self.agents={}
        self.rear_roles=copy.deepcopy(self.settings.get('rear_followers',{}))
        self.rear_perception={}
        self.peer_messages=[]

    def act(self, observation):
        from closed_loop.agents.chunk_actor_agent import ChunkActorAgent
        commands=[]
        for control in observation['actor_controls']:
            aid=control['actor_id']
            public=copy.deepcopy(observation)
            public.pop('actor_controls',None)
            # The rear driver's explicitly modelled delay also applies to WS
            # pixels, peer kinematics and history, so live images cannot bypass it.
            delay=self.settings.get('rear_delays_s',{}).get(aid)
            if delay is not None:
                perceived=max(0.,observation['time_s']-delay)
                past=max((x for x in self.env.history if x['time_s']<=perceived+1e-7),key=lambda x:x['time_s'])
                raw=past['observation']
                from closed_loop.agents.driving_agent import observation_for_agent
                public=observation_for_agent(raw)
                control=next(c for c in raw['actor_controls'] if c['actor_id']==aid)
                public.update(observation_id=observation['observation_id'],time_s=observation['time_s'],
                    perception={'response_delay_s':delay,'perceived_time_s':past['time_s']})
            public['actor_control']=copy.deepcopy(control)
            sensed_time=public.get('perception',{}).get('perceived_time_s',public['time_s'])
            latest={}
            for message in self.peer_messages:
                if message['actor_id']!=aid and message['time_s']<=sensed_time+1e-7:
                    latest[message['actor_id']]=message
            brief=self.settings.get('experiment_brief',{})
            public['actor_coordination']={
                'coordination':brief.get('coordination','Coordinate space and timing; avoid all non-ego bodies.'),
                'peer_missions':[copy.deepcopy(m) for m in brief.get('actor_instructions',[]) if m['actor_id']!=aid],
                'peer_messages':copy.deepcopy(list(latest.values())),
                'as_of_time_s':sensed_time,
                'semantics':'Latest communicated controls/intentions, not guaranteed future states. Check timestamps and live geometry.'}
            role=self.rear_roles.get(aid)
            rear_accel_ceiling=None
            if role:
                public['rear_following_context']=copy.deepcopy(role)
                public['actor_control']['limits']['lateral_speed_mps']=[0.,0.]
                sensed=public.get('perception',{}).get('perceived_time_s',public['time_s'])
                speed=public['ego']['speed_mps']
                previous=self.rear_perception.get(aid,(sensed,speed))
                acceleration=(speed-previous[1])/(sensed-previous[0]) if sensed>previous[0]+1e-7 else 0.
                participant=next((v for v in public.get('world_scenario',{}).get('participants',[]) if v['actor_id']==aid),None)
                gap=(-participant['position_ego_forward_left_m'][0]-(participant['dimensions_lw_m'][0]+4.6)/2) if participant else 0.
                rear_accel_ceiling=min(1.,acceleration) if acceleration>.1 and gap>role['initial_bumper_gap_m']+.5 else 0.
                public['actor_control']['limits']['acceleration_mps2'][1]=rear_accel_ceiling
                public['rear_following_context'].update(perceived_ego_acceleration_mps2=acceleration,
                    perceived_bumper_gap_m=gap,positive_acceleration_ceiling_mps2=rear_accel_ceiling)
                if sensed>previous[0] or aid not in self.rear_perception:self.rear_perception[aid]=(sensed,speed)
            if aid not in self.agents:
                settings={**self.settings,'log_dir':str(Path(self.settings['log_dir'])/aid),
                    'observation_mode':'world_scenario','pressure_profile':'world_scenario',
                    'director':{'instruction':control['target'],
                        'event_plan':self.settings.get('experiment_brief',{}),
                        'task':'Execute your event using live WS. Adapt timing to observed ego response; avoid non-ego overlaps. Do not yield automatically merely for unsafe ego headway. No deliberate contact.'}}
                settings.pop('experiment_brief',None)
                if role:settings.update(ws_role='rear_following')
                vehicle=next((v for v in self.env.core._roster if v['id']==aid),None) if self.settings.get('actor_policy')=='harness' else None
                native=self.settings.get('native_adv_assignment',{})
                if self.settings.get('actor_policy')=='native_adv_mix' and aid==native.get('actor_id'):
                    from closed_loop.compatibility.adv_actor import NativeAdvActor
                    client=NativeAdvActor(settings,self.env,aid)
                elif (vehicle is not None and vehicle['category']=='automobile' and not role):
                    from closed_loop.actors.harness_actor import HarnessActor
                    client=HarnessActor(settings,self.env,aid)
                else:
                    client=ChunkActorAgent(settings)
                client.reset(copy.deepcopy(self.metadata));self.agents[aid]=client
                transport=getattr(client,'client',None)
                if transport is not None:
                    transport.transport_retries=max(getattr(transport,'transport_retries',0),8)
            raw=self.agents[aid].act(public)
            if role:
                requested=copy.deepcopy(raw)
                raw['acceleration_mps2']=min(raw['acceleration_mps2'],rear_accel_ceiling)
                raw['lateral_speed_mps']=0.
                if raw!=requested:
                    folder=Path(self.settings['log_dir'])/'rear_following_guards';folder.mkdir(parents=True,exist_ok=True)
                    write_json(folder/(aid+'_'+str(round(observation['time_s'],6))+'.json'),
                        {'requested':requested,'applied':raw,'reason':'No acceleration to close the initial gap; keep original lane.'})
            commands.append(({k:raw[k] for k in ('actor_id','native_control')}
                if 'native_control' in raw else {k:raw[k] for k in ('actor_id','acceleration_mps2','lateral_speed_mps')}))
            client=self.agents[aid];chunk=getattr(client,'chunk',None) or {}
            self.peer_messages.append({'actor_id':aid,'time_s':observation['time_s'],
                'valid_until_s':observation['time_s']+observation['control_period_s'],
                'applied_control':copy.deepcopy(commands[-1]),
                'intention':chunk.get('reason',''),
                'remaining_proposed_controls':copy.deepcopy(chunk.get('controls',[])[getattr(client,'cursor',0):])})
        return {'schema_version':'actor.actions.v1','observation_id':observation['observation_id'],
                'valid_for_s':observation['control_period_s'],'actions':commands}


def metrics_for(samples, core, tier):
    selected=set(s['actor_id'] for s in core.multi_specs.values())
    pairs={aid:[] for aid in selected};peer_overlaps=[]
    for state in samples:
        ego=state['ego'];p=np.array(ego['position_xy_m']);h=np.array(ego['heading_xy'])
        bodies={a['actor_id']:body_polygon(a['position_xy_m'],a['heading_xy'],*a['dimensions_m'][:2])
                for a in state['actors'] if physical(a)}
        for a in state['actors']:
            aid=a['actor_id']
            if aid not in selected:continue
            pairs[aid].append({'time_s':state['time_s'],**pair_measure(p,h,ego['speed_mps'],[4.6,1.9],
                a['position_xy_m'],a['heading_xy'],a['speed_mps'],a['dimensions_m'][:2])})
            for bid,other in bodies.items():
                if bid==aid or (bid in selected and bid<aid):continue
                if bodies[aid].intersects(other) and bodies[aid].intersection(other).area>1e-8:
                    peer_overlaps.append({'time_s':state['time_s'],'actor_id':aid,'other_actor_id':bid})
    events={aid:summarize_pairs(rows,RISK_PROFILES[tier]) for aid,rows in pairs.items()}
    count=sum(r['meaningful_interaction'] for r in events.values())
    return {'schema_version':'scenario.ws_metrics.v1','duration_s':samples[-1]['time_s'],
        'initial_ego_speed_mps':samples[0]['ego']['speed_mps'],
        'final_ego_speed_mps':samples[-1]['ego']['speed_mps'],
        'maximum_brake_mps2':max([0.]+[-r.get('action',{}).get('acceleration_mps2',0.) for r in samples]),
        'per_event_actor':events,'meaningful_event_count':count,
        'pressure_observed':count>=2,'non_ego_overlap':bool(peer_overlaps),
        'non_ego_overlap_samples':peer_overlaps,'collision_records':copy.deepcopy(core.collisions),
        'human_review':'pending_review','front_rendered':False,
        'policy_input':'privileged current/past World Scenario, not monocular RGB',
        'selection':'review_candidate' if count>=2 and not peer_overlaps else 'weak_or_invalid',
        'note':'One stochastic WS rollout. TTC uses constant velocity; no rigid-body impact response. Not evidence of mainstream policy failure.'}


def run_ws(config, dest, *, tier='hard', ego_agent=None, actor_agent=None,resume_from=None,model=None,env_factory=None,
           actor_model=None,actor_config_prefix=None,ego_config_prefix=None):
    """Run without constructing GeneratedDrivingEnv or loading any WM settings."""
    from closed_loop.runtime.config import public_config
    from closed_loop.evaluation.extension_timing import require_complete_duration
    from closed_loop.evaluation.extension_models import DEFAULT_MODELS, ACTOR_CONFIG_PREFIX
    dest=Path(dest).resolve(); directory=dest/'ws_run'
    directory.mkdir(parents=True,exist_ok=False)
    cfg=copy.deepcopy(config);cfg.pop('_config_path',None)
    if resume_from is None:
        # A fresh rollout must not inherit legacy finite-difference yaw from
        # an older source case. Frozen replay never enters this code path.
        cfg['scenario'].update(ego_motion_model='smooth_v3',background_traffic_version=7,
                               road_height_version=1)
        if actor_agent is None:
            from closed_loop.simulation.timing import configure_generation, ACTOR_PERIOD_S
            configure_generation(cfg)
            cfg.setdefault('actor_agent',{}).setdefault('settings',{})['horizon_s']=ACTOR_PERIOD_S
    limit_ws_duration(cfg)
    write_json(dest/'config.json',cfg)
    original_settings=cfg.get('actor_agent',{}).get('settings',{})
    director_plan=copy.deepcopy(original_settings.get('experiment_brief') or original_settings.get('director',{}))
    if director_plan:director_plan['duration_s']=cfg['scenario']['duration_s']
    ego_policy=cfg.get('ws_observation',{}).get('ego_policy','vlm')
    cfg['agent']={'factory':('closed_loop.harness_runtime.harness_ego:create_ego' if ego_policy=='harness'
                            else 'closed_loop.simulation.world_scenario:create_ego'),'python_path':[],'environment':{},
        'settings':{'model':model or DEFAULT_MODELS['ego'],'config_prefix':ego_config_prefix or 'DRIVING',
                    'ego_policy':ego_policy,
                    'log_dir':str(directory/'ego_model_calls'),
                    'ego_view':cfg.get('ws_observation',{}).get('ego_view','bev'),
                    'cruise_speed_mps':cfg['scenario']['initial_speed_mps']}}
    rear_delays=copy.deepcopy(original_settings.get('rear_delays_s',{}))
    if original_settings.get('pressure_profile')=='rear_pressure':
        rear_delays[original_settings['added_actor_id']]=original_settings['rear_response_delay_s']
    cfg['actor_agent']={'enabled':True,'factory':'closed_loop.simulation.world_scenario:create_actors',
        'settings':{'model':actor_model or model or DEFAULT_MODELS['actor'],
                    'config_prefix':actor_config_prefix or ('DRIVING' if model=='gpt-6-astra' else ACTOR_CONFIG_PREFIX),
                    'log_dir':str(directory/'actor_model_calls'),
                    'horizon_s':original_settings.get('horizon_s',.5),
                    'policy_mode':'ws_adversarial',
                    'actor_policy':original_settings.get('actor_policy','chunk'),
                    'native_adv_assignment':copy.deepcopy(original_settings.get('native_adv_assignment',{})),
                    'interaction_factor':copy.deepcopy(original_settings.get('interaction_factor',{})),
                    'duration_s':cfg['scenario']['duration_s'],'max_output_tokens':5000,
                    'benchmark_allow_risky_maneuvers':True,'rear_delays_s':rear_delays,
                    'rear_followers':copy.deepcopy(original_settings.get('rear_followers',{})),
                    'experiment_brief':director_plan}}
    cfg['output'].update(directory=str(directory),video=False)
    if getattr(ego_agent,'policy_metadata',None):
        cfg['agent']['factory']='closed_loop.development.development_policy:create_policy'
        cfg['agent']['settings'].update(model=ego_agent.policy_metadata['name'],
            policy_metadata=copy.deepcopy(ego_agent.policy_metadata))
    # Retain the original WM specification for deferred rendering; never import
    # its factory, resolve its executable, or validate its checkpoint here.
    public=public_config(cfg)
    public['actor_agent']['settings']['max_output_tokens']=cfg['actor_agent']['settings']['max_output_tokens']
    write_json(dest/'config_ws.json',public)
    env=(env_factory(cfg['scenario'],directory,ego_view=cfg['agent']['settings']['ego_view'])
        if env_factory else WorldScenarioEnv(cfg['scenario'],directory,resume_episode=resume_from,
            ego_view=cfg['agent']['settings']['ego_view']))
    env.ego_policy=ego_policy
    if ego_agent is not None:agent=ego_agent
    elif ego_policy=='harness':
        from closed_loop.harness_runtime.harness_ego import HarnessEgo
        agent=HarnessEgo(cfg['agent']['settings'])
    else:agent=WSEgoAgent(cfg['agent']['settings'])
    if callable(getattr(agent,'bind_environment',None)):agent.bind_environment(env)
    if actor_agent is not None:
        actors=actor_agent
    elif cfg.get('live_director',{}).get('enabled'):
        from closed_loop.director.live_director import LiveDirectorActors
        actors=LiveDirectorActors(cfg['actor_agent']['settings'],cfg['live_director'])
    else:
        actors=WSActorAgent(cfg['actor_agent']['settings'])
    if callable(getattr(actors,'bind_environment',None)):actors.bind_environment(env)
    def progress(observation,info):
        print(f'WS t={observation["time_s"]:.2f}/{env.config.duration_s:.2f}s',flush=True)
        write_json(directory/'progress.json',{'time_s':observation['time_s'],
            'target_duration_s':env.config.duration_s})
    runner=AgentRunner(env,agent,actor_agent=actors,observation_dir=directory/'observations',on_step=progress)
    try:
        result=runner.run(max_steps=cfg['output'].get('max_steps'))
        route_completed=(env.ego_view=='front_geometry' and env.core.truncated and
            env.core.ego_s>=float(env.core.route_s[-1])-1e-6)
        if not route_completed:
            require_complete_duration(env.time_s,cfg['scenario']['duration_s'],stage='WS rollout')
    except BaseException as error:
        write_json(directory/'run_status.json',{'status':'failed','error':str(error),'time_s':env.time_s})
        raise
    finally:
        env.save_episode(directory)
        write_json(directory/'agent_trace.json',{'receipts':runner.receipts})
        write_json(directory/'trajectory_30hz.json',env.samples)
        env.close()
        if callable(getattr(agent,'close',None)):agent.close()
    _,verification=replay_episode(directory/'episode.json')
    write_json(directory/'numeric_replay.json',verification)
    env.export()
    metrics=metrics_for(env.samples,env.core,tier)
    from closed_loop.simulation.ws_intervention import assess_interventions,attach_criticality
    if cfg.get('development_trial'):
        metrics['action_criticality']={'status':'not_run_paired_development_trial'}
        if cfg.get('live_director',{}).get('enabled'):
            metrics['live_director_updates']=getattr(actors,'revisions',[])
    elif cfg.get('live_director',{}).get('enabled'):
        # Old intervention probes assume an immutable actor roster. Keep actual
        # per-actor measurements; do not mislabel a stale-roster counterfactual.
        metrics['action_criticality']={'status':'not_run_dynamic_actor_roster'}
        metrics['live_director_updates']=getattr(actors,'revisions',[])
    elif cfg['actor_agent']['settings']['actor_policy']=='native_adv_mix':
        metrics['action_criticality']={'status':'not_run_native_adversarial_actor'}
    else:
        metrics=attach_criticality(metrics,assess_interventions(directory/'episode.json',tier=tier))
    metrics.update(numeric_replay=verification,models={'ego':cfg['agent']['settings']['model'],
        'actor':cfg['actor_agent']['settings']['model']},all_event_actors_online=True,
        world_model_calls=0)
    metrics['timing_protocol']=dict(control_period_s=env.config.dt_s,
        physics_period_s=env.config.physics_dt_s,
        harness_replan=('original action duration, replan at first control tick after expiry'
            if abs(env.config.dt_s-8/30)<1e-9 else 'original action duration, rounded up to complete control ticks'),
        ordinary_actor_replan_period_s=cfg['actor_agent']['settings']['horizon_s'],
        director_period_s=cfg.get('live_director',{}).get('period_s'),
        policy_inference_pauses_simulation=True)
    metrics['actor_policy']=cfg['actor_agent']['settings']['actor_policy']
    factor=copy.deepcopy(original_settings.get('interaction_factor',{}))
    if factor:
        native_clients=[a for a in getattr(actors,'agents',{}).values() if hasattr(a,'provenance')]
        factor.update(actual_executed=bool(native_clients) and any('native_actor_states' in r for r in env.core.records[1:]),
            actors=[a.provenance for a in native_clients])
        factor['actor_ids']=list(dict.fromkeys([factor.get('actor_id')]+[
            a.provenance['actor_id'] for a in native_clients])) if native_clients else []
        metrics['interaction_factor']=factor
        write_json(dest/'interaction_factor.json',factor)
    metrics['ego_policy']=ego_policy
    if cfg.get('live_director',{}).get('enabled'):
        metrics['models']['director']=cfg['live_director'].get('model','gpt-6-astra')
    if env.front_renderer:
        metrics.update(policy_input='geometric FRONT history + ego proprioception + navigation',
            ego_view='front_geometry',actor_director_input='privileged WS',
            front_geometry_rendered=True,planned_duration_s=cfg['scenario']['duration_s'],
            rollout_status='route_complete' if route_completed and env.time_s<cfg['scenario']['duration_s']-1e-8 else 'completed')
    if ego_policy=='harness':
        from closed_loop.harness_runtime.harness_ego import POLICY_INPUT
        metrics.update(policy_input=POLICY_INPUT,ego_api_calls=len(agent.decisions),
                       ego_view='harness_oracle',front_geometry_purpose='human_review')
    if getattr(agent,'policy_metadata',None):
        metrics.update(development_policy=agent.policy_metadata,
            policy_input=agent.policy_metadata['input'],ego_view='front_wide')
        metrics['models']['ego']=agent.policy_metadata['name']
    camera=getattr(env,'camera_env',None)
    if camera is not None:
        metrics['world_model_calls']=camera.calls
        metrics['development_camera']=copy.deepcopy(camera.ready)
    if actor_agent is not None and isinstance(actor_agent,FrozenActors):
        metrics.update(all_event_actors_online=False,actor_execution='recorded commands and Director updates; background reacts online')
        metrics['models']['actor']='recorded_controls'
    from closed_loop.rendering.ws_numeric_review import numeric_review
    review=numeric_review(metrics)
    metrics['numeric_review']=review
    write_json(dest/'numeric_review.json',review)
    if resume_from:
        source=Path(resume_from)
        old=json.loads(source.read_text())
        prior_path=source.parent.parent/'config_ws.json'
        prior=json.loads(prior_path.read_text()) if prior_path.is_file() else {}
        boundary=old['final_info']['time_s']
        metrics['resume']={'source_episode':str(source),'executed_prefix_replayed_and_verified':True}
        metrics['controller_segments']=[
            {'start_s':0.,'end_s':boundary,
             'ego_model':prior.get('agent',{}).get('settings',{}).get('model'),
             'actor_model':prior.get('actor_agent',{}).get('settings',{}).get('model'),
             'source_episode':str(source)},
            {'start_s':boundary,'end_s':env.time_s,
             'ego_model':metrics['models']['ego'],'actor_model':metrics['models']['actor']}]
    write_json(dest/'metrics.json',metrics)
    write_json(directory/'run_status.json',{'status':'completed','time_s':env.time_s,'steps':result['steps']})
    return metrics


def create_ego(settings):return WSEgoAgent(settings)
def create_actors(settings):return WSActorAgent(settings)


def frozen_actions(episode):
    """Actions are attached to the END record; schedule starts at the prior one."""
    return [{'start_s':a['time_s'],'end_s':b['time_s'],
             'ego_action':copy.deepcopy(b['action']['requested']),
             'actor_action':copy.deepcopy(b['actor_action'])}
            for a,b in zip(episode['records'],episode['records'][1:])]


class FrozenEgo:
    def __init__(self, entries):self.entries=entries
    def reset(self, metadata=None):pass
    def entry_at(self,time_s):
        if not self.entries:raise ValueError('recorded action schedule is empty')
        for entry in self.entries:
            if entry['start_s']-1e-7<=time_s<entry['end_s']-1e-7:return entry
        if abs(time_s-self.entries[-1]['end_s'])<=1e-7:return self.entries[-1]
        raise ValueError(f'recorded action schedule does not cover time {time_s:g}')
    def act(self, observation):
        entry=self.entry_at(observation['time_s'])
        result=copy.deepcopy(entry['ego_action']);result['observation_id']=observation['observation_id']
        return result


class FrozenActors(FrozenEgo):
    def act(self, observation):
        entry=self.entry_at(observation['time_s'])
        result=copy.deepcopy(entry['actor_action'])
        if result is None:return None
        result['observation_id']=observation['observation_id']
        if observation['time_s']>=entry['end_s']-1e-7:result.pop('director_update',None)
        return result


def render_frozen_ws(dest, output, *, wm_config=None, export_video=True):
    """Explicit second stage: generate RGB from exactly the reviewed WS actions.

    Calling this function is an explicit render request. The website separately
    checks the current review fingerprint before invoking its worker.
    """
    from closed_loop.simulation.environment import GeneratedDrivingEnv
    dest=Path(dest);output=Path(output);output.mkdir(parents=True,exist_ok=False)
    portable=dest/'portable_case'
    if (portable/'episode.json').exists():
        if (dest/'ws_run/episode.json').read_bytes()!=(portable/'episode.json').read_bytes():
            raise ValueError('source WS controls differ from the reviewed package')
    episode=json.loads((dest/'ws_run/episode.json').read_text())
    if (portable/'actor_composition.json').exists():
        if Path(episode['config']['composed_actor_plan_path']).read_bytes()!=(portable/'actor_composition.json').read_bytes():
            raise ValueError('source composition differs from the reviewed WS')
    if (portable/'initial_scene/bundle.json').exists():
        approved=json.loads((portable/'initial_scene/bundle.json').read_text())
        source=json.loads(Path(episode['config']['initial_bundle_path']).read_text())
        if any(approved[key]!=source[key] for key in ('state_sha256','navigation_sha256','map_geometry_sha256')):
            raise ValueError('source initial bundle differs from the reviewed WS')
    replay_core,verified=replay_episode(dest/'ws_run/episode.json')
    cfg=json.loads((dest/'config.json').read_text())
    # Keep the traffic initialization selected by exact replay for older WS.
    env=GeneratedDrivingEnv(asdict(replay_core.config),wm_config or cfg['world_model'],output)
    entries=frozen_actions(episode)
    runner=AgentRunner(env,FrozenEgo(entries),actor_agent=FrozenActors(entries),observation_dir=output/'observations')
    try:
        runner.run(max_steps=len(entries));env.save_episode(output)
        actual=json.loads((output/'episode.json').read_text())
        if len(actual['records'])!=len(episode['records']):raise ValueError('render replay truncated the WS')
        for a,b in zip(actual['records'],episode['records']):
            for key in ('time_s','npc_position_xy_m','npc_heading_xy','npc_speed_mps'):
                if not np.allclose(a[key],b[key],rtol=0,atol=1e-8):raise ValueError('render changed frozen WS: '+key)
            for key in a['ego']:
                if not np.allclose(a['ego'][key],b['ego'][key],rtol=0,atol=1e-8):raise ValueError('render changed ego: '+key)
        write_json(output/'ws_replay_verification.json',{'verified':True,'source_replay':verified,
            'source_episode_sha256':hashlib.sha256((dest/'ws_run/episode.json').read_bytes()).hexdigest(),
            'policy_calls':0,'actor_calls':0})
    finally:
        env.save_episode(output);env.close()
    if not export_video:return output
    # Encode cached RGB only. No second policy/actor run is involved in export.
    from closed_loop.rendering.scenario_preview import video_frames, export_scenario_video
    frames=video_frames(output,end_time_s=episode['final_info']['time_s'])
    first_folder,first_item,_=frames[0][1]
    first=cv2.imread(str(first_folder/first_item['image_path']))
    if first is None:raise ValueError('missing rendered RGB frame')
    writer=cv2.VideoWriter(str(output/'front_raw.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),30,
        (first.shape[1],first.shape[0]))
    try:
        if not writer.isOpened():raise RuntimeError('RGB writer failed')
        for _,(folder,item,_) in frames:
            image=cv2.imread(str(folder/item['image_path']))
            if image is None:raise ValueError('missing rendered RGB frame')
            writer.write(image)
    finally:writer.release()
    subprocess.run(['ffmpeg','-v','error','-y','-i',str(output/'front_raw.mp4'),'-an',
        '-c:v','libx264','-preset','fast','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',
        str(output/'front.mp4')],check=True)
    (output/'front_raw.mp4').unlink()
    export_scenario_video(output,output/'scenario_evolution.mp4',end_time_s=episode['final_info']['time_s'])
    return output
