"""Causal multi-camera closed loop with online or explicitly replayed Actors.

Policy receives calibrated images, own state and navigation. Only the renderer
receives executed actor states. Offline OpenDWM video is never used as feedback.
"""
import copy
from dataclasses import asdict
from fractions import Fraction
from hashlib import sha256
import math
from pathlib import Path
import time

import cv2
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from benchmark_interfaces import MultiViewObservation
from closed_loop.runtime.artifacts import write
from closed_loop.runtime.artifacts import read, now
from closed_loop.evaluation.results import completion, ego_contact

WAYMO_VIEWS=['side_left','front_left','front','front_right','side_right']


def cameras_from_profile(profile,width=448):
    result={}
    for name in profile['camera_order']:
        original=profile['calibration'][name];camera=name.removeprefix('CAM_').lower()
        k=np.array(original['intrin'],dtype=float)
        sensor=np.array(original['extrin'],dtype=float)
        size=np.array(original['native_size'],dtype=float)
        if (camera in result or k.shape!=(3,3) or sensor.shape!=(4,4) or size.shape!=(2,)
                or not all(np.isfinite(value).all() for value in (k,sensor,size))
                or min(size)<=0 or k[0,0]<=0 or k[1,1]<=0):
            raise ValueError('invalid or duplicate calibration for '+name)
        height=round(original['native_size'][1]*width/original['native_size'][0]/2)*2
        # Retain each camera's actual aspect/FOV.
        k[0]*=width/original['native_size'][0];k[1]*=height/original['native_size'][1]
        result[camera]=dict(view=camera,width_px=width,height_px=height,
            intrinsics=dict(fx_px=k[0,0],fy_px=k[1,1],cx_px=k[0,2],cy_px=k[1,2]),
            intrinsics_matrix=k.tolist(),sensor_to_ego=dict(translation_xyz_m=sensor[:3,3].tolist(),
                orientation_xyzw=Rotation.from_matrix(sensor[:3,:3]).as_quat().tolist()),
            sensor_to_ego_matrix=sensor.tolist(),source_image_path=original['rgb'])
    return result


def load_camera_profile(path, requested):
    """Resolve the camera rig and portable first-frame paths for a case."""
    path = Path(path)
    profile = read(path)
    for calibration in profile['calibration'].values():
        if calibration.get('rgb'):
            rgb = Path(calibration['rgb'])
            local_rgb = path.parent / rgb
            if not rgb.is_absolute() and (local_rgb.is_file() or not rgb.is_file()):
                calibration['rgb'] = str(local_rgb)
    cameras = cameras_from_profile(profile)
    missing = set(requested) - cameras.keys()
    if missing:
        raise ValueError('case camera profile is missing requested views: ' + ', '.join(sorted(missing)))
    return profile, {name: cameras[name] for name in requested}


def block_period(world_model):
    period = world_model.next_control_period_s()
    if isinstance(period, bool) or not isinstance(period, (int, float)) or not math.isfinite(period) or period <= 0:
        raise ValueError('world model next_control_period_s() must return a positive finite duration')
    return period


class GeometricWorldModel:
    """Real multi-camera geometry for integration checks; no learned model."""
    generated=False
    name='waymo5_geometry'

    def __init__(self,settings=None):pass

    def reset(self,metadata):
        from closed_loop.rendering.ws_front import PreparedWaymoMap
        self.renderer=PreparedWaymoMap({'initial_bundle':metadata['initial_bundle']})
        self.directory=Path(metadata['output_dir'])/'geometry';self.directory.mkdir(parents=True,exist_ok=True)

    def generate(self,executed_states,cameras):
        state=executed_states[-1];views={}
        for camera,calibration in cameras.items():
            visible=copy.deepcopy(state);visible['camera']=calibration
            for actor in visible['actors']:actor['conditioning_eligible']=True
            rgb=self.renderer.render_one(visible)
            path=self.directory/f"{round(state['time_s']*1e6):09d}_{camera}.png"
            Image.fromarray(rgb).save(path)
            views[camera]=dict(image_path=str(path.resolve()),time_s=state['time_s'],
                intrinsics=calibration['intrinsics'],sensor_to_ego=calibration['sensor_to_ego'])
        return MultiViewObservation(state['time_s'],views,{}, {})

    def close(self):pass


class DiagnosticPolicy:
    """Explicitly labelled plumbing probe. Never used for case qualification."""
    diagnostic=True

    def __init__(self,settings=None):self.settings=settings or {}
    def reset(self,metadata):pass
    def act(self,observation):
        return dict(schema_version='driving.action.v1',observation_id=observation.observation_id,
            valid_for_s=observation.control_period_s,
            acceleration_mps2=float(self.settings.get('acceleration_mps2',0.)),lateral_speed_mps=0.)
    def close(self):pass


def create_geometry(settings):return GeometricWorldModel(settings)
def create_diagnostic_policy(settings):return DiagnosticPolicy(settings)


def write_timed_video(path,frames,times,*,end_time_s=None):
    """Encode actual observation intervals, including a partial final step."""
    try:
        import av
    except ImportError:
        import subprocess
        dt = max(1e-3, (times[1] - times[0]) if len(times) > 1 else 0.1)
        fps = max(1.0, round(1.0 / dt, 4))
        h, w = frames[0].shape[:2]
        proc = subprocess.Popen(
            ['ffmpeg', '-y', '-f', 'rawvideo', '-vcodec', 'rawvideo', '-s', f'{w}x{h}',
             '-pix_fmt', 'bgr24', '-r', str(fps), '-i', '-', '-an', '-vcodec', 'libx264',
             '-pix_fmt', 'yuv420p', '-crf', '19', '-preset', 'fast', '-movflags', '+faststart', str(path)],
            stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for frame in frames:
            proc.stdin.write(frame.tobytes())
        proc.stdin.close()
        if proc.wait() != 0:
            raise RuntimeError(f'ffmpeg failed encoding {path}')
        return
    clock=Fraction(1,1000000)
    ticks=[round(t*1000000) for t in times]
    # A collision may leave only the source frame, or occur between camera
    # samples. Hold the last available image until the actual stop time;
    # this is encoding, with no additional world-model inference.
    if end_time_s is not None and round(end_time_s*1000000)>ticks[-1]:
        ticks.append(round(end_time_s*1000000))
    durations={ticks[i]:ticks[i+1]-ticks[i] for i in range(len(ticks)-1)}
    with av.open(str(path),'w') as container:
        stream=container.add_stream('libx264',rate=Fraction(1000000,ticks[1]-ticks[0]).limit_denominator(10000))
        stream.width=frames[0].shape[1];stream.height=frames[0].shape[0];stream.pix_fmt='yuv420p'
        stream.time_base=clock;stream.codec_context.time_base=clock
        stream.codec_context.thread_count=2;stream.options={'crf':'19','preset':'fast','bf':'0'}
        def mux(packet):
            tick=round(packet.pts*packet.time_base/clock)
            packet.duration=round(durations[tick]*clock/packet.time_base)
            container.mux(packet)
        for frame,tick in zip(frames,ticks[:-1]):
            value=av.VideoFrame.from_ndarray(frame,format='bgr24');value.pts=tick;value.time_base=clock
            for packet in stream.encode(value):mux(packet)
        for packet in stream.encode():mux(packet)


def evaluate_case(request,policy,world_model):
    from closed_loop.simulation.driving_replay import replay_environment
    from closed_loop.simulation.interactive_env import InteractiveConfig,create_interactive_env
    from closed_loop.simulation.rollout_inputs import evaluation_scenario,recorded_actors
    from closed_loop.agents.driving_contract import normalize_agent_action
    from closed_loop.evaluation.benchmark_ego_impairments import EvaluationEgoDebuff,configure_scenario

    manifest=request['case'];source=Path(manifest['source_episode']);saved=read(source)
    actor_mode=request.get('actor_mode','online')
    if actor_mode not in ('online','recorded'):raise ValueError('actor_mode must be online or recorded')
    original=replay_environment(saved,episode_path=source)
    scenario,adjustments=evaluation_scenario(original,saved)
    initialization=manifest.get('evaluation_initialization') or {}
    if initialization.get('initial_speed_mps') is not None:
        speed=float(initialization['initial_speed_mps'])
        adjustments['initial_speed_mps']=dict(source=original.ego_speed,evaluation=speed,
            reason=initialization.get('reason','evaluation-specific initial speed'))
        scenario['initial_speed_mps']=speed
    # Generation fixtures can deliberately keep running after contact. Formal
    # evaluation always stops on Ego contact, while peer contacts stay logged.
    scenario.update(benchmark_continue_after_collision=False,benchmark_ego_collision_only=True)
    adjustments['collision_termination']='Ego contact: stop physics, policy and world-model inference'
    debuff=copy.deepcopy(manifest.get('ego_debuff'))
    configure_scenario(scenario,debuff)
    if debuff:adjustments['ego_debuff']=debuff
    scenario_path=scenario.pop('path',None)
    scenario.update(observation_view=None,observation_views=())
    timing=request.get('timing') or {}
    policy_period=float(timing.get('policy_period_s',scenario['dt_s']))
    camera_period=float(timing.get('camera_period_s',policy_period))
    refined_timing=bool(actor_mode=='online' or timing or getattr(world_model,'block_mode',False) or
        debuff and debuff['kind']=='control_latency')
    if refined_timing:
        # Independent camera/policy clocks, while recorded Actor boundaries
        # remain exactly on their saved timestamps (e.g. 8/30 seconds).
        scenario.update(dt_s=float(timing.get('physics_period_s',1/60)),
            physics_dt_s=float(timing.get('physics_period_s',1/60)))
        adjustments['multiview_timing']=dict(policy_period_s=policy_period,camera_period_s=camera_period,
            actor_commands='original recorded timestamps; no 2 Hz resampling of historical fixtures',
            native_actor_dynamics='unchanged calibrated 20 Hz endpoints')
    if request.get('duration_s') is not None:
        scenario['duration_s']=min(float(request['duration_s']),scenario['duration_s'])
    core=create_interactive_env(InteractiveConfig(**scenario),scenario_path=scenario_path)
    core.reset()
    directory=Path(request['output_dir']);directory.mkdir(parents=True,exist_ok=True)
    if actor_mode=='online':
        from closed_loop.evaluation.benchmark_actors import OnlineBenchmarkActors
        actors=OnlineBenchmarkActors(saved,core,source,directory,request.get('actor_settings'),
            original_source=manifest.get('original_source_episode'))
        adjustments['multiview_timing']['actor_commands']='online decisions on independent Actor clock'
    else:
        actors=recorded_actors(saved,core,horizon_s=scenario['duration_s'])
    actors.reset(core.interface_metadata())
    actor_protocol=copy.deepcopy(getattr(actors,'protocol',dict(mode=actor_mode,
        director='saved revisions',controls='saved timestamped Actor commands')))
    requested=request.get('views') or WAYMO_VIEWS
    profile,cameras=load_camera_profile(manifest['multiview_camera_profile'],requested)
    if callable(getattr(world_model,'configure_cameras',None)):
        cameras=world_model.configure_cameras(cameras)
    block_mode=bool(getattr(world_model,'block_mode',False))
    if block_mode:
        camera_period=world_model.camera_period_s
        scenario_timing='executed blocks; decision only after generated endpoint is available'
        adjustments['block_timing']=scenario_timing
    directory=Path(request['output_dir']);directory.mkdir(parents=True,exist_ok=True)
    impairment=EvaluationEgoDebuff(debuff,directory)
    metadata=dict(schema_version='multiview.session.v1',episode_id=core.episode_id,
        camera_order=requested,cameras=cameras,control_period_s=policy_period,camera_period_s=camera_period,
        physics_period_s=core.config.physics_dt_s,initial_bundle=core.bundle,
        output_dir=str(directory.resolve()),source_first_frames={k:v['source_image_path'] for k,v in cameras.items()},
        observation_contract='synchronized current/past camera pixels + ego proprioception + navigation',
        generated=bool(getattr(world_model,'generated',True)))
    metadata['camera_profile']=profile
    metadata.update(case_id=manifest.get('id'),source_episode=str(source.resolve()),ego_debuff=debuff)
    metadata['actor_protocol']=actor_protocol
    world_model.reset(copy.deepcopy(metadata))
    if block_mode:
        policy_period=block_period(world_model)
        metadata['control_period_s']=policy_period
        adjustments['multiview_timing'].update(policy_period_s=policy_period,camera_period_s=camera_period)
    policy_metadata={k:copy.deepcopy(metadata[k]) for k in
        ('schema_version','episode_id','camera_order','cameras','control_period_s','camera_period_s','physics_period_s','observation_contract','generated')}
    policy_metadata['limits']=copy.deepcopy(core.interface_metadata()['limits'])
    policy_metadata['output_dir']=str(directory.resolve())
    policy_metadata['case_id']=manifest.get('evaluation_variant_of',manifest.get('id'))
    policy.reset(policy_metadata)
    observe_ego=getattr(policy,'observe_executed_ego',None)
    observe_camera=getattr(policy,'observe_camera',None)
    pending=[]
    native_records=[]
    previous_state=None
    impact_evidence=None
    def record_executed_state(env):
        nonlocal previous_state, impact_evidence
        state=env.world_state(None);pending.append(state)
        ego_fields=('route_s_m','position_xy_m','heading_xy','speed_mps')
        native_records.append(dict(time_s=state['time_s'],ego={k:state['ego'][k] for k in ego_fields}))
        if impact_evidence is None and previous_state is not None and env.collisions:
            contact=min((c for c in env.collisions if ego_contact(c)),key=lambda c:c['time_s'],default=None)
            if contact is not None:
                actor_id=contact['other_actor_id'] if contact.get('actor_id')=='ego' else contact['actor_id']
                records=[]
                for frame in (previous_state,state):
                    actor=next((a for a in frame['actors'] if a['actor_id']==actor_id),None)
                    records.append(dict(time_s=frame['time_s'],
                        actor_position_xy_m=actor['position_xy_m'] if actor is not None else None))
                impact_evidence=dict(actor_id=actor_id,contact_s=contact['time_s'],records=records)
        previous_state=state
        if callable(observe_ego):observe_ego(state['time_s'],copy.deepcopy(state['ego']))
    def deliver_camera(observation):
        delivered=impairment.deliver(observation)
        if callable(observe_camera):observe_camera(delivered.time_s,copy.deepcopy(delivered.views))
        return delivered
    record_executed_state(core)
    receipts=[];images={name:[] for name in cameras};image_times=[]
    started=time.monotonic();write(directory/'session.json',dict(metadata,runtime_adjustments=adjustments))
    diagnostic=bool(request.get('diagnostic') or getattr(policy,'diagnostic',False))
    camera_index=0;policy_index=0;action=None;last_entry=None;render_s=0.
    next_boundary=0.;policy_times=[]
    try:
        while True:
            # Check before rendering, including a partially executed WM chunk.
            # Natural completion still renders its terminal observation.
            if core.terminated:break
            current=core.observe()
            render_due=core.time_s>=(next_boundary if block_mode else camera_index*camera_period)-1e-8 or core.done
            if render_due:
                tick=time.monotonic()
                if block_mode:
                    batch=world_model.generate_block(copy.deepcopy(pending),copy.deepcopy(cameras))
                    if not batch:raise ValueError('block renderer returned no observations')
                    # Keep every generated 20 Hz image, including intermediate
                    # frames that never become a policy decision.
                    for item in batch[:-1]:
                        item.require_views(requested)
                        if item.time_s>core.time_s+1e-6:raise ValueError('renderer returned a past/future observation')
                        for name in cameras:
                            frame=cv2.imread(item.views[name]['image_path'])
                            if frame is None:raise ValueError('missing camera image: '+name)
                            images[name].append(frame)
                        image_times.append(item.time_s)
                        deliver_camera(item)
                        write(directory/'observations'/f'{len(image_times)-1:04d}.json',asdict(item))
                    observation=batch[-1]
                    policy_period=min(block_period(world_model),round(max(0.,core.config.duration_s-core.time_s),9))
                    next_boundary=core.time_s+policy_period
                else:
                    observation=world_model.generate(copy.deepcopy(pending),copy.deepcopy(cameras))
                pending=[]
                if isinstance(observation,dict):observation=MultiViewObservation(**observation)
                if abs(observation.time_s-core.time_s)>1e-6:raise ValueError('renderer returned a past/future observation')
                observation.require_views(requested)
                public_views={name:{k:copy.deepcopy(observation.views[name][k]) for k in
                    ('image_path','time_s','intrinsics','sensor_to_ego')} for name in cameras}
                public=MultiViewObservation(core.time_s,public_views,copy.deepcopy(current['ego']),
                    copy.deepcopy(current['navigation']),core.observation_id,policy_period)
                for name,view in public.views.items():
                    frame=cv2.imread(view['image_path'])
                    if frame is None:raise ValueError('missing camera image: '+name)
                    images[name].append(frame)
                image_times.append(core.time_s);camera_index+=1
                delivered_public=deliver_camera(public)
                write(directory/'observations'/f'{len(image_times)-1:04d}.json',asdict(public))
                render_s+=time.monotonic()-tick
            if core.done:break
            if (block_mode and render_due) or (not block_mode and core.time_s>=policy_index*policy_period-1e-8):
                if abs(public.time_s-core.time_s)>1e-7:raise ValueError('policy tick needs a synchronized camera sample')
                tick=time.monotonic();response=policy.act(delivered_public)
                action=normalize_agent_action(copy.deepcopy(response.get('action',response)),
                    expected_observation_id=core.observation_id,control_period_s=policy_period,require_envelope=True,
                    max_accel_mps2=core.config.max_accel_mps2,max_brake_mps2=core.config.max_brake_mps2,
                    max_lateral_speed_mps=core.config.max_lateral_speed_mps)
                receipts.append(dict(time_s=public.time_s,action=copy.deepcopy(action),renderer_wall_s=render_s,
                    policy_wall_s=time.monotonic()-tick));render_s=0.;policy_index+=1;policy_times.append(public.time_s)
                impairment.submit(action,core.time_s)
            actor_action=actors.act(current)
            if actor_action and refined_timing and actor_mode=='recorded':
                actor_action['valid_for_s']=core.config.dt_s
                actor_action.pop('valid_until_s',None)
                entry=actors.entry_at(core.time_s) if hasattr(actors,'entry_at') else None
                entry_key=entry['start_s'] if entry else None
                if entry_key==last_entry:actor_action.pop('director_update',None)
                last_entry=entry_key
            applied=impairment.command(core.time_s,core.observation_id,core.config.dt_s)
            core.step(applied,actor_action=actor_action,on_physics_step=record_executed_state)
            if not pending or abs(pending[-1]['time_s']-core.time_s)>1e-7:record_executed_state(core)
            write(directory/'progress.json',dict(status='running',time_s=core.time_s,duration_s=core.config.duration_s))
        episode_path=core.save_episode(directory/'ws_run')
        videos={}
        # Variable frame timestamps preserve the exact executed clock, including
        # an early contact or a short final step. Never stretch to a fixed FPS.
        for name,frames in images.items():
            path=directory/(name+'.mp4')
            write_timed_video(path,frames,image_times,end_time_s=core.time_s)
            videos[name]=str(path.resolve())
        final=core.info();progress=core.ego_s-saved['records'][0]['ego']['route_s_m']
        outcome=completion(dict(config=scenario,records=core.records,final_info=final,
            route_completed=bool(core.ego_s>=core.route_s[-1])))
        scoring_input=directory/'scoring_input.json'
        write(scoring_input,dict(schema_version='driveverse.scoring-input.v1',
            case_id=policy_metadata['case_id'],episode_id=core.episode_id,
            config=dict(sample_id=core.config.sample_id,duration_s=core.config.duration_s),
            records=native_records,impact_evidence=impact_evidence))
        result=dict(status='completed',purpose='integration_smoke' if diagnostic else 'policy_evaluation',
            episode_id=core.episode_id,route_complete=outcome['route_completed'],
            scoring_input_sha256=sha256(scoring_input.read_bytes()).hexdigest(),
            diagnostic=diagnostic,generated=metadata['generated'],world_model=getattr(world_model,'name',type(world_model).__name__),
            collision=outcome['collision'],completed=outcome['completed'],
            contacts=outcome['contacts'],non_ego_contacts=outcome['non_ego_contacts'],
            non_ego_collision=outcome['non_ego_collision'],any_collision=outcome['any_collision'],
            termination_reason='ego_collision' if outcome['collision'] else outcome['reason'],
            progress_m=progress,elapsed_s=core.time_s,wall_s=time.monotonic()-started,
            camera_order=requested,observation_times_s=image_times,decision_period_s=policy_period,camera_period_s=camera_period,
            videos=videos,episode=str(episode_path.resolve()),policy_receipts=receipts,finished_at=now())
        result.update(decision_times_s=policy_times,decision_periods_s=[r['action']['valid_for_s'] for r in receipts],
            block_mode=block_mode,terminal_render_wall_s=render_s,ego_debuff=debuff,
            evaluation_initialization=initialization,actor_protocol=actor_protocol,
            actor_decision_count=len(getattr(actors,'receipts',[])))
        if callable(getattr(actors,'summary',None)):result['online_actor_summary']=actors.summary()
        if block_mode:
            periods=[round(r['action']['valid_for_s'],8) for r in receipts]
            result['decision_period_s']=periods[0] if periods and len(set(periods))==1 else None
        result['success']=result['completed'] and not result['collision']
        write(directory/'result.json',result);write(directory/'progress.json',dict(status='completed',time_s=core.time_s))
        return result
    except Exception as error:
        write(directory/'result.json',dict(status='error',error_type=type(error).__name__,collision=None,completed=None,
            success=None,purpose='integration_smoke' if diagnostic else 'policy_evaluation',
            actor_protocol=actor_protocol,finished_at=now()))
        raise
    finally:
        if callable(getattr(actors,'close',None)):actors.close()
