"""Prepare and run the two scenario development branches."""
import copy
from functools import partial
from pathlib import Path
import shutil

from closed_loop.runtime.artifacts import read
from closed_loop.simulation.environment import write_json
from closed_loop.evaluation.results import outcome


def branch_config(config,directory,*,harness,source,actor_mode,event_balance_feedback=None):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    cfg=copy.deepcopy(config)
    composition=directory/'actor_composition.json'
    shutil.copyfile(cfg['scenario']['composed_actor_plan_path'],composition)
    cfg['scenario']['composed_actor_plan_path']=str(composition.resolve())
    cfg['ws_observation']={'ego_view':'front_geometry','ego_policy':'harness' if harness else 'external'}
    cfg['development_trial']=True
    from closed_loop.simulation.timing import DIRECTOR_PERIOD_S
    cfg['live_director']=dict(enabled=harness or actor_mode=='online',period_s=DIRECTOR_PERIOD_S,
        model='gpt-6-astra',config_prefix='DRIVING',source=str(Path(source).resolve()))
    cfg['live_director']['event_balance_feedback']=copy.deepcopy(event_balance_feedback or {})
    return cfg


def evaluate_branch(config,directory,*,policy=None,wm_config=None,frozen_episode=None,
                    actor_model=None,actor_config_prefix=None,ego_model=None,ego_config_prefix=None):
    import time
    from closed_loop.simulation.world_scenario import run_ws
    from closed_loop.development.development_policy import camera_environment
    kwargs={}
    if actor_model is not None:kwargs['actor_model']=actor_model
    if actor_config_prefix is not None:kwargs['actor_config_prefix']=actor_config_prefix
    if ego_config_prefix is not None:kwargs['ego_config_prefix']=ego_config_prefix
    if policy is not None:
        kwargs.update(ego_agent=policy,env_factory=partial(camera_environment,wm_config=wm_config))
    if frozen_episode:
        from closed_loop.simulation.rollout_inputs import recorded_actors
        saved=read(frozen_episode)
        horizon=config['scenario']['duration_s']
        kwargs['actor_agent']=recorded_actors(saved,horizon_s=horizon)
        last_time=(saved.get('records') or [{}])[-1].get('time_s',0.)
        write_json(Path(directory)/'actor_replay.json',dict(source_episode=str(frozen_episode),
            source_end_s=last_time,target_horizon_s=horizon,
            final_command_tail_extended=horizon>last_time+1e-8,
            tail_behavior='Hold final recorded Actor controls; do not repeat one-shot Director updates. Native dynamics and physical contact checks remain active.'))
    started=time.monotonic()
    try:
        metrics=run_ws(config,directory,model=ego_model or 'gpt-6-astra',**kwargs)
        episode=read(Path(directory)/'ws_run/episode.json')
        episode['route_completed']=metrics.get('rollout_status')=='route_complete'
        result=outcome(episode)
        metrics['wall_time_s']=time.monotonic()-started
        metrics_path=Path(directory)/'metrics.json'
        write_json(metrics_path,metrics)
    except Exception as error:
        # API, image-generation and executor errors are not SimWAM failures.
        metrics=read(Path(directory)/'metrics.json')
        result=dict(status='unknown',reason='execution_error',error_type=type(error).__name__)
        from closed_loop.agents.scenario_director import DirectorAPIError
        if isinstance(error,DirectorAPIError):
            result['execution_issue']=dict(stage='policy_or_actor_api',http_status=error.status,
                kind='rate_limit' if error.status==429 else 'upstream_unavailable')
        elif isinstance(error,TimeoutError):
            result['execution_issue']=dict(stage='policy_or_actor_api',kind='request_timeout')
        elif 'No supported candidate prediction' in str(error):
            result['execution_issue']=dict(stage='native_actor_prediction',kind='no_supported_candidate')
        import traceback
        (Path(directory)/'development_error.log').write_text(traceback.format_exc())
    write_json(Path(directory)/'development_outcome.json',result)
    return result,metrics


def camera_config(config, deployment):
    camera=copy.deepcopy(config.get('world_model',{}))
    for name,value in (deployment or {}).items():
        if name in {'settings','environment'}:camera.setdefault(name,{}).update(copy.deepcopy(value))
        else:camera[name]=copy.deepcopy(value)
    for name in ('prompt','initial_frame'):
        if name in config.get('world_model',{}).get('settings',{}):
            camera.setdefault('settings',{})[name]=copy.deepcopy(config['world_model']['settings'][name])
    camera.setdefault('settings',{}).pop('reference_image_path',None)
    return camera
