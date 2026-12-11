"""Unified run/doctor/serve entry points for single-stream model generation."""
from __future__ import annotations
import copy
from datetime import datetime
import importlib
import json
import os
from pathlib import Path
import shutil
import sys

from closed_loop.runtime.config import load_config, check_config, public_config, ROOT
from closed_loop.simulation.environment import GeneratedDrivingEnv, write_json
from closed_loop.agents.driving_agent import AgentRunner, make_agent
from closed_loop.simulation.driving_replay import replay_episode


def output_dir(config, override=None):
    directory=Path(override or config['output'].get('directory') or
                   ROOT/'output'/('closed_loop_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))).resolve()
    directory.mkdir(parents=True,exist_ok=True)
    if any(directory.iterdir()):raise ValueError(f'output directory must be empty: {directory}')
    return directory


def build_agent(config,directory):
    cfg=config['agent']
    for path in reversed(cfg['python_path']):sys.path.insert(0,path)
    for key,value in cfg['environment'].items():os.environ[key]=str(value)
    factory=cfg.get('factory','demo')
    if factory=='closed_loop.agents.vlm_driving_agent:create_agent':
        from closed_loop.agents.vlm_driving_agent import VLMDrivingAgent
        return VLMDrivingAgent(model=cfg.get('model'),log_dir=directory/'model_calls')
    if factory=='http-policy':
        from examples.http_policy_agent import HTTPPolicyAgent
        if not cfg.get('url'):raise ValueError('agent.url is required for http-policy')
        return HTTPPolicyAgent(cfg['url'],timeout_s=cfg.get('timeout_s',120.))
    if 'settings' in cfg:
        module,name=factory.split(':',1)
        return getattr(importlib.import_module(module),name)(cfg['settings'])
    return make_agent(factory)

def build_actor_agent(config,directory):
    cfg=config.get('actor_agent',{})
    if not cfg.get('enabled'): return None
    if cfg.get('factory','closed_loop.agents.vlm_actor_agent:create_agent')=='closed_loop.agents.vlm_actor_agent:create_agent':
        from closed_loop.agents.vlm_actor_agent import VLMActorAgent
        return VLMActorAgent(model=cfg.get('model'),log_dir=directory/'actor_model_calls',
                             instruction=cfg.get('instruction'),actor_type=cfg.get('actor_type','vehicle'))
    module,name=cfg['factory'].split(':',1)
    settings=copy.deepcopy(cfg.get('settings',{}))
    if cfg['factory']=='closed_loop.agents.composed_actor_agent:create_agent':
        settings['log_dir']=str(directory/'actor_model_calls')
    return getattr(importlib.import_module(module),name)(settings)


def run(config,directory):
    if config.get('actor_director',{}).get('enabled'):
        from closed_loop.simulation.interactive_env import InteractiveConfig,create_interactive_env
        from closed_loop.actors.actor_director import request_plan
        from closed_loop.director.actor_intervention import compile_plan
        settings=config['actor_director']
        if config['scenario'].get('actor_intervention_plan_path'):
            raise ValueError('use actor_director or scenario.actor_intervention_plan_path, not both')
        initial=dict(config['scenario']);scenario_path=initial.pop('path',None)
        initial['observation_view']=None;initial['observation_views']=()
        planning_env=create_interactive_env(InteractiveConfig(**initial),scenario_path=scenario_path)
        folder=directory/'actor_director';folder.mkdir()
        if settings.get('plan_path'):
            plan=compile_plan(json.loads(Path(settings['plan_path']).read_text()),planning_env)
            write_json(folder/'plan.json',plan)
        else:request_plan(planning_env,settings,folder)
        config=copy.deepcopy(config)
        config['scenario']['actor_intervention_plan_path']=str((folder/'plan.json').resolve())
    write_json(directory/'resolved_config.json',public_config(config))
    env=None;runner=None;result=None;error=None
    try:
        env=GeneratedDrivingEnv(config['scenario'],config['world_model'],directory)
        agent=build_agent(config,directory)
        # Explicit privileged controllers can use current numeric state for
        # dataset preview rollouts. Ordinary driving policies remain unchanged.
        if callable(getattr(agent,'bind_environment',None)):
            agent.bind_environment(env.core)
        actor_agent=build_actor_agent(config,directory)
        # Opt-in experiment controllers may use numeric rollouts to keep an
        # added NPC clear of the preserved actors. This hook is never forwarded
        # through the monocular ego policy adapter.
        if callable(getattr(actor_agent,'bind_environment',None)):
            actor_agent.bind_environment(env.core)
        runner=AgentRunner(env,agent,actor_agent=actor_agent,observation_dir=directory/'observations')
        result=runner.run(max_steps=config['output'].get('max_steps'))
    except BaseException as exc:
        error=f'{type(exc).__name__}: {exc}'
        raise
    finally:
        # Always retain partial numeric execution and exact delivered images.
        try:
            if env:
                env.save_episode(directory)
                write_json(directory/'agent_trace.json',{'schema_version':'driving.agent_trace.v1',
                    'agent':config['agent']['factory'],'interface':env.interface_metadata(),
                    'result':{k:v for k,v in result.items() if k!='receipts'} if result else None,
                    'receipts':runner.receipts if runner else []})
        except BaseException as exc:
            error=f'{type(exc).__name__}: {exc}'
            raise
        finally:
            try:
                write_json(directory/'run_status.json',{'schema_version':'closed_loop.run.v1',
                    'status':'failed' if error else 'postprocessing','stage':'execution', 'error':error,
                    'steps':len(env.core.records)-1 if env else 0,'directory':str(directory)})
            finally:
                if env:env.close()
    stage='numeric_replay'
    try:
        _,verification=replay_episode(directory/'episode.json')
        write_json(directory/'numeric_replay.json',verification)
        if config['output'].get('video',True):
            stage='preview'
            from closed_loop.rendering.preview import make_recorded_video
            make_recorded_video(directory)
    except BaseException as exc:
        write_json(directory/'run_status.json',{'schema_version':'closed_loop.run.v1',
            'status':'failed','stage':stage,'error':f'{type(exc).__name__}: {exc}',
            'steps':result['steps'],'directory':str(directory)})
        raise
    write_json(directory/'run_status.json',{'schema_version':'closed_loop.run.v1',
        'status':'completed','stage':'complete','error':None,
        'steps':result['steps'],'directory':str(directory)})
    return {'status':'completed','steps':result['steps'],'final':result['info'],
            'output':str(directory),'numeric_replay':verification}


def doctor(config,warmup=False,directory=None):
    report=check_config(config)
    # Load only CPU runtime/map for path validation.
    from closed_loop.simulation.interactive_env import InteractiveConfig,create_interactive_env
    scenario=dict(config['scenario']);scenario_path=scenario.pop('path',None)
    scenario['observation_view']=None;scenario['observation_views']=()
    env=create_interactive_env(InteractiveConfig(**scenario),scenario_path=scenario_path)
    report.update(sample=env.config.sample_id,scene_id=env._scene_id,npc_count=len(env._roster),
                  ffmpeg_available=bool(shutil.which('ffmpeg')))
    if config['output'].get('video',True) and not shutil.which('ffmpeg'):
        raise ValueError('ffmpeg is needed when output.video=true')
    if warmup:
        generated=GeneratedDrivingEnv(config['scenario'],config['world_model'],directory)
        try:
            observation,_=generated.reset()
            report['warmup']={'success':True,'observation_id':observation['observation_id'],
                              'time_s':observation['time_s'],'backend':observation['observation_backend']}
            report['model_execution']='reset and initial-frame generation verified; full episode not exercised'
        finally:generated.close()
    return report

