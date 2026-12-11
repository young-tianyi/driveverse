"""Resolve portable paths and validate configuration without loading a GPU model."""
from __future__ import annotations
import copy
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys

ROOT = Path(__file__).resolve().parents[2]
SCHEMA = 'closed_loop.config.v1'


def read_runtime_json(path, *, defer_environment=False, environment=None):
    """Expand adapter paths and optionally defer shell variables until execution."""
    path = Path(path).resolve()
    raw = json.loads(path.read_text(encoding='utf-8'))
    values = dict(PROJECT_ROOT=str(ROOT), CONFIG_DIR=str(path.parent), PYTHON=sys.executable)
    if not defer_environment:
        values = {**os.environ, **(environment or {}), **values}
    def expand(value):
        if isinstance(value, str):
            def substitute(match):
                name = match.group(1)
                if name not in values or not values[name]:
                    if defer_environment:
                        return match.group(0)
                    raise ValueError(f'missing environment variable: {name}')
                return values[name]
            return re.sub(r'\$\{([A-Za-z_][A-Za-z0-9_]*)\}', substitute, value)
        if isinstance(value, dict): return {k:expand(v) for k,v in value.items()}
        if isinstance(value, list): return [expand(v) for v in value]
        return value
    return expand(raw)


def load_config(path):
    path = Path(path).resolve()
    config = read_runtime_json(path)
    allowed = {'schema_version','scenario','world_model','agent','actor_director','actor_agent','output','server','live_director','ws_observation','development_trial'}
    if set(config)-allowed or config.get('schema_version') != SCHEMA:
        raise ValueError('unsupported config schema or unknown top-level fields')
    def absolute(value):
        p = Path(value).expanduser()
        return str((ROOT/p).resolve() if not p.is_absolute() else p.resolve())
    wm = config['world_model']
    if wm.get('view','front_wide') != 'front_wide':
        raise ValueError('v1 supports exactly one front_wide stream')
    for field in ('width_px','height_px','history_frames'):
        value = wm.get(field, {'width_px':960,'height_px':540,'history_frames':8}[field])
        if isinstance(value,bool) or not isinstance(value,int) or value <= 0:
            raise ValueError(f'world_model.{field} must be a positive integer')
        wm[field] = value
    for field,default in [('condition_period_s',.1),('timeout_s',120.)]:
        value = wm.get(field,default)
        if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f'world_model.{field} must be positive and finite')
        wm[field] = value
    wm.setdefault('factory','closed_loop.model_adapters.backends:create_identity_backend')
    python = wm.get('python', sys.executable)
    # Do not dereference a venv's python symlink: the launcher uses its
    # location to find the worker's installed packages.
    wm['python'] = (os.path.abspath(ROOT / Path(python).expanduser())
                    if Path(python).is_absolute() or '/' in python or '\\' in python
                    else shutil.which(python))
    wm['python_path'] = [absolute(p) for p in wm.get('python_path',[])]
    wm['working_dir'] = absolute(wm.get('working_dir',str(ROOT)))
    wm.setdefault('settings',{})
    wm.setdefault('environment',{})
    if not isinstance(wm['environment'],dict):raise ValueError('world_model.environment must be an object')
    wm['required_paths'] = [absolute(p) for p in wm.get('required_paths',[])]
    scenario = config['scenario']
    if scenario.get('path'): scenario['path'] = absolute(scenario['path'])
    if scenario.get('initial_bundle_path'):scenario['initial_bundle_path']=absolute(scenario['initial_bundle_path'])
    if scenario.get('actor_intervention_plan_path'):scenario['actor_intervention_plan_path']=absolute(scenario['actor_intervention_plan_path'])
    if scenario.get('composed_actor_plan_path'):scenario['composed_actor_plan_path']=absolute(scenario['composed_actor_plan_path'])
    if config.get('actor_director',{}).get('plan_path'):
        config['actor_director']['plan_path']=absolute(config['actor_director']['plan_path'])
    config.setdefault('agent',{'factory':'demo'})
    config['agent'].setdefault('environment',{})
    config['agent']['python_path'] = [absolute(p) for p in config['agent'].get('python_path',[])]
    config.setdefault('output',{})
    if config['output'].get('directory'): config['output']['directory'] = absolute(config['output']['directory'])
    config.setdefault('server',{'host':'127.0.0.1','port':8766})
    config['_config_path'] = str(path)
    return config


def public_config(config):
    value = copy.deepcopy(config)
    def clean(node):
        if isinstance(node,dict):
            return {k:('[REDACTED]' if re.search(r'key|token|secret|password|authorization',k,re.I) else clean(v))
                    for k,v in node.items()}
        if isinstance(node,list):return [clean(v) for v in node]
        return node
    return clean(value)


def check_config(config):
    director=config.get('actor_director',{})
    if not isinstance(director,dict) or not isinstance(director.get('enabled',False),bool):
        raise ValueError('actor_director must be an object with boolean enabled')
    if director.get('enabled'):
        if config['scenario'].get('actor_control_enabled'):
            raise ValueError('actor_director and online actor control are mutually exclusive')
        if not config['scenario'].get('initial_bundle_path'):
            raise ValueError('actor director requires an initial bundle')
        if director.get('primitive','right_cutin')!='right_cutin':
            raise ValueError('actor director v1 supports right_cutin only')
        if director.get('plan_path') and not Path(director['plan_path']).is_file():
            raise ValueError('actor_director.plan_path does not exist')
    actor_agent=config.get('actor_agent',{})
    if actor_agent and (not isinstance(actor_agent,dict) or not isinstance(actor_agent.get('enabled'),bool)):
        raise ValueError('actor_agent must be an object with boolean enabled')
    if actor_agent.get('enabled') and not config['scenario'].get('actor_control_enabled'):
        raise ValueError('actor_agent requires scenario.actor_control_enabled')
    if config['scenario'].get('actor_control_enabled') and not actor_agent.get('enabled'):
        raise ValueError('scenario.actor_control_enabled requires an enabled actor_agent for run')
    wm = config['world_model']
    if wm.get('settings',{}).get('model_factory') in {
        'closed_loop.model_adapters.flashdreams_omnidream:load_model',
        'closed_loop.flashdreams_omnidream:load_model',
    }:
        from closed_loop.model_adapters.omnidream_initial_frame import preparation_blocks
        preparation_blocks(wm['settings'].get('initial_frame',{}))
    for name,path in [('world_model.python',wm['python']),('world_model.working_dir',wm['working_dir']),
                      *[('world_model.python_path',p) for p in wm['python_path']],
                      *[('world_model.required_paths',p) for p in wm['required_paths']],
                      *[('agent.python_path',p) for p in config['agent']['python_path']]]:
        if not path or not Path(path).exists():raise ValueError(f'{name} does not exist: {path}')
    if not os.access(wm['python'],os.X_OK):raise ValueError('world_model.python is not executable')
    for name in ('factory',):
        if ':' not in wm[name]:raise ValueError('world_model.factory must be module:factory')
    if config['scenario'].get('path') and not Path(config['scenario']['path']).is_file():
        raise ValueError('scenario.path does not exist')
    if wm['condition_period_s'] < config['scenario'].get('physics_dt_s',.025):
        raise ValueError('condition_period_s cannot be shorter than physics_dt_s')
    agent=config['agent']
    if not isinstance(agent.get('factory'),str):raise ValueError('agent.factory must be a string')
    if 'settings' in agent and not isinstance(agent['settings'],dict):raise ValueError('agent.settings must be an object')
    steps=config['output'].get('max_steps')
    if steps is not None and (isinstance(steps,bool) or not isinstance(steps,int) or steps <= 0):
        raise ValueError('output.max_steps must be a positive integer or null')
    return {'configuration':'valid','world_model_factory':wm['factory'],
            'model_execution':'not started; doctor --warmup tests the model contract'}


def replace_config_dir(value, directory):
    if isinstance(value, str):
        return value.replace('${CONFIG_DIR}', str(Path(directory).resolve()))
    if isinstance(value, dict):
        return {k: replace_config_dir(v, directory) for k, v in value.items()}
    if isinstance(value, list):
        return [replace_config_dir(v, directory) for v in value]
    return value
