"""Run development with online Actors and a separate Harness Ego reference."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import time

from closed_loop.runtime.artifacts import read, write
from closed_loop.runtime.config import read_runtime_json, replace_config_dir

SIMWAM_FACTORIES = {'closed_loop.model_adapters.simwam_development:create_policy',
                    'closed_loop.simwam_development:create_policy'}


def prepare(episode,gpu,*,actor_prefix='DV_ACTOR',harness_model='gpt-6-astra',harness_prefix='DRIVING',
            actor_model='gpt-6-luna',director_model='gpt-6-astra',director_prefix='DRIVING',
            policy_config=None,world_model_config=None,harness_only=False,trial_dir=None):
    episode = Path(episode).resolve()
    trial = Path(trial_dir).resolve() if trial_dir else episode / ('harness_test' if harness_only else 'dual_test')
    if not harness_only and (policy_config is None or world_model_config is None):
        raise ValueError('Paired development requires policy and world model configs')
    plan = episode / 'design/director_plan.json'
    config_path = episode / 'config.json'
    source_record = read(episode / 'source_design.json')
    if not all(p.is_file() for p in (plan, config_path)) or not source_record.get('directory'):
        raise ValueError('Provide a saved design episode containing source_design.json, config.json and design/director_plan.json')
    source = episode / source_record['directory']
    saved_plan = read(plan)
    if saved_plan.get('decision') == 'skip':
        raise ValueError(f'Director skipped this episode: {episode}')
    config = replace_config_dir(read(config_path), episode)
    scenario = config['scenario']
    for field in ('initial_bundle_path', 'composed_actor_plan_path'):
        if scenario.get(field):
            scenario[field] = str(episode / scenario[field])
    context = read(episode / 'design/director_context.json')
    from closed_loop.development.development import branch_config,camera_config
    if not harness_only:
        # Resolve path macros against the adapter's source file. Keep deployment
        # variables (which may carry secrets) symbolic in preparation artifacts.
        policy = read_runtime_json(policy_config, defer_environment=True)
        wm = camera_config(config, read_runtime_json(world_model_config, defer_environment=True))
    if trial_dir and trial.is_dir() and any(trial.iterdir()) and not (trial/'setting.json').is_file():
        raise ValueError(f'--out must be a new directory or an existing development trial: {trial}')
    setting=dict(candidate_id=saved_plan['candidate_id'],source=str(source.resolve()),
        design_sha256=hashlib.sha256(plan.read_bytes()).hexdigest(),
        actor_model=actor_model,actor_config_prefix=actor_prefix,
        director_model=director_model,director_config_prefix=director_prefix,
        harness_model=harness_model,harness_config_prefix=harness_prefix,
        actor_mode='online_both_branches',dynamic_director=True,
        policy_config=str(Path(policy_config).resolve()) if policy_config else None,
        world_model_config=str(Path(world_model_config).resolve()) if world_model_config else None,
        both_policies_always_tested=not harness_only,memory=False,gpu=gpu)
    if not harness_only:
        setting.update(policy_config_sha256=hashlib.sha256(Path(policy_config).read_bytes()).hexdigest(),
                       world_model_config_sha256=hashlib.sha256(Path(world_model_config).read_bytes()).hexdigest())
    if (trial/'setting.json').is_file() and any(trial.glob('*/development_outcome.json')):
        previous = read(trial/'setting.json')
        if any(previous[key] != value for key,value in setting.items() if key in previous):
            raise ValueError('the existing trial has outcomes from a different configuration; choose a new --out')
    trial.mkdir(parents=True,exist_ok=True)
    write(trial/'setting.json',setting)
    if not (trial/'status.json').exists():write(trial/'status.json',dict(stage='prepared',results={}))
    for name in (('harness',) if harness_only else ('simwam','harness')):
        branch=branch_config(config,trial/name,harness=name=='harness', source=source, actor_mode='online',
            event_balance_feedback=context.get('event_balance_feedback'))
        branch['actor_agent']['settings'].update(model=actor_model,config_prefix=actor_prefix)
        branch['live_director'].update(model=director_model,config_prefix=director_prefix)
        if config.get('live_director',{}).get('interaction_design_goal'):
            branch['live_director']['interaction_design_goal']=config['live_director']['interaction_design_goal']
        write(trial/name/'prepared_config.json',branch)
    if not harness_only:
        if policy.get('factory') in SIMWAM_FACTORIES:
            policy.setdefault('settings',{}).update(gpu=gpu,log_dir=str(trial/'simwam/policy_process'))
        wm.setdefault('environment',{})['CUDA_VISIBLE_DEVICES']=str(gpu)
        write(trial/'policy_settings.json',policy)
        write(trial/'world_model_config.json',wm)
    return trial


def evaluate(episode,gpu,*,retry_errors=False,actor_prefix='DV_ACTOR',
             harness_model='gpt-6-astra',harness_prefix='DRIVING',
             actor_model='gpt-6-luna',director_model='gpt-6-astra',director_prefix='DRIVING',
             policy_config=None,world_model_config=None,harness_only=False,trial_dir=None,export_review_videos=False):
    trial=prepare(episode,gpu,actor_prefix=actor_prefix,harness_model=harness_model,
        harness_prefix=harness_prefix,actor_model=actor_model,director_model=director_model,
        director_prefix=director_prefix,policy_config=policy_config,world_model_config=world_model_config,
        harness_only=harness_only,trial_dir=trial_dir)
    # Require the named Actor channel before starting a rollout.
    from closed_loop.agents.scenario_director import _config_value
    if not _config_value(actor_prefix+'_BASE_URL') or not _config_value(actor_prefix+'_API_KEY'):
        write(trial/'status.json',dict(stage='waiting_for_actor_configuration',results={}))
        raise RuntimeError(actor_prefix+' channel must be configured privately')
    from closed_loop.development.development import evaluate_branch
    from closed_loop.development.development_policy import create_policy
    results={};started=time.monotonic()
    for name in (('harness',) if harness_only else ('simwam','harness')):
        branch=trial/name
        if retry_errors and (branch/'development_outcome.json').exists() and read(branch/'development_outcome.json').get('reason')=='execution_error':
            archive=trial/'failed_attempts';archive.mkdir(exist_ok=True);i=1
            while (archive/f'{name}_{i:02d}').exists():i+=1
            config=read(branch/'prepared_config.json')
            shutil.move(str(branch),str(archive/f'{name}_{i:02d}'))
            branch.mkdir();write(branch/'prepared_config.json',config)
            composition=Path(config['scenario']['composed_actor_plan_path'])
            shutil.copyfile(archive/f'{name}_{i:02d}'/'actor_composition.json',composition)
        if (branch/'development_outcome.json').exists():
            results[name]=read(branch/'development_outcome.json');continue
        write(trial/'status.json',dict(stage='evaluating_'+name,results=results))
        wm=read_runtime_json(trial/'world_model_config.json') if name=='simwam' else None
        policy_settings=read_runtime_json(trial/'policy_settings.json') if name=='simwam' else {}
        policy=create_policy(policy_settings) if name=='simwam' else None
        try:
            result,metrics=evaluate_branch(read(branch/'prepared_config.json'),branch,
                policy=policy,wm_config=wm,
                actor_model=actor_model,actor_config_prefix=actor_prefix,
                ego_model=harness_model if name=='harness' else None,
                ego_config_prefix=harness_prefix if name=='harness' else None)
        finally:
            if policy:policy.close()
        results[name]=result
        print(json.dumps(dict(episode=str(episode),policy=name,result=result),ensure_ascii=False),flush=True)
        if policy_settings.get('factory') in SIMWAM_FACTORIES and metrics.get('development_camera',{}).get('generated'):
            from closed_loop.development.development_audit import audit
            try:audit(trial,export=export_review_videos)
            except Exception as error:
                write(trial/'closed_loop_audit.json',dict(status='error',error_type=type(error).__name__,error=str(error)))
        write(trial/'status.json',dict(stage=name+'_completed',results=results))
    write(trial/'status.json',dict(stage='completed',results=results,wall_s=round(time.monotonic()-started,1)))


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--episode', type=Path, required=True, help='Saved Director design directory')
    p.add_argument('--out', type=Path, help='Separate trial directory')
    p.add_argument('--gpu',type=int,default=0);p.add_argument('--prepare-only',action='store_true')
    p.add_argument('--export-review-videos',action='store_true',help='Encode review videos for a new SimWAM run')
    p.add_argument('--retry-errors',action='store_true')
    p.add_argument('--actor-prefix',default='DV_ACTOR'); p.add_argument('--actor-model',default='gpt-6-luna')
    p.add_argument('--director-prefix',default='DRIVING'); p.add_argument('--director-model',default='gpt-6-astra')
    p.add_argument('--harness-model',default='gpt-6-astra');p.add_argument('--harness-prefix',default='DRIVING')
    p.add_argument('--harness-only',action='store_true',help='Run the privileged WS reference alone')
    p.add_argument('--policy-config',type=Path,help='SimWAM runtime JSON')
    p.add_argument('--world-model-config',type=Path,help='OmniDreams runtime JSON')
    args=p.parse_args(argv); episode=args.episode.resolve()
    if args.export_review_videos and (args.prepare_only or args.harness_only):
        p.error('--export-review-videos requires a paired development run')
    if not args.harness_only and not (args.policy_config and args.world_model_config):
        p.error('paired development requires --policy-config and --world-model-config')
    deployment=dict(policy_config=args.policy_config,world_model_config=args.world_model_config,harness_only=args.harness_only,
                    trial_dir=args.out)
    roles=dict(actor_prefix=args.actor_prefix,actor_model=args.actor_model,director_prefix=args.director_prefix,director_model=args.director_model,harness_model=args.harness_model,harness_prefix=args.harness_prefix)
    if args.prepare_only:
        print(prepare(episode,args.gpu,**roles,**deployment));return
    from closed_loop.runtime.api_roles import configure_api_roles
    configure_api_roles(episode,**roles)
    evaluate(episode,args.gpu,retry_errors=args.retry_errors,export_review_videos=args.export_review_videos,**roles,**deployment)


if __name__=='__main__':main()
