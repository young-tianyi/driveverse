"""Policy and world-model contracts for the shared multi-camera evaluation loop."""
from dataclasses import dataclass
import importlib
import json
from pathlib import Path
from typing import Protocol
import uuid


@dataclass
class MultiViewObservation:
    time_s: float
    views: dict  # camera_id -> {image_path, time_s, intrinsics, sensor_to_ego}
    ego: dict
    navigation: dict
    observation_id: str = ''
    control_period_s: float = 0.

    def require_views(self, camera_ids):
        missing=set(camera_ids)-self.views.keys()
        if missing:raise ValueError('missing actual camera views: '+', '.join(sorted(missing)))
        for name in camera_ids:
            view=self.views[name]
            if abs(view['time_s']-self.time_s)>1e-6:raise ValueError('unsynchronized camera: '+name)
            if not view.get('intrinsics') or not view.get('sensor_to_ego'):raise ValueError('missing camera calibration: '+name)


class PolicyAdapter(Protocol):
    def reset(self, metadata: dict): ...
    def act(self, observation: MultiViewObservation) -> dict: ...
    def close(self): ...


class BenchmarkRunnerAdapter(PolicyAdapter,Protocol):
    def evaluate_case(self, request: dict, world_model: 'WorldModelAdapter') -> dict: ...


class WorldModelAdapter(Protocol):
    def reset(self, metadata: dict): ...
    def generate(self, executed_states: list, cameras: dict) -> MultiViewObservation: ...
    def close(self): ...


class BlockWorldModelAdapter(Protocol):
    """Optional temporal model interface used by the shared online runner.

    Return all new camera frames of the executed interval in time order.
    The final frame is the next policy observation. No future states may be
    invented, and previously generated frames are never overwritten.
    """
    block_mode: bool
    camera_period_s: float
    def reset(self, metadata: dict): ...
    def next_control_period_s(self) -> float: ...
    def generate_block(self, executed_states: list, cameras: dict) -> list[MultiViewObservation]: ...
    def close(self): ...


def resolve_factory(reference):
    module, name = reference.split(':', 1)
    factory = getattr(importlib.import_module(module), name)
    if not callable(factory):
        raise TypeError(f'{reference} must be callable')
    return factory


def load_adapter(definition, settings=None):
    return resolve_factory(definition['factory'])(
        settings if settings is not None else definition.get('settings', {}))


def prepare_run_request(root,listing,payload):
    from closed_loop.runtime.artifacts import write,now
    root=Path(root);cases={c['id']:c for c in listing['cases']}
    final=listing.get('ranking',{}).get('final_selection')
    ids=payload.get('case_ids') or (final['case_ids'] if final is not None else list(cases))
    if not ids or any(cid not in cases for cid in ids):raise ValueError('Select valid benchmark case IDs from the catalog')
    definitions={d['id']:d for d in listing['registry']['backends']}
    policy=definitions.get(payload.get('policy_id'));wm=definitions.get(payload.get('world_model_id'))
    if not policy or policy.get('kind')!='policy' or policy.get('role')!='benchmark':
        raise ValueError('Select a benchmark policy for evaluation; SimWAM is reserved for scenario development')
    if not wm or wm.get('kind')!='world_model':raise ValueError('Select a valid world model backend')
    ready=bool(policy.get('factory') and wm.get('factory'))
    required=set(policy.get('views',[]))
    missing_model_views=required-set(wm.get('views',[]))
    missing_source_views={cid:sorted(required-set(read_case.get('views',{}).get('available',[]))-
        set(read_case.get('views',{}).get('source_first_frames',[])))
        for cid in ids for read_case in [json.loads((root/'cases'/cid/'case.json').read_text())]}
    missing_source_views={k:v for k,v in missing_source_views.items() if v}
    run=dict(schema_version='benchmark.run.v1',id=uuid.uuid4().hex,created_at=now(),
        status='awaiting_adapter' if not ready else 'awaiting_views' if missing_model_views or missing_source_views else 'prepared',policy_id=policy['id'],world_model_id=wm['id'],
        policy=policy,world_model=wm,case_ids=ids,
        timing=payload.get('timing',policy.get('timing')),
        actor_mode=payload.get('actor_mode','online'),actor_settings=payload.get('actor_settings'),
        requested_views=policy.get('views',[]),
        missing_world_model_views=sorted(missing_model_views),missing_source_views=missing_source_views,
        cases=[dict(id=cid,manifest=str((root/'cases'/cid/'case.json').resolve()),
            evidence_signature=cases[cid]['review']['evidence_signature'],
            ego_debuff=json.loads((root/'cases'/cid/'case.json').read_text()).get('ego_debuff')) for cid in ids],
        result_contract=dict(collision='bool or null on error',completed='bool',success='completed and no Ego collision',
            contacts='list of executed contacts',videos='camera_id -> artifact path'),
        observation_contract='synchronized calibrated camera images + ego + navigation; no actor ground truth')
    write(root/'runs'/run['id']/'request.json',run)
    return run


def execute_prepared_run(directory):
    """An installed policy adapter supplies evaluate_case(request, world_model).

    It must provide the runtime integration and real requested views; no FRONT
    duplication or implicit monocular fallback is performed by this launcher.
    """
    from closed_loop.runtime.artifacts import read,write,now
    directory=Path(directory);request=read(directory/'request.json')
    if request['status'] not in ('prepared','awaiting_adapter'):raise ValueError('run already executed')
    if not request['policy'].get('factory') or not request['world_model'].get('factory'):
        raise ValueError('configure real policy and world-model factories in the request before execution')
    policy=None;wm=None
    try:
        request.update(status='running',started_at=now());write(directory/'request.json',request)
        policy=load_adapter(request['policy']);wm=load_adapter(request['world_model'])
        result=[]
        for case in request['cases']:
            manifest=read(case['manifest'])
            if not manifest.get('active'):raise ValueError('case has been withdrawn from the formal benchmark')
            if manifest['evidence_signature']!=case['evidence_signature']:raise ValueError('curated case changed after preparing run')
            if 'ego_debuff' in case:manifest=dict(manifest,ego_debuff=case['ego_debuff'])
            case_request=dict(case=manifest,views=request['requested_views'],
                output_dir=str(directory/case['id']),
                actor_protocol=('online Actor model on actual tested-Ego state; fixed case tasks/takeovers'
                    if request.get('actor_mode','online')=='online' else manifest['actor_protocol']),
                actor_mode=request.get('actor_mode','online'),actor_settings=request.get('actor_settings'),
                timing=request.get('timing'),stop_on_ego_collision=True)
            if callable(getattr(policy,'evaluate_case',None)):
                value=policy.evaluate_case(case_request,wm)
            else:
                from closed_loop.evaluation.multiview import evaluate_case
                value=evaluate_case(case_request,policy,wm)
            for key in ('collision','completed','success'):
                if key not in value:raise ValueError('adapter missing measured result '+key)
            result.append(dict(case_id=case['id'],**value));write(directory/'results.json',dict(results=result))
        request.update(status='completed',finished_at=now())
    except Exception as error:
        request.update(status='error',error_type=type(error).__name__,finished_at=now())
        write(directory/'request.json',request)
        raise
    finally:
        if policy:policy.close()
        if wm:wm.close()
    write(directory/'request.json',request)
    return result
