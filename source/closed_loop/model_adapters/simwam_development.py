"""Run SimWAM and the DriveVerse tracker in their own Python/CUDA process."""
import copy
import hashlib
import json
import os
import time
from pathlib import Path

from closed_loop.runtime.transport import ProcessBackend

OWN_FIELDS=('position_xy_m','heading_xy','route_s_m','lateral_offset_m','speed_mps')


def development_root(settings):
    root = settings.get('migration_root') or os.environ.get('DRIVEVERSE_DEVELOPMENT_ROOT')
    if not root:
        raise ValueError('set SimWAM settings.migration_root or DRIVEVERSE_DEVELOPMENT_ROOT')
    return Path(root).expanduser().resolve()


class SimWAMProcess:
    requires_ego_pose=True

    def __init__(self,settings):
        self.settings=copy.deepcopy(settings);self.backend=None

    def reset(self,metadata):
        root=development_root(self.settings)
        directory=Path(self.settings['log_dir']).resolve();directory.mkdir(parents=True,exist_ok=True)
        cache=directory/'cache'
        for name in ('extensions','triton'):(cache/name).mkdir(parents=True,exist_ok=True)
        gpu=str(self.settings.get('gpu',1))
        env=dict(CUDA_VISIBLE_DEVICES=gpu,SIMWAM_EVAL_GPU=gpu,HF_HUB_OFFLINE='1',
            TRANSFORMERS_OFFLINE='1',PYTHONNOUSERSITE='1',PYTHONDONTWRITEBYTECODE='1',
            CUDA_HOME='/usr/local/cuda-12.8',TORCH_CUDA_ARCH_LIST='8.0',
            CPATH='/usr/include/python3.10',
            OMP_NUM_THREADS='8',OPENBLAS_NUM_THREADS='8',MKL_NUM_THREADS='8',
            TORCH_EXTENSIONS_DIR=str(cache/'extensions'),TRITON_CACHE_DIR=str(cache/'triton'))
        env.update(self.settings.get('environment',{}))
        python_path=[]
        if self.settings.get('pipeline_root'):
            python_path=[str(Path(self.settings['pipeline_root'])/'src'),str(root/'repos/simwam')]
        self.backend=ProcessBackend(dict(python=self.settings.get('python',str(root/'envs/simwam/bin/python')),
            python_path=python_path,
            working_dir=str(directory),environment=env,
            factory='closed_loop.model_adapters.simwam_development:create_worker',
            settings={**self.settings, 'migration_root': str(root)},
            timeout_s=self.settings.get('timeout_s',900)),directory/'worker')
        started=time.perf_counter()
        result=self.backend.request('reset',metadata)
        (directory/'startup_timing.json').write_text(json.dumps({'reset_wall_s':time.perf_counter()-started}))
        return result

    def act(self,observation):
        return self.backend.request('generate',dict(operation='act',observation=observation))

    def record_execution(self,observation,info):
        return self.backend.request('generate',dict(operation='execution',
            observation={k:copy.deepcopy(observation[k]) for k in ('observation_id','time_s','ego','executed_motion_history') if k in observation},
            info={'execution_receipt':copy.deepcopy(info['execution_receipt'])}))

    def close(self):
        if self.backend:self.backend.close()


class SimWAMWorker:
    def __init__(self,settings):self.settings=settings;self.policy=None

    def reset(self,metadata):
        root=development_root(self.settings)
        if self.settings.get('pipeline_root'):
            from single_view_loop.plugins import create_simwam_policy
            adapter_dir=root/'repos/simwam'
            adapter_path=adapter_dir/'official_adapter.py'
            tracker_path=adapter_dir/'closed_loop_agent.py'
        else:
            from closed_loop.model_adapters.simwam import create_simwam_policy
            adapter_dir=Path(__file__).resolve().parent
            adapter_path=adapter_dir/'simwam_official.py'
            tracker_path=adapter_dir/'simwam_agent.py'
        route=metadata['navigation_static']
        self.directory=Path(self.settings['log_dir'])
        model_settings={k:v for k,v in self.settings.items()
            if k not in {'log_dir','gpu','timeout_s','pipeline_root','python','environment'}}
        model_settings.setdefault('migration_root',str(root))
        limits=metadata['limits']
        context=dict(run_dir=str(self.directory),route_xy_m=route['xy_m'],route_s_m=route['s_m'],
            limits=dict(max_acceleration_mps2=limits['acceleration_mps2'][1],
                max_braking_mps2=-limits['acceleration_mps2'][0],
                max_lateral_speed_mps=limits['lateral_speed_mps'][1],max_speed_mps=limits['speed_mps'][1]))
        self.policy=create_simwam_policy(model_settings,context)
        self.policy.reset(metadata)
        self.history_time=-1.
        checkpoint=read_json(self.directory/'policy/controller_trace.jsonl',first=True)
        variant=self.settings.get('checkpoint','rl').upper()
        path=Path(self.settings.get('checkpoint_path',root/'weights/simwam'/f'SimWAM-Waymo-{variant}.pt'))
        provenance=dict(checkpoint=str(path),checkpoint_bytes=path.stat().st_size,
            adapter_sha256=hashlib.sha256(adapter_path.read_bytes()).hexdigest(),
            tracker_sha256=hashlib.sha256(tracker_path.read_bytes()).hexdigest(),
            output='20 absolute ego XY waypoints in metres at 0.25s; current BGR/JPEG -> original RGB preprocessing',
            model_settings=model_settings,own_state_only=True,reset=checkpoint)
        (self.directory/'deployment.json').write_text(json.dumps(provenance,ensure_ascii=False,indent=2))
        return dict(ready=True,checkpoint=str(path))

    def generate(self,payload):
        observation=payload['observation']
        # Ingest physics states before the endpoint receipt, in time order.
        # They contain own executed motion only, never other agents or futures.
        for row in observation.get('executed_motion_history',[]):
            if row['time_s']>self.history_time+1e-9:
                self.policy.observe_executed_state(row['time_s'],row['ego'])
                self.history_time=row['time_s']
        if payload['operation']=='act':
            result=self.policy.act(observation)
        else:
            result=self.policy.record_execution(payload['observation'],payload['info'])
        self.history_time=observation['time_s']
        (self.directory/'policy/decisions.json').write_text(json.dumps(self.policy.records,ensure_ascii=False,indent=2))
        return result

    def close(self):
        if self.policy:self.policy.close()


def read_json(path,*,first=False):
    text=Path(path).read_text()
    return json.loads(text.splitlines()[0] if first else text)


def create_policy(settings):return SimWAMProcess(settings)
def create_worker(settings):return SimWAMWorker(settings)
