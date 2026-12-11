"""Online OpenDWM adapter: render executed WS blocks, carry generated latents.

The model lives in its own installed Python environment and stays resident for
the session. No saved future Ego trajectory is read by this adapter.
"""
import copy
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image

from benchmark_interfaces import MultiViewObservation
from closed_loop.simulation.state_sampling import sample_executed_states
from closed_loop.runtime.artifacts import read,write



def resize_cameras(cameras,width=448,height=256):
    result=copy.deepcopy(cameras)
    for camera in result.values():
        k=np.asarray(camera['intrinsics_matrix'],dtype=float)
        k[0]*=width/camera['width_px'];k[1]*=height/camera['height_px']
        camera.update(width_px=width,height_px=height,intrinsics_matrix=k.tolist(),
            intrinsics=dict(fx_px=k[0,0],fy_px=k[1,1],cx_px=k[0,2],cy_px=k[1,2]))
    return result


class OpenDWMMultiView:
    generated=True
    name='opendwm_waymo5_online'
    block_mode=True
    camera_period_s=.05

    def __init__(self,settings=None):
        self.settings=settings or {};self.process=None;self.log=None

    def configure_cameras(self,cameras):return resize_cameras(cameras)

    def reset(self,metadata):
        self.close();self.metadata=metadata;self.physics=[];self.samples=[];self.window=0
        self.directory=Path(metadata['output_dir'])/'opendwm';self.directory.mkdir(parents=True,exist_ok=True)
        bundle=metadata['initial_bundle']
        self.base=dict(schema_version='opendwm.executed_ws.v1',case_id=metadata.get('case_id') or metadata['episode_id'],
            candidate_id=metadata['episode_id'],source_episode='online executed WS',source_sha256='',
            camera_profile=metadata['camera_profile'],fps=20,
            geometry=read(bundle['map_geometry_path'])['geometry'],
            description=read(bundle['state_path']).get('scene_description','A driving scene.'))
        if not self.settings.get('model_root'):
            raise ValueError('OpenDWM requires settings.model_root')
        root=Path(self.settings['model_root']).expanduser().resolve()
        python=Path(self.settings.get('python',root/'.venv/bin/python')).expanduser()
        config=Path(self.settings.get('config',Path(__file__).resolve().parents[2]/'configs/opendwm_scene.example.json')).expanduser()
        for label,path in [('worker Python',python),('scene config',config)]:
            if not path.is_file():
                raise FileNotFoundError(f'OpenDWM {label}: {path}')
        env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=str(self.settings.get('gpu',0)),
            DRIVEVERSE_OPENDWM_ROOT=str(root),OMP_NUM_THREADS='4',TOKENIZERS_PARALLELISM='false')
        self.log=(self.directory/'worker.log').open('w')
        self.process=subprocess.Popen([str(python.absolute()),
            str(Path(__file__).with_name('opendwm_worker.py')),'--root',str(root),
            '--config',str(config.resolve()),
            '--out',str(self.directory),'--gpu',str(self.settings.get('gpu',0)),
            '--seed',str(self.settings.get('seed',0))],stdin=subprocess.PIPE,stdout=subprocess.PIPE,
            stderr=self.log,text=True,bufsize=1,env=env)

    def next_control_period_s(self):
        if self.settings.get('decision_mode','4hz')=='full_chunk':return .9 if self.window==0 else .8
        return .25

    @staticmethod
    def observation(state,paths,cameras):
        return MultiViewObservation(float(state['time_s']),{name:dict(image_path=paths[name],
            time_s=float(state['time_s']),intrinsics=camera['intrinsics'],sensor_to_ego=camera['sensor_to_ego'])
            for name,camera in cameras.items()}, {}, {})

    def generate_block(self,executed_states,cameras):
        for state in executed_states:
            if not self.physics or state['time_s']>self.physics[-1]['time_s']+1e-9:
                self.physics.append(copy.deepcopy(state))
        if not self.samples:
            state=self.physics[0];paths={}
            for name,camera in cameras.items():
                path=self.directory/f'initial_{name}.png'
                with Image.open(camera['source_image_path']) as image:
                    image.convert('RGB').resize((448,256),Image.Resampling.BICUBIC).save(path)
                paths[name]=str(path.resolve())
            self.samples=[copy.deepcopy(state)]
            return [self.observation(state,paths,cameras)]
        sampled=sample_executed_states(self.physics,20)
        # A terminal contact can occur between camera ticks. Render that exact
        # endpoint as well; its true timestamp is kept in the exported video.
        if self.physics[-1]['time_s']>sampled[-1]['time_s']+1e-7:
            sampled.append(copy.deepcopy(self.physics[-1]))
        new=[state for state in sampled if state['time_s']>self.samples[-1]['time_s']+1e-7]
        if not new:raise ValueError('no new executed states for OpenDWM block')
        reference=1 if self.window==0 else 3
        states=self.samples[-reference:]+new
        if len(states)>19:raise ValueError('executed block exceeds OpenDWM temporal window')
        folder=self.directory/f'block_{self.window:03d}';folder.mkdir(parents=True,exist_ok=True)
        data=copy.deepcopy(self.base);data['states']=states
        data.update(reference_frames=reference,window=self.window,policy_closed_loop=True)
        write(folder/'executed_ws.json',data)
        command=dict(input=str(folder/'executed_ws.json'),out=str(folder))
        self.process.stdin.write(json.dumps(command)+'\n');self.process.stdin.flush()
        while True:
            line=self.process.stdout.readline()
            if not line:raise RuntimeError('OpenDWM worker exited; see '+str(self.directory/'worker.log'))
            if line.startswith('@@OPENDWM@@'):
                response=json.loads(line[len('@@OPENDWM@@'):]);break
            self.log.write(line);self.log.flush()
        if response['status']!='completed':raise RuntimeError('OpenDWM block failed: '+response['error_type'])
        frames=response['frames']
        if len(frames)!=len(new):raise ValueError('OpenDWM output count differs from executed camera states')
        self.samples.extend(new);self.window+=1
        return [self.observation(state,frame,cameras) for state,frame in zip(new,frames)]

    def close(self):
        if self.process:
            if self.process.poll() is None:
                self.process.stdin.close()
                try:self.process.wait(timeout=20)
                except subprocess.TimeoutExpired:self.process.kill();self.process.wait()
            self.process.stdout.close();self.process=None
        if self.log:self.log.close();self.log=None


def create_world_model(settings):return OpenDWMMultiView(settings)
