"""Reuse Ego image faults and apply actuation delay on simulation seconds.

Delay is applied at physics ticks, independently of camera/Policy frequency.
Only the public Policy camera files change; clean world-model history does not.
"""
from collections import deque
import copy
from dataclasses import asdict
from pathlib import Path

import cv2

from closed_loop.evaluation.ego_impairments import transform_image,validate_sensor,sensor_active
from closed_loop.runtime.artifacts import write


def configure_scenario(scenario,debuff):
    if debuff and debuff['kind']=='reduced_braking':
        from closed_loop.simulation.interactive_env import InteractiveConfig
        scenario['max_brake_mps2']=min(scenario.get('max_brake_mps2',InteractiveConfig.max_brake_mps2),
            debuff['parameters']['max_brake_mps2'])


class EvaluationEgoDebuff:
    def __init__(self,debuff,directory):
        self.config=copy.deepcopy(debuff);self.directory=Path(directory)/'ego_impairments'
        self.queue=deque();self.current=None;self.source_time=None
        self.delay_s=float((debuff or {}).get('parameters',{}).get('delay_s',0.))
        self.sensor=copy.deepcopy((debuff or {}).get('parameters',{}).get('sensor'))
        self.cache={}
        if self.sensor:
            checked={k:v for k,v in self.sensor.items() if k!='views'}
            if checked['mode']=='freeze':checked['mode']='blackout'
            validate_sensor(checked)
        if debuff:
            self.directory.mkdir(parents=True,exist_ok=True)
            write(self.directory/'configuration.json',dict(debuff,delay_units='simulation_seconds',
                initial_delay_action='coast, zero lateral speed',world_model_history_modified=False))
            self.log=self.directory/'execution.jsonl';self.log.write_text('')

    def deliver(self,observation):
        if not self.sensor:return observation
        active=sensor_active(self.sensor,observation.time_s)
        delivered=copy.deepcopy(observation)
        folder=self.directory/'policy_observations'/f'{round(observation.time_s*1e6):09d}'
        folder.mkdir(parents=True,exist_ok=True)
        for name,view in delivered.views.items():
            if name not in self.sensor.get('views',delivered.views):continue
            image=cv2.imread(view['image_path'])
            if image is None:raise ValueError('missing Policy camera: '+name)
            if not active:
                self.cache[name]=(image.copy(),observation.time_s)
                continue
            path=folder/(name+'.png')
            if self.sensor['mode']=='freeze':
                image,capture_time=self.cache.setdefault(name,(image.copy(),observation.time_s))
                view['image_capture_time_s']=capture_time
            else:image=transform_image(image,self.sensor,observation.time_s)
            if not cv2.imwrite(str(path),image):
                raise RuntimeError('failed to save impaired Policy camera')
            view['image_path']=str(path.resolve())
        write(folder/'observation.json',asdict(delivered))
        return delivered

    def submit(self,action,time_s):
        self.queue.append((time_s+self.delay_s,time_s,copy.deepcopy(action)))

    def command(self,time_s,observation_id,period_s):
        while self.queue and self.queue[0][0]<=time_s+1e-8:
            _,self.source_time,self.current=self.queue.popleft()
        action=copy.deepcopy(self.current) if self.current is not None else dict(
            schema_version='driving.action.v1',acceleration_mps2=0.,lateral_speed_mps=0.)
        action.update(observation_id=observation_id,valid_for_s=period_s)
        if self.config:
            import json
            with self.log.open('a') as stream:
                stream.write(json.dumps(dict(time_s=time_s,source_time_s=self.source_time,
                    action_age_s=time_s-self.source_time if self.source_time is not None else None,
                    execution_action=action))+'\n')
        return action
