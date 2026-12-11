"""Opt-in ego observation faults and simulated actuation lag.

This agent wrapper leaves world-model history and NPC observations untouched.
Its returned commands are ordinary actions, so existing numeric replay records
the actual delayed execution without reapplying the fault a second time.
"""
from __future__ import annotations

import base64
import copy
import hashlib
import json
import math
from collections import deque
from pathlib import Path

import cv2
import numpy as np

from closed_loop.agents.driving_contract import ACTION_SCHEMA, normalize_agent_action


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                    allow_nan=False), encoding='utf-8')


def validate_sensor(sensor):
    if sensor is None:
        return None
    if not isinstance(sensor, dict) or set(sensor) - {'mode', 'start_s', 'end_s', 'scale'}:
        raise ValueError('invalid sensor fault fields')
    if sensor.get('mode') not in {'blackout', 'downsample'}:
        raise ValueError('sensor mode must be blackout or downsample')
    for key in ('start_s', 'end_s'):
        x = sensor.get(key)
        if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x):
            raise ValueError('sensor interval must be finite')
    if not 0 <= sensor['start_s'] < sensor['end_s']:
        raise ValueError('sensor interval must satisfy 0 <= start < end')
    if sensor['mode'] == 'downsample':
        x = sensor.get('scale')
        if isinstance(x, bool) or not isinstance(x, (int, float)) or not 0 < x < 1:
            raise ValueError('downsample scale must be between zero and one')
    return copy.deepcopy(sensor)


def sensor_active(sensor, time_s):
    return bool(sensor and sensor['start_s'] - 1e-9 <= time_s < sensor['end_s'] - 1e-9)


def transform_image(image, sensor, time_s):
    if not sensor_active(sensor, time_s):
        return image.copy()
    if sensor['mode'] == 'blackout':
        return np.zeros_like(image)
    height, width = image.shape[:2]
    small = cv2.resize(image, (max(1, round(width * sensor['scale'])),
                               max(1, round(height * sensor['scale']))), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (width, height), interpolation=cv2.INTER_LINEAR)


def transform_observation(observation, sensor):
    """Copy the public observation and change camera bytes only."""
    delivered = copy.deepcopy(observation)
    evidence = []

    def convert(data, view):
        before = base64.b64decode(data, validate=True)
        image = cv2.imdecode(np.frombuffer(before, np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError('invalid camera JPEG')
        after = before
        active = sensor_active(sensor, observation['time_s'])
        if active:
            ok, encoded = cv2.imencode('.jpg', transform_image(image, sensor, observation['time_s']),
                                        [cv2.IMWRITE_JPEG_QUALITY, 85])
            if not ok:
                raise ValueError('failed to encode degraded observation')
            after = encoded.tobytes()
        evidence.append({'view': view, 'active': active,
                         'clean_sha256': hashlib.sha256(before).hexdigest(),
                         'delivered_sha256': hashlib.sha256(after).hexdigest()})
        return base64.b64encode(after).decode('ascii')

    if delivered.get('image_jpeg_base64'):
        delivered['image_jpeg_base64'] = convert(delivered['image_jpeg_base64'],
                                                 delivered.get('image_view', 'front_wide'))
    for view, encoded in delivered.get('images', {}).items():
        if encoded.get('encoding') != 'jpeg_base64':
            raise ValueError('expected jpeg_base64 camera encoding')
        encoded['data'] = convert(encoded['data'], view)
    if sensor and not evidence:
        raise ValueError('sensor fault requires camera images')
    return delivered, evidence


class ImpairedDrivingAgent:
    def __init__(self, base_agent, *, log_dir, sensor=None, delay_steps=0):
        if isinstance(delay_steps, bool) or not isinstance(delay_steps, int) or delay_steps < 0:
            raise ValueError('delay_steps must be a nonnegative integer')
        self.base_agent = base_agent
        self.log_dir = Path(log_dir)
        self.sensor = validate_sensor(sensor)
        self.delay_steps = delay_steps

    def reset(self, metadata):
        self.metadata = copy.deepcopy(metadata)
        self.queue = deque()
        self.index = 0
        self.log_dir.mkdir(parents=True, exist_ok=True)
        (self.log_dir / 'driver_observations').mkdir(exist_ok=True)
        self.base_agent.reset(metadata)
        write_json(self.log_dir / 'impairment_contract.json', {
            'sensor': self.sensor, 'delay_steps': self.delay_steps,
            'delay_s': self.delay_steps * metadata['control_period_s'],
            'initial_delay_action': 'coast with zero lateral speed',
            'delay_disclosed_to_driver': False,
            'world_model_and_npc_camera_modified': False,
            'driver_prompt_modified': False})

    def act(self, observation):
        delivered, sensor_evidence = transform_observation(observation, self.sensor)
        folder = self.log_dir / 'driver_observations'
        write_json(folder / f'{self.index:06d}.json', delivered)
        image = delivered.get('image_jpeg_base64')
        if image:
            (folder / f'{self.index:06d}.jpg').write_bytes(base64.b64decode(image))
        raw = copy.deepcopy(self.base_agent.act(delivered))
        limits = self.metadata['limits']
        action = normalize_agent_action(raw, expected_observation_id=observation['observation_id'],
            control_period_s=self.metadata['control_period_s'], require_envelope=True,
            max_accel_mps2=limits['acceleration_mps2'][1],
            max_brake_mps2=-limits['acceleration_mps2'][0],
            max_lateral_speed_mps=limits['lateral_speed_mps'][1])
        self.queue.append({'time_s': observation['time_s'], 'action': action,
                           'raw_action': raw, 'step': self.index})
        source = self.queue.popleft() if len(self.queue) > self.delay_steps else None
        # Only the execution envelope is rebound. The source observation ID and
        # model intention remain immutable in the audit log below.
        command = copy.deepcopy(source['raw_action']) if source else {
            'schema_version': ACTION_SCHEMA, 'acceleration_mps2': 0., 'lateral_speed_mps': 0.,
            'valid_for_s': observation['control_period_s']}
        command['observation_id'] = observation['observation_id']
        write_json(self.log_dir / f'{self.index:06d}.json', {
            'step': self.index, 'time_s': observation['time_s'],
            'observation_id': observation['observation_id'], 'sensor': sensor_evidence,
            'model_requested_action': raw, 'execution_command': command,
            'source_step': source['step'] if source else None,
            'source_time_s': source['time_s'] if source else None,
            'source_observation_id': source['raw_action']['observation_id'] if source else None,
            'executed_action_age_s': observation['time_s'] - source['time_s'] if source else None,
            'pending_commands': len(self.queue)})
        self.index += 1
        return command


def create_agent(settings):
    from closed_loop.agents.vlm_driving_agent import VLMDrivingAgent
    directory = Path(settings['run_directory'])
    return ImpairedDrivingAgent(
        VLMDrivingAgent(model=settings.get('model'), log_dir=directory / 'model_calls'),
        log_dir=directory / 'ego_impairments', sensor=settings.get('sensor'),
        delay_steps=settings.get('delay_steps', 0))


class RecordedActorAgent:
    """Replay a previously generated actor action schedule on simulation time."""
    def __init__(self, episode_path):
        episode = json.loads(Path(episode_path).read_text())
        self.schedule = [(before['time_s'], after.get('actor_action'))
                         for before, after in zip(episode['records'], episode['records'][1:])]
        if not self.schedule or any(action is None for _, action in self.schedule):
            raise ValueError('actor replay requires a complete controlled actor schedule')

    def reset(self, metadata):
        self.index = 0

    def act(self, observation):
        if self.index >= len(self.schedule):
            raise ValueError('actor replay schedule exhausted')
        timestamp, original = self.schedule[self.index]
        if abs(observation['time_s'] - timestamp) > 1e-7:
            raise ValueError('actor replay simulation time mismatch')
        action = copy.deepcopy(original)
        if action['actor_id'] != observation['actor_control']['actor_id']:
            raise ValueError('actor replay target mismatch')
        action['observation_id'] = observation['observation_id']
        self.index += 1
        return action


def create_actor_replay(settings):
    return RecordedActorAgent(settings['episode_path'])
