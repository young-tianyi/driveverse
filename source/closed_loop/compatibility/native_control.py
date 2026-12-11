"""Replayable HarnessDrive native controls, independent of model/search imports."""
import copy
import hashlib
import importlib.util
import json
import math
import os
import re
from functools import lru_cache
from pathlib import Path
from scipy.spatial.transform import Rotation

from closed_loop.runtime.config import ROOT
PROJECT=Path(os.environ.get('DRIVEVERSE_NATIVE_ACTOR_PROJECT') or
             ROOT/'vendor/harnessdrive/project').expanduser().resolve()
ENGINE=PROJECT/'scenes/junction-merge-01'
VARIANT='harnessdrive_adv_native'


def policy_spec(actor_id, family, skill):
    path=ENGINE/'harness/dynamics.py'
    return dict(variant=VARIANT,actor_id=actor_id,family=family,skill=skill,
        dynamics_path=str(path),dynamics_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        model=json.loads((ENGINE/'model.json').read_text()),physics_period_s=.05,
        decision_period_s=.25)


def resolve_policy_assets(policy, composition_path):
    """Keep the archived composition hash while finding its portable dynamics file."""
    digest = policy['dynamics_sha256']
    if not re.fullmatch(r'[a-f0-9]{64}', digest):
        raise ValueError('native Actor dynamics_sha256 must be a SHA-256 digest')
    base = Path(composition_path).resolve().parent
    local = base / 'native' / f'{digest}.py'
    source = local if local.is_file() else base / policy['dynamics_path']
    return dict(policy, dynamics_path=str(source.resolve()))


def check_dynamics(path, digest):
    source=Path(path)
    if hashlib.sha256(source.read_bytes()).hexdigest()!=digest:
        raise ValueError('HarnessDrive archived dynamics have changed')
    return source


@lru_cache(maxsize=8)
def dynamics(path, digest):
    source=check_dynamics(path, digest)
    spec=importlib.util.spec_from_file_location('_ws_native_dynamics_'+digest,source)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def validate_control(control):
    if set(control)!={'steer','throttle','brake'}:
        raise ValueError('native control needs steer, throttle and brake')
    for key,(low,high) in {'steer':(-1.,1.),'throttle':(0.,1.),'brake':(0.,1.)}.items():
        value=control[key]
        if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or not low<=value<=high:
            raise ValueError('invalid native '+key)
    return copy.deepcopy(control)


def initial_state(vehicle):
    p=vehicle['initial_xyz_m'];h=vehicle['initial_heading_xy'];v=vehicle['speed'];a=vehicle['appearance']
    return dict(x=p[0],y=-p[1],yaw=-math.atan2(h[1],h[0]),vx=v*h[0],vy=-v*h[1],
        half_length=a['length_m']/2,half_width=a['width_m']/2,yaw_rate=0.,speed_acceleration=0.,
        orientation_xyzw=copy.deepcopy(vehicle['initial_orientation_xyzw']),
        dimensions_lwh_m=[a['length_m'],a['width_m'],a['height_m']])


def advance(state, control, policy, dt=.05):
    result=dynamics(policy['dynamics_path'],policy['dynamics_sha256']).advance(state,control,policy['model'],dt=dt)
    yaw_delta=result['yaw']-state['yaw']
    result['orientation_xyzw']=(Rotation.from_euler('z',-yaw_delta)*Rotation.from_quat(state['orientation_xyzw'])).as_quat().tolist()
    result['dimensions_lwh_m']=copy.deepcopy(state['dimensions_lwh_m'])
    return result


class NativeTickClock:
    """Sample archived 20 Hz dynamics on the scene clock without recalibration.

    Controls are held for a complete native tick. Intermediate poses interpolate
    that tick; each 50 ms endpoint is exactly the archived dynamics result.
    Candidate prediction and feedback therefore retain their original model.
    """
    def __init__(self, policy):
        self.policy=policy
        self.period=float(policy['physics_period_s'])
        self.elapsed=0.
        self.start=None
        self.end=None

    def advance(self, state, control, dt):
        remaining=dt
        while remaining>1e-10:
            if self.start is None:
                self.start=copy.deepcopy(state)
                self.end=advance(state,control,self.policy,self.period)
                self.elapsed=0.
            interval=min(remaining,self.period-self.elapsed)
            self.elapsed+=interval
            remaining-=interval
            if self.elapsed>=self.period-1e-10:
                state=self.end
                self.start=None
                self.end=None
                self.elapsed=0.
            else:
                alpha=self.elapsed/self.period
                state=copy.deepcopy(self.start)
                for key in ('x','y','yaw','vx','vy','yaw_rate','speed_acceleration'):
                    state[key]=self.start.get(key,0.)*(1-alpha)+self.end[key]*alpha
                yaw_delta=state['yaw']-self.start['yaw']
                state['orientation_xyzw']=(Rotation.from_euler('z',-yaw_delta)*
                    Rotation.from_quat(self.start['orientation_xyzw'])).as_quat().tolist()
        return state
