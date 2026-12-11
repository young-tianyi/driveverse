"""Connect the official Waymo model to the single-view driving contract."""
from __future__ import annotations

import gc
import pathlib

from .simwam_contracts import policy_metadata, policy_observation, validate_policy_context
from .simwam_agent import ControllerConfig, SimWAMDrivingAgent
from .simwam_official import SimWAMWaymoAdapter

FIXED_CONTEXT_NAME = '2b876e249d9af4dff512d9878eefbd1ec46967807fae945c746c66a89b0ddbda.t5_len256.wan22ti2v5b.pt'


class SimWAMPolicy:
    """Expose the original agent without granting a raw environment handle."""
    name = 'simwam'
    learned = True

    def __init__(self, agent):
        self._agent = agent
        self._records = agent.records

    @property
    def records(self):
        return self._agent.records if self._agent is not None else self._records

    def reset(self, metadata):
        self._agent.reset(policy_metadata(metadata))
        self._records = self._agent.records

    def act(self, observation):
        return self._agent.act(policy_observation(observation))

    def observe_executed_state(self, time_s, ego):
        self._agent.observe_executed_state(time_s, ego)

    def record_execution(self, observation, info=None):
        return self._agent.record_execution(policy_observation(observation), info)

    def close(self):
        # The original agent has no explicit close method. Retain JSON records,
        # release owned model references, and leave other processes untouched.
        if self._agent is not None:
            self._records = self._agent.records
            self._agent = None
            gc.collect()


def create_simwam_policy(settings, context):
    context = validate_policy_context(context)
    root = pathlib.Path(settings['migration_root']).resolve()

    variant = str(settings.get('checkpoint', 'rl')).lower()
    if variant not in ('rl', 'il'):
        raise ValueError('simwam checkpoint must be rl or il; use checkpoint_path for an explicit file')
    checkpoint = pathlib.Path(settings.get('checkpoint_path', root/'weights/simwam'/f'SimWAM-Waymo-{variant.upper()}.pt'))
    if context.get('route_xy_m') is None or context.get('route_s_m') is None:
        raise ValueError('SimWAM adapter requires static route_xy_m and route_s_m')
    controller = dict(context.get('limits', {}))
    controller.update(navigation_mode='route', policy_seed=int(settings.get('seed', 42)), num_steps=int(settings.get('num_steps', 10)))
    adapter = SimWAMWaymoAdapter(
        official_root=root/'repos/simwam/official', checkpoint_path=checkpoint,
        stats_path=root/'weights/simwam/waymo_dataset_stats.json',
        context_cache_path=root/'weights/simwam/text_embeds_cache'/FIXED_CONTEXT_NAME,
        vae_path=root/'weights/Wan2.2_VAE.pth', aux_root=root/'cache/simwam_aux',
        device=settings.get('device', 'cuda:0'), dtype=settings.get('dtype', 'bfloat16'),
        cpu_threads=int(settings.get('cpu_threads', 8)),
    )
    agent = SimWAMDrivingAgent(
        adapter, route_xy_m=context['route_xy_m'], route_s_m=context['route_s_m'],
        log_dir=pathlib.Path(context['run_dir'])/'policy', config=ControllerConfig(**controller),
    )
    return SimWAMPolicy(agent)
