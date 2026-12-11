"""General r0b1 Harness Ego for online WS; current-state oracle input."""
from pathlib import Path
import math

from closed_loop.simulation.environment import write_json

POLICY_INPUT = 'privileged current WS objects + navigation + CTRV forecasts + executor feedback; no future plans'


class HarnessEgo:
    def __init__(self, settings):
        from closed_loop.harness_runtime.ws import Astra
        self.settings = settings
        self.directory = Path(settings['log_dir'])
        self.directory.mkdir(parents=True, exist_ok=True)
        self.client = Astra(self.directory, model=settings.get('model', 'gpt-6-astra'),
                            config_prefix=settings.get('config_prefix', 'DRIVING'))

    def bind_environment(self, env):
        self.env = env

    def reset(self, metadata):
        from closed_loop.harness_runtime.ws import Bridge
        self.control_period = float(metadata['control_period_s'])
        self.legacy_clock=math.isclose(self.control_period,8/30,abs_tol=1e-9)
        self.bridge = Bridge(self.env)
        self.executor = None
        self.next_time = 0.
        self.decisions, self.ticks, self.feedback = [], [], []
        write_json(self.directory / 'policy.json', {'policy': 'r0b1_harness_ego_ws',
            'model': self.client.client.model, 'policy_input': POLICY_INPUT,
            'system_prompt': self.client.prompt, 'control_period_s': self.control_period,
            'action_duration_semantics': ('original Harness action duration; replan on first tick after expiry'
                if self.legacy_clock else 'original Harness maneuver horizon; aligned to complete control ticks')})

    def decide(self, observation):
        return self.client.decide(observation)

    def act(self, public):
        from closed_loop.harness_runtime.ws import C
        b = self.bridge
        b.refresh()
        if self.executor is None or b.core.time_s >= self.next_time - 1e-8:
            last = None
            if self.executor is not None:
                last = self.executor.report(b.s - self.executor.s0, b.core.ego_speed)
                self.feedback.append(last)
            observation = b.observation(len(self.decisions), last, [a['note'] for a in self.decisions])
            if not self.legacy_clock:
                observation['control_period_s'] = self.control_period
                observation['execution_note'] = 'Keep the original Harness action duration and feedback loop. Duration is aligned upward to complete control ticks.'
            for body in observation['objects']:
                body.pop('event_actor', None)
            print(f'HARNESS EGO t={b.core.time_s:.2f} decision={len(self.decisions)}', flush=True)
            action = self.decide(observation)
            from closed_loop.simulation.timing import aligned_horizon
            if not self.legacy_clock:
                action = dict(action,duration=aligned_horizon(action['duration'],self.control_period))
            self.executor = C.Executor(action, b.route, b.params, b.s, b.offset, b.core.ego_speed)
            self.next_time = b.core.time_s + action['duration']
            self.decisions.append(action)
            write_json(self.directory / 'decisions.json', self.decisions)
        action, debug = b.controls(self.executor)
        self.ticks.append(debug)
        write_json(self.directory / 'executor_ticks.json', self.ticks)
        write_json(self.directory / 'guard_feedback.json', self.feedback)
        return action


def create_ego(settings):
    return HarnessEgo(settings)
