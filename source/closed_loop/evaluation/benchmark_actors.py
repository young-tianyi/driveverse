"""Online benchmark Actors on the tested Ego's actual world, with fixed case tasks."""
import copy
from dataclasses import replace
import math
from pathlib import Path
import time

from closed_loop.agents.driving_agent import observation_for_agent
from closed_loop.runtime.artifacts import read, write
from closed_loop.simulation.world_scenario import WorldScenarioEnv, WSActorAgent


def source_settings(source, original_source=None):
    """Recover generation role settings, without importing an Ego or a WM."""
    source = Path(source)
    for folder in (source.parent, source.parent.parent):
        for name in ('config_ws.json', 'config.json', 'resolved_config.json', 'demo_config.json'):
            path = folder / name
            if path.is_file():
                settings = read(path).get('actor_agent', {}).get('settings')
                if settings is not None:
                    return copy.deepcopy(settings), str(path.resolve())
    if original_source and Path(original_source) != source:
        return source_settings(original_source)
    return {}, None


class OnlineBenchmarkActors:
    def __init__(self, saved, core, source, directory, settings=None, original_source=None):
        original, config_path = source_settings(source, original_source)
        overrides = settings or {}
        self.period = float(overrides.get('control_period_s', saved['config']['dt_s']))
        self.acceleration_limits = [-float(saved['config'].get('max_brake_mps2',8.)),
                                   float(saved['config'].get('max_accel_mps2',4.))]
        if self.period <= 0 or not math.isclose(self.period / core.config.dt_s,
                round(self.period / core.config.dt_s), abs_tol=1e-7):
            raise ValueError('online Actor control_period_s must be a positive multiple of the physics step')
        self.directory = Path(directory) / 'online_actors'
        self.directory.mkdir(parents=True, exist_ok=True)
        self.env = WorldScenarioEnv(saved['config'], self.directory / 'observations',
                                    core=core, ego_view='front_geometry')
        # Actor planners see their own control clock, independently of the WM
        # chunk length and the finer integration step in the shared live core.
        self.env.config = replace(core.config,dt_s=self.period)
        self.env.ego_input_description = 'independent benchmark policy: calibrated camera images, own state and navigation'
        allowed = ('actor_policy', 'native_adv_assignment', 'interaction_factor',
                   'rear_delays_s', 'rear_followers', 'experiment_brief')
        cfg = {k: copy.deepcopy(original[k]) for k in allowed if k in original}
        if original.get('pressure_profile')=='rear_pressure':
            cfg.setdefault('rear_delays_s',{})[original['added_actor_id']] = original['rear_response_delay_s']
        if not cfg.get('experiment_brief'):
            cfg['experiment_brief'] = copy.deepcopy(original.get('director') or {})
        cfg['experiment_brief']['actor_instructions'] = [
            dict(actor_id=s['actor_id'], instruction=s['instruction']) for s in core.multi_specs.values()]
        native = [s for s in core.multi_specs.values() if s.get('native_policy')]
        if native and not cfg.get('native_adv_assignment'):
            spec = native[0]; assignment = copy.deepcopy(spec['native_policy'])
            assignment.update(actor_id=spec['actor_id'], mission=spec['instruction'],
                native_scenario='cutin' if assignment['family']=='cut_in' else 'crossing')
            cfg.update(actor_policy='native_adv_mix', native_adv_assignment=assignment)
        # Some smoothed historical assets retain only scene geometry. Bind
        # their existing close followers to the same role used in WS generation.
        positions, headings = core._npc_poses()
        import numpy as np
        forward = core.ego_heading;left = np.array([-forward[1],forward[0]])
        for i,spec in core.multi_specs.items():
            delta = positions[i]-core.ego_position;aid = spec['actor_id']
            if (not spec.get('native_policy') and delta@forward < 0 and abs(delta@left)<1.8
                    and headings[i]@forward>.9 and core._roster[i]['category']=='automobile'):
                cfg.setdefault('rear_followers',{}).setdefault(aid,dict(role='rear_following',
                    initial_speed_mps=float(core.npc_speed[i]), initial_ego_speed_mps=core.ego_speed,
                    initial_bumper_gap_m=max(0.,float(-delta@forward)-(core._roster[i]['appearance']['length_m']+4.6)/2)))
        cfg.update(model='gpt-6-astra', config_prefix='DRIVING', horizon_s=original.get('horizon_s', .5),
            policy_mode='ws_adversarial', duration_s=core.config.duration_s,
            max_output_tokens=5000, benchmark_allow_risky_maneuvers=True)
        cfg.update({k: copy.deepcopy(v) for k,v in overrides.items() if k != 'control_period_s'})
        # The native Actor has a separate VLM client. Pass an explicitly selected
        # benchmark endpoint to it while retaining the recorded default model.
        cfg['native_actor_api'] = {key: cfg[key] for key in ('model', 'config_prefix') if key in overrides}
        if cfg.get('actor_policy') == 'native_adv_mix' and cfg.get('native_adv_assignment'):
            from closed_loop.compatibility.native_actor import check_online_assets
            check_online_assets(cfg['native_adv_assignment']['skill'])
        cfg['log_dir'] = str(self.directory / 'model_calls')
        self.agent = WSActorAgent(cfg)
        self.agent.bind_environment(self.env)
        self.receipts = []; self.tick = 0; self.command = None; self.update_index = 0
        self.updates = []
        seen = set()
        # Keep only case-level mission/takeover revisions. Never consume saved
        # acceleration, lateral controls, native controls or future body poses.
        for previous, row in zip(saved['records'], saved['records'][1:]):
            update = (row.get('actor_action') or {}).get('director_update')
            if update and update['update_id'] not in seen:
                self.updates.append((float(previous['time_s']), copy.deepcopy(update)))
                seen.add(update['update_id'])
        self.protocol = dict(mode='online', model=cfg['model'], actor_policy=cfg.get('actor_policy','chunk'),
            control_period_s=self.period, ordinary_actor_horizon_s=cfg['horizon_s'],
            director='fixed case mission/takeover schedule; no new Director calls',
            observation='actual current/past WS including tested Ego; no future Ego actions',
            source_settings=config_path, log_dir=str(self.directory.resolve()))
        write(self.directory / 'protocol.json', self.protocol)

    def reset(self, metadata):
        actor_metadata = self.env.interface_metadata()
        actor_metadata['control_period_s'] = self.period
        # An Ego braking Debuff must not weaken an independent traffic Actor.
        actor_metadata['limits']['acceleration_mps2'] = self.acceleration_limits
        self.agent.reset(actor_metadata)

    def _apply_missions(self, now):
        from closed_loop.director.live_director import continuation
        import numpy as np
        due = []
        while self.update_index < len(self.updates) and self.updates[self.update_index][0] <= now + 1e-7:
            due.append(copy.deepcopy(self.updates[self.update_index]))
            self.update_index += 1
        if not due:return None
        update = copy.deepcopy(due[-1][1]);update['time_s'] = now
        if len(due)>1:update['update_id'] = f'benchmark-missions-{self.tick}'
        by_actor = {}
        for _, revision in due:
            for change in revision['changes']:
                by_actor.setdefault(change['actor_id'], {}).update(change)
        changes = update['changes'] = list(by_actor.values())
        positions, _ = self.env.core._npc_poses()
        indices = {v['id']: i for i,v in enumerate(self.env.core._roster)}
        for change in changes:
            path = change.get('path_xy_m')
            if path is not None:
                position = positions[indices[change['actor_id']]]
                if np.linalg.norm(np.asarray(path[0])-position) > 1e-6:
                    change['path_xy_m'] = continuation(path, position)
        self.env.core.apply_director_update(update)
        # The same revision travels with the first control envelope, making
        # this newly executed run independently replayable.
        write(self.directory / 'mission_updates' / f'{self.tick:04d}.json',
              dict(source_revisions=[dict(scheduled_time_s=t, update_id=u['update_id']) for t,u in due],
                   applied=update))
        brief = self.agent.settings['experiment_brief']
        brief.update(coordination=update.get('coordination',brief.get('coordination','')),
            actor_instructions=[dict(actor_id=s['actor_id'], instruction=s['instruction'])
                                for s in self.env.core.multi_specs.values()])
        changed = {c['actor_id'] for c in changes}
        for change in changes:
            client = self.agent.agents.get(change['actor_id'])
            if client is not None:
                client.chunk = None; client.next_time = None
                if hasattr(client,'settings'):
                    client.settings['director']['instruction'] = change['instruction']
                    client.settings['director']['event_plan'] = copy.deepcopy(self.agent.settings['experiment_brief'])
        self.agent.peer_messages = [m for m in self.agent.peer_messages if m['actor_id'] not in changed]
        for spec in self.env.core.multi_specs.values():
            self.env.labels.setdefault(spec['actor_id'], f'A{len(self.env.labels)+1}')
        return update

    def act(self, observation):
        core = self.env.core
        update = None
        if core.time_s >= self.tick * self.period - 1e-7:
            update = self._apply_missions(core.time_s)
            self.env.cache = None
            raw = self.env.observe()
            raw['control_period_s'] = self.period
            # Delayed rear-follower observations must use the same Actor clock.
            self.env.history[-1]['observation']['control_period_s'] = self.period
            public = core.composed_actor_observation(observation_for_agent(raw))
            public['control_period_s'] = self.period
            write(self.directory / 'observations' / f'{self.tick:04d}.json', public)
            started = time.monotonic()
            self.command = self.agent.act(public)
            receipt = dict(time_s=core.time_s, wall_s=time.monotonic()-started,
                           ego=copy.deepcopy(public['ego']), action=copy.deepcopy(self.command))
            self.receipts.append(receipt)
            write(self.directory / 'decisions.json', self.receipts)
            self.tick += 1
        command = copy.deepcopy(self.command)
        command.update(observation_id=core.observation_id, valid_for_s=core.config.dt_s)
        if update:command['director_update'] = update
        return command

    def close(self):
        self.env.close()

    def summary(self):
        calls = {}
        for aid,client in self.agent.agents.items():
            if hasattr(client,'actor'):
                count = len(client.actor.decisions)
            elif hasattr(client,'call_index'):
                count = client.call_index
            else:
                count = len(getattr(client,'decisions',[]))
            calls[aid] = dict(controller=type(client).__name__, model_decisions=count)
        return dict(control_ticks=len(self.receipts), actors=calls,
            model_decisions=sum(row['model_decisions'] for row in calls.values()),
            mission_revisions=self.update_index)
