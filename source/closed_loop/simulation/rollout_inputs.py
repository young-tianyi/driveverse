"""Evaluation initialization and recorded Actor controls shared by both loops."""

import copy
from dataclasses import asdict
import math


def evaluation_scenario(core,saved,*,duration_s=None):
    """Keep recorded XY dynamics; use road-following height for both policies."""
    scenario=asdict(core.config)
    original_duration=scenario['duration_s']
    scenario['duration_s']=min(original_duration if duration_s is None else duration_s,10.)
    if core.scenario_path:scenario['path']=core.scenario_path
    adjustments={}
    # One saved 4 Hz case predates the camera-clock alignment and integrates
    # at 20 Hz. Verify that original replay first, then use the same refined
    # integration in both evaluation branches so actual 30 Hz states exist.
    if math.isclose(scenario['dt_s'],.25,abs_tol=1e-9) and math.isclose(scenario['physics_dt_s'],.05,abs_tol=1e-9):
        scenario['physics_dt_s']=1/60
        adjustments['physics_dt_s']=dict(source=.05,evaluation=1/60,
            reason='Recorded 4 Hz/20 Hz source verified separately; both policy branches use 60 Hz integration to capture actual 30 Hz camera conditions. Original actions and source remain unchanged; numerical integration may differ.')
    from closed_loop.compatibility.legacy_native_actor import legacy_actor_id
    if legacy_actor_id(saved) is not None and math.isclose(scenario['physics_dt_s'],.05,abs_tol=1e-9):
        scenario['physics_dt_s']=1/60
        adjustments['physics_dt_s']=dict(source=.05,evaluation=1/60,
            reason='Archived native 20 Hz control source verified separately. Both policy branches retain 20 Hz decisions and calibrated native Actor endpoints; 60 Hz scene integration supplies actual 30 Hz camera conditions. Ego/background integration is refined equally for both policies.')
    if scenario['duration_s']>original_duration+1e-8:
        adjustments['duration_s']=dict(source=original_duration,evaluation=scenario['duration_s'],
            actor_tail='Continue final recorded longitudinal/lateral commands, without replaying Director updates; paths and speed bounds remain active.')
    if getattr(core,'is_waymo',False) and not scenario['road_height_version']:
        scenario['road_height_version']=1
        adjustments['road_height_version']=dict(source=0,evaluation=1,
            reason='Moving bodies follow local road elevation instead of retaining their initial Z; initial poses and XY dynamics are preserved.')
    return scenario,adjustments


def recorded_actors(saved,core=None,*,horizon_s=None):
    """Reuse commands, connecting saved takeovers to the counterfactual body pose.

    Ego-dependent traffic responses can move a future takeover body differently.
    Keep the original remaining road geometry, without teleporting that body.
    Only this evaluation adapter changes; the original source stays untouched.
    """
    from closed_loop.simulation.world_scenario import FrozenActors,frozen_actions
    from closed_loop.director.live_director import continuation
    import numpy as np

    class CounterfactualActors(FrozenActors):
        def reset(self,metadata=None):
            super().reset(metadata)
            from closed_loop.compatibility.legacy_native_actor import legacy_actor_id,attach
            actor_id=legacy_actor_id(saved)
            if actor_id is not None:
                attach(core if core is not None else self.core,actor_id)

        def bind_environment(self,env):
            self.core=env.core

        def act(self,observation):
            action=super().act(observation)
            if not action:return action
            update=action.get('director_update')
            if update:
                runtime=core if core is not None else self.core
                positions,_=runtime._npc_poses()
                indices={v['id']:i for i,v in enumerate(runtime._roster)}
                for change in update['changes']:
                    path=change.get('path_xy_m')
                    if path is None:continue
                    position=positions[indices[change['actor_id']]]
                    if np.linalg.norm(np.asarray(path[0])-position)>1e-6:
                        change['path_xy_m']=continuation(path,position)
                        change['evaluation_path_anchor']={
                            'source_start_xy_m':copy.deepcopy(path[0]),
                            'actual_start_xy_m':position.tolist()}
            return action

    entries=frozen_actions(saved)
    if not entries:raise ValueError('source episode has no recorded Actor action intervals')
    if horizon_s is not None and horizon_s>entries[-1]['end_s']+1e-8:
        tail=copy.deepcopy(entries[-1])
        tail.update(start_s=entries[-1]['end_s'],end_s=horizon_s)
        # A takeover is an instantaneous update, not a repeated tail command.
        if tail['actor_action'] is not None:tail['actor_action'].pop('director_update',None)
        entries.append(tail)
    return CounterfactualActors(entries)


