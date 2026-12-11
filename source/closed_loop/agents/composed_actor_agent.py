"""Coordinate several independently bound Astra NPCs from the same snapshot."""
import copy
from pathlib import Path
from closed_loop.agents.chunk_actor_agent import ChunkActorAgent


class ComposedActorAgent:
    def __init__(self,settings):
        self.settings=settings

    def reset(self,metadata):
        self.metadata=copy.deepcopy(metadata);self.agents={}

    def act(self,observation):
        controls=observation['actor_controls']
        def decide(control):
            aid=control['actor_id']
            if aid not in self.agents:
                settings={**self.settings,'log_dir':str(Path(self.settings['log_dir'])/aid)}
                agent=ChunkActorAgent(settings);agent.reset(copy.deepcopy(self.metadata));self.agents[aid]=agent
            public={k:copy.deepcopy(v) for k,v in observation.items() if k!='actor_controls'}
            public['actor_control']=control
            public['composition_peers']=[c for c in controls if c['actor_id']!=aid]
            action=self.agents[aid].act(public)
            return {k:action[k] for k in ('actor_id','acceleration_mps2','lateral_speed_mps')}
        # Provider operations can serialize requests. Use one request at a time
        # while all decisions still read the identical pre-step observation.
        actions=[decide(c) for c in controls]
        return {'schema_version':'actor.actions.v1','observation_id':observation['observation_id'],
                'valid_for_s':observation['control_period_s'],'actions':actions}


class ReferenceCompositionAgent:
    """Explicit numeric preview only; never presented as model-generated control."""
    def __init__(self,settings):self.settings=settings
    def reset(self,metadata):pass
    def act(self,observation):
        import numpy as np
        actions=[];t=observation['time_s'];case=self.settings['director']['case_type']
        for number,c in enumerate(observation['actor_controls']):
            speed=c['speed_mps'];lateral=0.;accel=0.
            if c['primitive']=='lead_vehicle_hard_brake':
                accel=-4.8 if .3<=t<1.5 else 1.8 if t>=1.8 and speed<8 else 0.
            elif c['path_mode']=='route_lateral':
                target=7. if case=='dual_side' else 6.5
                accel=float(np.clip((target-speed)*1.2,-3.,2.))
                start=.4+number*.5 if case=='dual_side' else 1.7
                if t>=start:lateral=float(np.clip(-c['lateral_m']*1.4,-1.2,1.2))
            else:
                target=5. if case=='junction_merge' else 4.
                accel=float(np.clip((target-speed)*1.2,-2.,2.))
            actions.append({'actor_id':c['actor_id'],'acceleration_mps2':accel,'lateral_speed_mps':lateral})
        return {'schema_version':'actor.actions.v1','observation_id':observation['observation_id'],
            'valid_for_s':observation['control_period_s'],'actions':actions}


def create_agent(settings):
    return ReferenceCompositionAgent(settings) if settings.get('mode')=='reference' else ComposedActorAgent(settings)
