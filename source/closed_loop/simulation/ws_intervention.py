"""Post-hoc action criticality probes; no future probes enter policy inputs.

Both arms hold the same already requested Actor commands over a short horizon.
They are numerical hypotheses, not predictions of future VLM/NPC decisions.
"""
from __future__ import annotations
import copy
import json
from pathlib import Path

from closed_loop.evaluation.interaction_preflight import pair_measure, summarize_pairs, RISK_PROFILES
from closed_loop.simulation.interactive_env import InteractiveConfig, create_interactive_env


def assess_interventions(episode_path, *, tier='hard', horizon_s=2.4):
    episode=json.loads(Path(episode_path).read_text())
    core=create_interactive_env(InteractiveConfig(**episode['config']))
    selected={s['actor_id']:i for i,s in core.multi_specs.items()}
    results=[];last_probe=-float('inf')

    def rollout(current, ego_command, actor_command):
        shadow=copy.deepcopy(current);shadow.records=[]
        end=min(shadow.config.duration_s,shadow.time_s+horizon_s)
        pairs={aid:[] for aid in selected}
        def capture(env):
            positions,heads=env._npc_poses()
            for aid,i in selected.items():
                a=env._roster[i]['appearance']
                pairs[aid].append({'time_s':env.time_s,**pair_measure(env.ego_position,env.ego_heading,
                    env.ego_speed,[4.6,1.9],positions[i],heads[i],float(env.npc_speed[i]),
                    [a['length_m'],a['width_m']])})
        capture(shadow)
        while not shadow.done and shadow.time_s<end-1e-7:
            actor=copy.deepcopy(actor_command);actor['observation_id']=shadow.observation_id
            shadow.step(ego_command,actor_action=actor,on_physics_step=capture)
        return {aid:summarize_pairs(rows,RISK_PROFILES[tier]) for aid,rows in pairs.items()}

    for record in episode['records'][1:]:
        action=copy.deepcopy(record['action']['requested'])
        actor=copy.deepcopy(record['actor_action'])
        braking=action.get('acceleration_mps2',0.)<=-3.
        lateral=abs(action.get('lateral_speed_mps',0.))>=.5
        if (braking or lateral) and core.time_s-last_probe>=.8-1e-7 and episode['final_info']['time_s']-core.time_s>=.5:
            command={k:action.get(k,0.) for k in ('acceleration_mps2','lateral_speed_mps')}
            try:
                coast=rollout(core,{'acceleration_mps2':0.,'lateral_speed_mps':0.},actor)
                response=rollout(core,command,actor)
                results.append({'time_s':core.time_s,'horizon_s':min(horizon_s,core.config.duration_s-core.time_s),
                    'ego_response':command,'coast':coast,'hold_current_response':response})
            except ValueError as error:
                results.append({'time_s':core.time_s,'status':'infeasible_probe','error':str(error)})
            last_probe=core.time_s
        action['observation_id']=core.observation_id
        actor['observation_id']=core.observation_id
        core.step(action,actor_action=actor)
    evidence={aid:[] for aid in selected}
    for probe in results:
        if 'coast' not in probe:continue
        for aid,a in probe['coast'].items():
            b=probe['hold_current_response'][aid]
            gap_gain=b['minimum_body_gap_m']-a['minimum_body_gap_m']
            ttc_gain=(b['minimum_2d_ttc_s'] is None or
                a['minimum_2d_ttc_s'] is not None and b['minimum_2d_ttc_s']-a['minimum_2d_ttc_s']>=.5)
            if a['meaningful_interaction'] and (gap_gain>=.5 or ttc_gain and not b['meaningful_interaction']):
                evidence[aid].append({'time_s':probe['time_s'],'body_gap_gain_m':gap_gain,
                    'coast_min_body_gap_m':a['minimum_body_gap_m'],
                    'response_min_body_gap_m':b['minimum_body_gap_m'],
                    'coast_min_ttc_s':a['minimum_2d_ttc_s'],
                    'response_min_ttc_s':b['minimum_2d_ttc_s']})
    return {'schema_version':'scenario.ws_action_criticality.v1','evidence_by_actor':evidence,'probes':results,
        'assumption':'CPU counterfactual, same current Actor commands held in both arms. '
                     'Ego coasts versus holds its chosen response. No VLM futures, no policy evaluation claim.'}


def attach_criticality(metrics,report):
    value=copy.deepcopy(metrics)
    aids=[aid for aid,event in value['per_event_actor'].items()
          if event['meaningful_interaction'] or report['evidence_by_actor'].get(aid)]
    value.update(action_criticality=report,pressure_event_count=len(aids),pressure_actor_ids=aids,
        pressure_observed=len(aids)>=1,
        selection='review_candidate' if aids and not value['non_ego_overlap'] else 'weak_or_invalid')
    return value
