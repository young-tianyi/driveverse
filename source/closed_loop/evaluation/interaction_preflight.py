"""CPU interaction probes and event-window proposals; never policy evaluation."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from closed_loop.simulation.geometry import actor_commands, body_polygon
from closed_loop.evaluation.extension_timing import require_complete_duration
from closed_loop.simulation.interactive_env import InteractiveConfig, create_interactive_env


RISK_INSTRUCTIONS = '''
Before rendering, CPU probes measure actual oriented-body gap, 2D swept TTC
(including crossing/cut-in), closing speed and braking-response rear risk.
Aim to place the first meaningful conflict about 2-3 seconds after initialization;
this is a target, not a mandatory crash or rigid time bin. The added participant
must create pressure too: a risky original event cannot qualify a harmless added
actor. Avoid merely parallel close traffic with no closing or crossing motion.
Higher Ego speed alone does not prove hard is harder: Ego may pass before cross
traffic. Use the numeric feedback to retime the NPC and relative headway. Never
alter pose without a matching first-frame image. Preserve a feasible response;
we do not require collision or a failure by any particular policy.
'''

RISK_PROFILES = {
    'medium': {'ttc_s': 3.5, 'body_gap_m': 2., 'target_conflict_lead_s': 3.},
    'hard': {'ttc_s': 2.5, 'body_gap_m': 1.2, 'target_conflict_lead_s': 2.},
}


def swept_ttc(p, h, speed, dimensions, q, g, other_speed, other_dimensions, horizon_s=5.):
    """Exact SAT overlap interval for two translating, fixed-heading rectangles.

    This is constant-velocity TTC, not a prediction of future control or yaw.
    Unlike longitudinal gap/closing-speed it works for crossing and oncoming cars.
    """
    h=np.asarray(h,float);g=np.asarray(g,float)
    left=np.array([-h[1],h[0]]);other_left=np.array([-g[1],g[0]])
    relative=np.asarray(q,float)-p;velocity=other_speed*g-speed*h
    entry,exit=0.,float(horizon_s)
    for axis in (h,left,g,other_left):
        radius=(dimensions[0]*abs(h@axis)+dimensions[1]*abs(left@axis)+
                other_dimensions[0]*abs(g@axis)+other_dimensions[1]*abs(other_left@axis))/2
        d=float(relative@axis);v=float(velocity@axis)
        if abs(v)<1e-9:
            if abs(d)>radius+1e-9:return None
            continue
        a,b=sorted(((-radius-d)/v,(radius-d)/v))
        entry=max(entry,a);exit=min(exit,b)
        if entry>exit+1e-9:return None
    return max(0.,entry) if exit>=0. else None


def pair_measure(p,h,speed,dimensions,q,g,other_speed,other_dimensions):
    body=body_polygon(p,h,*dimensions);other=body_polygon(q,g,*other_dimensions)
    d=np.asarray(q)-p;distance=float(np.linalg.norm(d))
    closing=float(-(other_speed*np.asarray(g)-speed*np.asarray(h))@d/max(distance,1e-9))
    return {'body_gap_m':float(body.distance(other)),
            'overlap':bool(body.intersection(other).area>1e-8),
            'closing_speed_mps':closing,
            'ttc_2d_s':swept_ttc(p,h,speed,dimensions,q,g,other_speed,other_dimensions)}


def summarize_pairs(samples, profile):
    """Distance alone cannot qualify stationary or parallel side-by-side traffic."""
    if not samples:return {'meaningful_interaction':False,'sample_count':0}
    ttcs=[s for s in samples if s['ttc_2d_s'] is not None]
    end_time=samples[-1]['time_s']
    risky=[s for s in samples if s['overlap'] or
           (s['ttc_2d_s'] is not None and s['ttc_2d_s']<=profile['ttc_s'] and
            s['time_s']+s['ttc_2d_s']<=end_time+1e-6) or
           (s['body_gap_m']<=profile['body_gap_m'] and s['closing_speed_mps']>.5)]
    # Require more than one isolated sample except a true swept/contact event.
    longest=0.;start=previous=None
    for s in risky:
        t=s['time_s']
        if previous is None or t-previous>.151:start=t
        longest=max(longest,t-start);previous=t
    sustained=longest>=.09
    peak=min(samples,key=lambda s:s['body_gap_m'])
    result={'sample_count':len(samples),'minimum_body_gap_m':peak['body_gap_m'],
            'closest_time_s':peak['time_s'],
            'minimum_2d_ttc_s':min((s['ttc_2d_s'] for s in ttcs),default=None),
            'first_risk_time_s':risky[0]['time_s'] if risky else None,
            'risk_sample_count':len(risky),
            'risk_time_span_s':risky[-1]['time_s']-risky[0]['time_s'] if risky else 0.,
            'longest_continuous_risk_s':longest,
            'contact':any(s['overlap'] for s in samples),
            'initial_overlap':samples[0]['overlap'],
            'initial_body_gap_m':samples[0]['body_gap_m'],
            'initial_2d_ttc_s':samples[0]['ttc_2d_s'],
            'meaningful_interaction':bool(sustained or any(s['overlap'] for s in samples))}
    # An observed close approach / contact is a better event anchor than
    # "first TTC < 3s", which can be several seconds before the conflict itself.
    encounters=[s for s in samples if s['overlap'] or
                (s['body_gap_m']<=max(2.,profile['body_gap_m']) and s['closing_speed_mps']>.3)]
    result['conflict_time_s']=encounters[0]['time_s'] if encounters else peak['time_s'] if risky else None
    return result


def probe(config, schedule, *, tier='medium', added_actor=None, mode='coast', brake_start_s=1.):
    """30 Hz physics with no VLM/GPU, sampled at 10 Hz for risk geometry."""
    if mode not in ('coast','brake_4','brake_8'):
        raise ValueError('unsupported numeric ego response')
    scenario={**config['scenario'],'observation_view':None,'observation_views':(),
              'benchmark_continue_after_collision':True}
    env=create_interactive_env(InteractiveConfig(**scenario));env.reset()
    selected={a['actor_id'] for a in actor_commands(schedule,0.)}
    if added_actor:selected.add(added_actor['actor_id'])
    indices={v['id']:i for i,v in enumerate(env._roster) if v['id'] in selected}
    if set(indices)!=selected:raise ValueError('risk probe actor binding mismatch')
    pairs={aid:[] for aid in selected};history=[];next_sample=0.
    def capture(e):
        nonlocal next_sample
        history.append((float(e.time_s),e.ego_state))
        if e.time_s<next_sample-1e-6 and not e.done:return
        next_sample=e.time_s+.1
        positions,heads=e._npc_poses()
        for aid,i in indices.items():
            a=e._roster[i]['appearance']
            pairs[aid].append({'time_s':float(e.time_s),**pair_measure(e.ego_position,e.ego_heading,
                e.ego_speed,[4.6,1.9],positions[i],heads[i],float(e.npc_speed[i]),
                [a['length_m'],a['width_m']])})
    capture(env)
    while not env.done:
        now=env.time_s;commands=actor_commands(schedule,now)
        if added_actor:
            segment=next(s for s in added_actor['nominal_controls'] if s['start_s']-1e-7<=now<s['end_s']-1e-7)
            command={k:segment[k] for k in ('acceleration_mps2','lateral_speed_mps')}
            command['actor_id']=added_actor['actor_id']
            settings=config.get('actor_agent',{}).get('settings',{})
            if settings.get('pressure_profile')=='rear_pressure':
                # An auditable IDM-like proxy with the same finite perception
                # delay and brake limits. This is not an Opus Actor prediction.
                perceived=max(0.,now-settings['rear_response_delay_s'])
                old=max((s for s in history if s[0]<=perceived+1e-7),key=lambda s:s[0])[1]
                # Include the historical rear position too, not current position
                # paired with stale Ego telemetry.
                record=max((r for r in env.records if r['time_s']<=perceived+1e-7),key=lambda r:r['time_s'])
                i=indices[added_actor['actor_id']];f=np.asarray(old['heading_xy'])
                h=np.asarray(record['npc_heading_xy'][i]);left=np.array([-f[1],f[0]])
                a=env._roster[i]['appearance']
                extent=(a['length_m']*abs(h@f)+a['width_m']*abs(h@left))/2
                gap=float((np.asarray(old['position_xy_m'])-record['npc_position_xy_m'][i])@f)-2.3-extent
                speed=float(record['npc_speed_mps'][i]);closing=speed*float(h@f)-old['speed_mps']
                target=settings['rear_minimum_gap_m']+settings['rear_target_headway_s']*speed
                accel=.35*(gap-target)-1.2*closing
                comp=env.multi_specs[i]
                command.update(acceleration_mps2=float(np.clip(accel,comp['acceleration_limits_mps2'][0],3.)),
                               lateral_speed_mps=0.)
            commands.append(command)
        accel=0. if mode=='coast' or now<brake_start_s-1e-7 else (-4. if mode=='brake_4' else -8.)
        envelope={
            'schema_version':'actor.actions.v1','observation_id':env.observation_id,
            'valid_for_s':env.config.dt_s,'actions':commands}
        if not scenario.get('composed_actor_plan_path'):
            if len(commands)!=1:raise ValueError('singleton runtime needs one command')
            envelope={**envelope,**commands[0],'schema_version':'actor.action.v1'}
            envelope.pop('actions')
        env.step({'acceleration_mps2':accel,'lateral_speed_mps':0.},actor_action=envelope,on_physics_step=capture)
    require_complete_duration(env.time_s,scenario['duration_s'],stage='interaction probe')
    return {'probe':mode,'brake_start_s':brake_start_s if mode!='coast' else None,
            'duration_s':env.time_s,'actors':{aid:summarize_pairs(rows,RISK_PROFILES[tier]) for aid,rows in pairs.items()},
            'assumption':'Prescribed ego response; nominal front NPCs / delayed numeric rear follower proxy. Not policy evaluation.'}


def compare_tiers(medium, hard):
    """Expose non-monotonic timing instead of labelling a faster case harder."""
    def stats(probes):
        rows=[r for p in probes for r in p['actors'].values()]
        ttc=[r['minimum_2d_ttc_s'] for r in rows if r['minimum_2d_ttc_s'] is not None]
        return {'minimum_body_gap_m':min(r['minimum_body_gap_m'] for r in rows),
                'minimum_2d_ttc_s':min(ttc,default=None),'contact':any(r['contact'] for r in rows)}
    a,b=stats(medium),stats(hard)
    improved=(b['minimum_body_gap_m']<a['minimum_body_gap_m']-.1 or
              (b['minimum_2d_ttc_s'] is not None and (a['minimum_2d_ttc_s'] is None or
               b['minimum_2d_ttc_s']<a['minimum_2d_ttc_s']-.1)) or b['contact'] and not a['contact'])
    weaker=(b['minimum_body_gap_m']>a['minimum_body_gap_m']+.3 and
            (b['minimum_2d_ttc_s'] is None or a['minimum_2d_ttc_s'] is not None and
             b['minimum_2d_ttc_s']>a['minimum_2d_ttc_s']+.3))
    return {'medium':a,'hard':b,'evidence':'hard_weaker' if weaker else 'hard_stronger' if improved else 'inconclusive',
            'policy_difficulty_order_validated':False}


def assess_design(dest, tier):
    """Fail before the first WM call; Director gets numeric feedback to revise."""
    dest=Path(dest);config=json.loads((dest/'config.json').read_text())
    plan=json.loads((dest/'effective_director_plan.json').read_text())
    schedule=json.loads((dest/'original_actor_schedule.json').read_text())
    extra=plan['added_actors'][0]
    runs=[probe(config,schedule,tier=tier,added_actor=extra,mode=mode) for mode in ('coast','brake_4','brake_8')]
    added=[r['actors'][extra['actor_id']] for r in runs]
    meaningful=any(r['meaningful_interaction'] for r in added)
    initial_invalid=any(r['initial_overlap'] for p in runs for r in p['actors'].values())
    passed=meaningful and not initial_invalid
    report={'schema_version':'scenario.interaction_preflight.v1','tier':tier,'passed':passed,
            'gate':'added participant creates dynamic interaction in at least one CPU response probe',
            'thresholds':RISK_PROFILES[tier],'added_actor_id':extra['actor_id'],'probes':runs,
            'reason':'initial ego/NPC overlap' if initial_invalid else 'added event has no close dynamic conflict' if not meaningful else 'dynamic interaction observed',
            'note':'Screening heuristic, not a collision requirement, policy score or visual-fidelity claim.'}
    (dest/'interaction_preflight.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    if not passed:
        detail=[{k:r[k] for k in ('minimum_body_gap_m','minimum_2d_ttc_s','closest_time_s')} for r in added]
        raise ValueError(f'interaction preflight: {report["reason"]}; added actor probes={detail}. '
                         'Retune NPC timing / select a closer coherent initial frame; do not force contact.')
    return report


def recommend_window(probes, horizon_s, *, target_lead_s=2.5):
    """Proposal only: changing a synthetic episode needs a matched RGB + full state."""
    coast=next(p for p in probes if p['probe']=='coast')
    rows=[r for r in coast['actors'].values() if r['conflict_time_s'] is not None]
    conflict=min((r['conflict_time_s'] for r in rows),default=None)
    shift=max(0.,conflict-target_lead_s) if conflict is not None else 0.
    shift=round(shift*10)/10
    return {'estimated_conflict_time_s':conflict,'proposed_start_offset_s':shift,
            'target_reaction_time_s':target_lead_s,
            'remaining_prefix_duration_s':horizon_s-shift,
            'status':'later_matched_seed_needed' if shift>=.1 else 'retain_start' if conflict is not None else 'retime_or_redesign_event',
            'note':'A later real frame requires fresh Director binding; synthetic actors cannot be copied onto unmatched source RGB.'}
