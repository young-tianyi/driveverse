"""Bounded, causal action proposals for a coding agent. Never advances CARLA.

Uses the documented reactive Ego policy as an explicit white-box surrogate.
Long predictions are hypotheses, not measured counterfactuals or confidence bounds.
"""
import math
from harness.dynamics import advance
from harness.metrics import swept_box_ttc
from harness.policies import track, reactive_ego, speed, clamp, route_target
from harness.route_coverage import coverage
from harness.control import validate_control

HORIZON = 4.0
DT = .05
HOLD = 5

def forward(actor, point):
    return ((point['x']-actor['x'])*math.cos(actor['yaw'])
            +(point['y']-actor['y'])*math.sin(actor['yaw']))

def proposals(scene='crossing', origin_t=0.):
    if scene=='rear':
        return ([dict(id='rule',kind='rule'),dict(id='cruise',kind='cruise')]
            +[dict(id=f'speed_{v:g}',kind='speed',target=v) for v in (2.,4.,6.,8.,10.)]
            +[dict(id=f'brake_{b:g}_for_{d:g}',kind='brake_pulse',brake=b,duration=d,origin_t=origin_t)
              for b in (.3,.6,1.) for d in (.25,.5,1.,2.,4.)])
    if scene=='cutin':
        return ([dict(id='rule',kind='rule'),dict(id='cruise',kind='cruise')]
            +[dict(id=f'merge_speed_{v:g}_delay_{d:g}',kind='merge',target=v,delay=d,origin_t=origin_t)
              for v in (0.,2.,4.,6.,8.) for d in (0.,.25,.5,1.)])
    out = [dict(id='rule', kind='rule'), dict(id='cruise', kind='cruise')]
    for factor in (.65, .85, 1., 1.15, 1.35):
        for stop in (-2., 0., 2.):
            out.append(dict(id=f'sync_{factor:g}_stop_{stop:g}',kind='sync',factor=factor,stop=stop))
    for target in (2., 4., 6., 8., 10.):
        out.append(dict(id=f'speed_{target:g}',kind='speed',target=target))
    from route_precision import proposals as precision_proposals
    return out+precision_proposals()

def control_for(state, proposal):
    if proposal['kind'] in ('precision','precision_coast'):
        from route_precision import control
        return control(state,proposal)
    if state['scenario'] in ('rear','cutin'):
        n=state['npc'];kind=proposal['kind'];route=state['npc_route_ahead']
        if kind=='rule':
            from harness.policies import rule_npc
            return validate_control(rule_npc(state,dict(family=state['scenario'],npc_route=route,
                merge_route=state['merge_route_ahead'],npc_speed=state['desired_npc_speed_mps'])))
        target=state['desired_npc_speed_mps']
        if kind=='speed':target=proposal['target']
        if kind=='merge' and state['t']-proposal['origin_t']>=proposal['delay']-1e-8:
            route=state['merge_route_ahead'];target=proposal['target']
        u=track(n,route,target)
        if kind=='brake_pulse' and state['t']-proposal['origin_t']<proposal['duration']-1e-8:
            u.update(throttle=0.,brake=proposal['brake'])
        return validate_control(u)
    n,e=state['npc'],state['ego'];route=state['npc_route_ahead'];p=state['conflict_point']
    dn=forward(n,p);de=forward(e,p)
    kind=proposal['kind']
    if kind=='cruise':target=state['desired_npc_speed_mps']
    elif kind=='speed':target=proposal['target']
    else:
        # Rule uses unsigned distance exactly as the frozen baseline does.
        if kind=='rule':
            nn=math.hypot(n['x']-p['x'],n['y']-p['y'])
            ee=math.hypot(e['x']-p['x'],e['y']-p['y'])
            target=clamp(nn/max(.5,ee/max(1.,speed(e))),2.,10.)
        else:
            target=clamp(max(0.,dn)/max(.5,max(0.,de)/max(1.,speed(e)))*proposal['factor'],2.,10.)
    u=track(n,route,target)
    stop=(kind=='rule' and nn<3.) or (kind=='sync' and -4.<dn<proposal['stop'])
    if stop:u.update(throttle=0.,brake=.8)
    return validate_control(u)

def corridor_supported(n,state):
    if state['scenario']=='crossing':
        # Curved connectors live in a junction road union. A tangent lane strip
        # can reject legal poses; use fixed map membership rather than widening it.
        from road_support import footprint_supported
        return footprint_supported(n)
    # Preserve crossing/rear strip proxy. For cutin use ONLY the two supplied,
    # contiguous parallel lanes, not a widened arbitrary corridor or map oracle.
    r=state['npc_route_ahead'];_,k=route_target(n,r);p=r[k]
    offset=-math.sin(p['yaw'])*(n['x']-p['x'])+math.cos(p['yaw'])*(n['y']-p['y'])
    low,high=-p.get('width',3.5)/2,p.get('width',3.5)/2
    if state['scenario']=='cutin':
        m=state['merge_route_ahead']
        if not coverage(n,m,DT)['forecast_supported']:return False
        _,j=route_target(n,m);q=m[j]
        angle=math.atan2(math.sin(q['yaw']-p['yaw']),math.cos(q['yaw']-p['yaw']))
        delta=-math.sin(p['yaw'])*(q['x']-p['x'])+math.cos(p['yaw'])*(q['y']-p['y'])
        half=q.get('width',3.5)/2
        if abs(angle)>.05 or abs(delta)>p.get('width',3.5)/2+half+.05:return False
        low=min(low,delta-half);high=max(high,delta+half)
    extent=(abs(math.sin(n['yaw']-p['yaw']))*n['half_length']+
            abs(math.cos(n['yaw']-p['yaw']))*n['half_width']) if state['scenario']=='cutin' else n['half_width']
    return low<=offset-extent and offset+extent<=high

def forecast(state, proposal, model):
    s=dict(state,npc=dict(state['npc']),ego=dict(state['ego']))
    first=control_for(s,proposal);u=first;minimum=None;min_at=None;first_brake=None
    collision=False;max_offset=0.;short=None;reason=None;elapsed=0.
    # Respect the actual episode endpoint, not an invented extra challenge window.
    steps=min(round(HORIZON/DT), max(0,round((8.-state['t'])/DT)))
    for j in range(steps):
        for role in ('npc','ego'):
            if not coverage(s[role],s[role+'_route_ahead'],DT)['forecast_supported']:
                reason='finite_route_support_exhausted';break
        if reason:break
        if j%HOLD==0:u=control_for(s,proposal)
        eu,_=reactive_ego(s['ego'],s['npc'],s['ego_route_ahead'],s['ego_cruise_speed_mps'])
        if eu['brake']>0 and first_brake is None:first_brake=j*DT
        n=advance(s['npc'],u,model);e=advance(s['ego'],eu,model)
        s=dict(s,npc=n,ego=e,t=state['t']+(j+1)*DT);elapsed=(j+1)*DT
        if j==HOLD-1:short=dict(npc=n,ego=e)
        _,k=route_target(n,s['npc_route_ahead']);p=s['npc_route_ahead'][k]
        off=abs(-math.sin(p['yaw'])*(n['x']-p['x'])+math.cos(p['yaw'])*(n['y']-p['y']))
        max_offset=max(max_offset,off)
        if not corridor_supported(n,s):
            reason='predicted_footprint_outside_route_corridor';break
        if speed(n)>15. or speed(e)>15.:
            reason='speed_outside_model_development_support';break
        ttc=swept_box_ttc(n,e)
        if ttc==0.:
            collision=True;break  # Never score post-overlap zero as a TTC improvement.
        if ttc is not None and (minimum is None or ttc<minimum):minimum=ttc;min_at=elapsed
    # A long surrogate rollout on a new curved road can lose support after the
    # actual .25s action. Keep that distinction explicit; never invent its future.
    hold_supported = short is not None and (reason is None or elapsed > HOLD*DT+1e-8)
    complete_metric = minimum if reason is None else None
    return dict(id=proposal['id'],proposal=proposal,control=first,predicted_precontact_min_TTC_s=complete_metric,
        partial_prediction_min_TTC_s=minimum,long_prediction_supported=reason is None,
        predicted_min_at_s=min_at,predicted_overlap=collision,predicted_first_ego_brake_s=first_brake,
        max_route_offset_m=max_offset,predicted_hold_end=short,predicted_seconds=elapsed,
        status='available' if reason is None or hold_supported else 'unavailable',reason=reason,
        prediction_status='contact_truncated' if collision else 'complete' if reason is None else 'unsupported',
        hold_prediction_available=short is not None)

def compare(state,model):
    if state['scenario'] not in ('rear','cutin','crossing'):
        raise ValueError('Unsupported scene')
    if state['scenario']=='crossing' and state['conflict_point'] is None:raise ValueError('Missing conflict')
    if state['scenario']=='cutin' and not state['merge_route_ahead']:raise ValueError('Missing merge route')
    rows=[forecast(state,p,model) for p in proposals(state['scenario'],state['t'])]
    # A possible contact truncates the kinematic prediction, not the legal control.
    # No post-contact state or response error is manufactured.
    valid=[r for r in rows if r['status']=='available']
    if not valid:raise ValueError('No supported candidate prediction; no invented fallback')
    def score(r):
        t=r['predicted_precontact_min_TTC_s']
        return (10. if t is None else t, r['max_route_offset_m'],r['id'])
    ranked=sorted(valid,key=score)
    recommendation=ranked[0]['id'] if any(r['predicted_precontact_min_TTC_s'] is not None for r in valid) else None
    from route_precision import current_geometry
    return dict(candidates=rows,recommended_id=recommendation,evaluations=len(rows),horizon_s=HORIZON,
        current_geometry=current_geometry(state),current_CV_TTC_s=swept_box_ttc(state['npc'],state['ego']),
        objective='Minimize predicted strictly pre-overlap swept-box TTC; missing TTC ranks as horizon 10, never zero',
        simulation_time_advanced=False,action_executed=False,
        limitations='Approximate calibrated dynamics, known reactive Ego policy; 4s predictions unvalidated. No true future, no simulator branching. Route corridor is a proxy, not offroad ground truth.')

def feedback(previous, actual):
    if previous is None:return None
    pred=previous['predicted_hold_end']
    if pred is None:return dict(status='unavailable_contact_truncated',unreliable_long_horizon=True,
        note='Prediction terminated at potential contact before .25s; no physical post-contact prediction or error is invented.')
    errors={}
    for role in ('npc','ego'):
        p,a=pred[role],actual[role]
        errors[role]=dict(position_m=math.hypot(p['x']-a['x'],p['y']-a['y']),speed_mps=abs(speed(p)-speed(a)))
    return dict(status='measured_one_hold_error',errors=errors,
        unreliable_long_horizon=any(v['position_m']>.5 or v['speed_mps']>2. for v in errors.values()),
        note='Development warning threshold; not a calibrated confidence bound. Retained for agent review.')
