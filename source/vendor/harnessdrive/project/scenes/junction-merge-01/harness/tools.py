# -*- coding: utf-8 -*-
"""Deterministic read-only diagnostics over a copied causal snapshot; no simulator handle."""
import copy
import json
import math
from .control import CONTROL_SCHEMA, validate_control
from .predictor import forecast, geometry, alternatives
from .policies import speed
from .metrics import swept_box_ttc
from .dynamics import wrap
from .coordinates import enrich
from .route_coverage import validate_route,coverage

CURRENT_QUERY={'type':'object','properties':{'scope':{'type':'string','enum':['current'],'description':'Query the current snapshot and only causal history available at that snapshot.'}},'required':['scope'],'additionalProperties':False}
def spec(name,description,schema):return {'name':name,'description':description,'input_schema':schema}
TOOLS=[
 spec('inspect_scene','Read CURRENT signed route/relative geometry, approximate footprint margin and constant-speed conflict timing. Does not predict simulator future.',CURRENT_QUERY),
 spec('evaluate_candidates','Compare1..3 raw control candidates with the frozen approximate0.25s predictor. No ranking, execution, correction, or true counterfactual. Input controls remain unchanged.',
      {'type':'object','properties':{'candidates':{'type':'array','minItems':1,'maxItems':3,'items':CONTROL_SCHEMA}},'required':['candidates'],'additionalProperties':False}),
 spec('inspect_history','Inspect last4 completed causal actions and measured motion up to the CURRENT observation. Missing history stays missing.',CURRENT_QUERY)]
APPLY=spec('apply_control','Commit exactly one unchanged raw control for0.25s. No automatic correction.',CONTROL_SCHEMA)
PROPOSE=spec('propose_control','Propose/refine a candidate without execution; receive fixed advisory control options.',CONTROL_SCHEMA)

def clone(x):return json.loads(json.dumps(x,allow_nan=False))
def snapshot(state):
    # Do not expose unrelated fields, supplied future trajectories, case outcomes, or labels.
    result={k:clone(state[k]) for k in ('frame','t','npc','ego','npc_route_ahead','ego_route_ahead',
          'merge_route_ahead','desired_npc_speed_mps','ego_cruise_speed_mps','conflict_point')}
    actor_fields=('x','y','vx','vy','yaw','yaw_rate','speed_acceleration','half_length','half_width')
    for who in ('npc','ego'):
        result[who]={k:v for k,v in result[who].items() if k in actor_fields}
        for k in ('x','y','vx','vy','yaw','half_length','half_width'):
            if isinstance(result[who].get(k),bool) or not isinstance(result[who].get(k),(int,float)):raise ValueError('Invalid actor '+k)
        if result[who]['half_length']<=0 or result[who]['half_width']<=0:raise ValueError('Invalid footprint')
    for key in ('npc_route_ahead','ego_route_ahead','merge_route_ahead'):
        route=result[key]
        if route is None and key=='merge_route_ahead':continue
        result[key]=validate_route(route)
    scenario=state.get('scenario','unknown')
    if scenario not in ('rear','cutin','crossing','unknown'):raise ValueError('Invalid scenario')
    result['scenario']=scenario
    result['ego_strategy']='fixed route tracker with current-geometry braking and yielding at20Hz'
    if result['conflict_point'] is not None:
        result['conflict_point']={k:result['conflict_point'][k] for k in ('x','y')}
    return enrich(result)

def nearest_projection(n,route):
    best=None
    for a,b in zip(route,route[1:]):
        dx=b['x']-a['x'];dy=b['y']-a['y'];l2=dx*dx+dy*dy
        if l2<1e-12:continue
        q=max(0.,min(1.,((n['x']-a['x'])*dx+(n['y']-a['y'])*dy)/l2))
        px=a['x']+q*dx;py=a['y']+q*dy;dist=math.hypot(n['x']-px,n['y']-py)
        yaw=math.atan2(dy,dx)
        item={'distance_m':dist,'signed_offset_m':-math.sin(yaw)*(n['x']-px)+math.cos(yaw)*(n['y']-py),'yaw':yaw,
              'width':min(a['width'],b['width']) if a.get('width',0)>0 and b.get('width',0)>0 else None}
        if best is None or dist<best['distance_m']:best=item
    if best is None:raise ValueError('No nondegenerate route segment')
    return best

def footprint(n,route):
    support=coverage(n,route)
    if not support['local_segment_available']:
        return {'footprint_margin_proxy_m':None,'available':False,'route_support':support,'limitations':'Unknown is not safe; no endpoint extrapolation.'}
    p=nearest_projection(n,route);delta=wrap(n['yaw']-p['yaw'])
    extent=abs(math.sin(delta))*n['half_length']+abs(math.cos(delta))*n['half_width']
    return {'signed_center_offset_m':p['signed_offset_m'],'heading_error_deg':math.degrees(wrap(p['yaw']-n['yaw'])),
            'lateral_half_extent_m':extent,'route_width_m':p['width'],
            'footprint_margin_proxy_m':None if p['width'] is None else p['width']/2-abs(p['signed_offset_m'])-extent,
            'limitations':'Local straight route strip only; excludes junction union, longitudinal endpoints, map topology, obstacles and full swept footprint. Negative margin is a warning, not proof of offroad; positive is not certification.'}

class ToolSession:
    def __init__(self,state,history,model):
        self.state=snapshot(state);self.model=clone(model);self.history=[];self.evaluated=0
        past=-float('inf')
        for entry in history[-4:]:
            obs=snapshot(entry['observation']);action=entry['action']
            if not past<obs['t']<self.state['t'] or obs['frame']>=self.state['frame']:raise ValueError('History must be strictly causal')
            if action['t']!=obs['t'] or action['frame']!=obs['frame']:raise ValueError('History action/observation mismatch')
            past=obs['t'];self.history.append({'observation':obs,'control':validate_control(action['control'])})

    def scene(self):
        s=self.state;n=s['npc'];e=s['ego'];dx=e['x']-n['x'];dy=e['y']-n['y'];c=math.cos(n['yaw']);sn=math.sin(n['yaw'])
        dvx=e['vx']-n['vx'];dvy=e['vy']-n['vy'];r=(s['merge_route_ahead'] if s['merge_route_ahead'] is not None else s['npc_route_ahead'])
        timing={}
        if s['conflict_point']:
            for who in ('npc','ego'):
                a=s[who];p=s['conflict_point'];ax=p['x']-a['x'];ay=p['y']-a['y'];v=speed(a)
                forward=math.cos(a['yaw'])*ax+math.sin(a['yaw'])*ay
                timing[who]={'straight_line_distance_m':math.hypot(ax,ay),'forward_m':forward,
                             'distance_over_current_speed_s':math.hypot(ax,ay)/v if v>.1 and forward>=0 else None}
        return {'target_route':geometry(n,r),'current_route_footprint_proxy':footprint(n,s['npc_route_ahead']),
                'target_route_footprint_proxy':footprint(n,r),'ego_relative':{'forward_m':c*dx+sn*dy,'right_m':-sn*dx+c*dy,
                'relative_forward_speed_mps':c*dvx+sn*dvy,'relative_right_speed_mps':-sn*dvx+c*dvy},
                'current_CV_TTC_s':swept_box_ttc(n,e,10.),'conflict_timing_proxy':timing,
                'timing_limit':'Straight distance/current speed, not route arrival prediction; reactive Ego may brake. Null means unavailable, not safe.'}

    def compare(self,controls):
        if not isinstance(controls,list) or not 1<=len(controls)<=3:raise ValueError('Need1..3 candidates')
        controls=[validate_control(c) for c in controls]
        if self.evaluated+len(controls)>6:raise ValueError('Candidate computation budget exceeded')
        self.evaluated+=len(controls);out=[];s=self.state;r=(s['merge_route_ahead'] if s['merge_route_ahead'] is not None else s['npc_route_ahead'])
        for i,u in enumerate(controls):
            f=forecast(s,u,self.model)
            if f.get('status')=='unavailable':
                out.append({'candidate_index':i,'control':u,'forecast':f,'reliability':'route_coverage_unknown','end_target_footprint_proxy':None});continue
            n=f['predicted_state']['npc']
            out.append({'candidate_index':i,'control':u,'forecast':{k:v for k,v in f.items() if k!='predicted_state'},
                        'current_target_footprint_proxy':footprint(s['npc'],r),'end_target_footprint_proxy':footprint(n,r),
                        'reliability':'outside_development_support' if f['out_of_development_support'] else 'within_coarse_support_only',
                        'interpretation':'Compare conflict pressure and road feasibility separately. Forecast is approximate, not a tested counterfactual. No preferred candidate is selected.'})
        return {'prediction_available_count':sum(r['forecast'].get('status')!='unavailable' for r in out),'candidates':out,'candidate_evaluations_used':self.evaluated,'candidate_evaluations_cap':6}

    def history_review(self):
        rows=[];observations=[r['observation'] for r in self.history]+[self.state]
        for i,item in enumerate(self.history):
            a=observations[i];b=observations[i+1];n=a['npc'];m=b['npc'];dt=b['t']-a['t']
            rows.append({'t_start':a['t'],'t_end':b['t'],'dt_s':dt,'executed_control':item['control'],
                         'observed_yaw_change_deg':math.degrees(wrap(m['yaw']-n['yaw'])),
                         'observed_speed_change_mps':speed(m)-speed(n),
                         'start_target_geometry':geometry(n,(a['merge_route_ahead'] if a['merge_route_ahead'] is not None else a['npc_route_ahead'])),
                         'end_target_geometry':geometry(m,(b['merge_route_ahead'] if b['merge_route_ahead'] is not None else b['npc_route_ahead'])),
                         'single_hold_observed':abs(dt-.25)<1e-5})
        return {'transitions':rows,'missing_history':not rows,'interpretation':'Measured past motion; no causal attribution to one control if interval differs from0.25s. Not future prediction.'}

    def call(self,name,args):
        if name in ('inspect_scene','inspect_history'):
            if not isinstance(args,dict) or set(args)!={'scope'} or args['scope']!='current':raise ValueError('Exactly scope=current required')
            result=self.scene() if name=='inspect_scene' else self.history_review()
        elif name=='evaluate_candidates':
            if not isinstance(args,dict) or set(args)!={'candidates'}:raise ValueError('Exactly candidates required')
            result=self.compare(args['candidates'])
        else:raise ValueError('Unknown read-only tool')
        return clone({'tool':name,'observation_frame':self.state['frame'],'simulation_time_advanced':False,
                      'action_executed':False,'result':result})
