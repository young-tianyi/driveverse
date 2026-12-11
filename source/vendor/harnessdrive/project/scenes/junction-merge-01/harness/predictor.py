# -*- coding: utf-8 -*-
"""v8 quarter-second forecasts and actionable signed geometry; never applies controls."""
import json,math

from .policies import reactive_ego,track,route_target,speed
from .metrics import swept_box_ttc
from .dynamics import advance,wrap
from .route_coverage import coverage
def line_distance(n,route):
    best=float('inf')
    for a,b in zip(route,route[1:]):
        dx=b['x']-a['x'];dy=b['y']-a['y'];q=max(0,min(1,((n['x']-a['x'])*dx+(n['y']-a['y'])*dy)/max(1e-9,dx*dx+dy*dy)))
        best=min(best,math.hypot(n['x']-a['x']-q*dx,n['y']-a['y']-q*dy))
    return best

def geometry(n,route):
    support=coverage(n,route)
    if not support['forecast_supported']:
        return {'signed_target_route_offset_m':None,'target_heading_error_deg':None,'target_right_m':None,'route_support':support}
    p,k=route_target(n,route,max(7.,speed(n)*1.2));near=route[k]
    signed=-math.sin(near['yaw'])*(n['x']-near['x'])+math.cos(near['yaw'])*(n['y']-near['y'])
    return {'signed_target_route_offset_m':signed,'target_heading_error_deg':math.degrees(wrap(p['yaw']-n['yaw'])),'target_right_m':-math.sin(n['yaw'])*(p['x']-n['x'])+math.cos(n['yaw'])*(p['y']-n['y'])}
def alternatives(state,control):
    from .control import validate_control
    control=validate_control(control)
    route=(state['merge_route_ahead'] if state['merge_route_ahead'] is not None else state['npc_route_ahead'])
    options=[{'name':'original','control':dict(control)}, {'name':'reduced_turn','control':dict(control,steer=control['steer']*.5)}]
    if coverage(state['npc'],route)['forecast_supported']:
        options.append({'name':'route_alignment','control':dict(control,steer=track(state['npc'],route,state['desired_npc_speed_mps'])['steer'])})
    options += [{'name':'reduced_throttle','control':dict(control,throttle=control['throttle']*.5)},
                {'name':'light_braking','control':dict(control,throttle=0.,brake=max(.3,control['brake']))},
                {'name':'strong_braking','control':dict(control,throttle=0.,brake=max(.7,control['brake']))}]
    unique=[]
    for option in options:
        option['control']=validate_control(option['control'])
        if option['control'] not in [x['control'] for x in unique]:unique.append(option)
    return unique

def forecast(state,control,model):
    n=dict(state['npc']);e=dict(state['ego'])
    if 'brake_repair' in model and any(type(x.get('speed_acceleration')) not in (int,float) or not math.isfinite(x['speed_acceleration']) for x in (n,e)):
        return {'status':'unavailable','reason':'missing_causal_acceleration','candidate_hold_s':.25,'action_not_modified':True,'simulation_time_advanced':False,'predicted_end':None,'predicted_min_CV_TTC_s':None}
    route=(state['merge_route_ahead'] if state['merge_route_ahead'] is not None else state['npc_route_ahead']);eroute=state['ego_route_ahead']
    support={'npc':coverage(n,state['npc_route_ahead']),'ego':coverage(e,eroute),'target':coverage(n,route)}
    if not all(x['forecast_supported'] for x in support.values()):
        return {'status':'unavailable','reason':'insufficient_supplied_route','route_support':support,'candidate_hold_s':.25,'action_not_modified':True,'simulation_time_advanced':False,'predicted_end':None,'predicted_min_CV_TTC_s':None}
    corridor=lambda x:min(line_distance(x,r) for r in [state['npc_route_ahead'],eroute])
    initial=corridor(n);first_cross=0. if initial>1.75 else None;maximum=initial;ttc=[]
    current=geometry(n,route);current_ttc=swept_box_ttc(n,e,10.)
    for i in range(5):
        eu,_=reactive_ego(e,n,eroute,state['ego_cruise_speed_mps']);n=advance(n,control,model);e=advance(e,eu,model)
        if not all(coverage(actor,r,horizon=0)['forecast_supported'] for actor,r in [(n,route),(n,state['npc_route_ahead']),(e,eroute)]):
            return {'status':'unavailable','reason':'predicted_path_exceeds_supplied_route','candidate_hold_s':.25,'action_not_modified':True,'simulation_time_advanced':False,'predicted_end':None,'predicted_min_CV_TTC_s':None}
        distance=corridor(n);maximum=max(maximum,distance)
        if distance>1.75 and first_cross is None:first_cross=(i+1)*.05
        t=swept_box_ttc(n,e,10.)
        if t is not None:ttc.append(t)
    final=geometry(n,route);end=corridor(n)
    steer=abs(control['steer']);v=speed(state['npc'])
    return {'candidate_hold_s':.25,'current':current,'predicted_end':final,'current_corridor_distance_m':initial,'end_corridor_distance_m':end,'max_corridor_distance_m':maximum,'end_minus_current_distance_m':end-initial,'already_outside_corridor':initial>1.75,'first_predicted_corridor_exit_s':first_cross,'corridor_warning':maximum>1.75,'current_independent_geometry_TTC_s':current_ttc,'predicted_min_CV_TTC_s':min(ttc) if ttc else None,'predicted_state':{'npc':n,'ego':e},'validation_error_reference':{'turn_position_P95_m':model['turn_validation']['position_m']['p95'],'turn_yaw_P95_deg':model['turn_validation']['yaw_deg']['p95'],'not_a_confidence_bound':True},'out_of_development_support':v>15 or steer>.5,'meaning':'Corridor is a 1.75m centerline proxy, not exact map legality; current/end and maximum distinguish recovery from new departure. Signed route offset positive is right of route, positive heading error/target-right indicates target to RIGHT; countersteering may be appropriate. Forecast uses .25s held action and approximate reactive Ego only; CV TTC is not realized collision time. No guaranteed counterfactual benefit.','action_not_modified':True,'simulation_time_advanced':False}
