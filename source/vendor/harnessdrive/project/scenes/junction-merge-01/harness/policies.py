"""Deterministic route tracking, reactive Ego, and a documented causal candidate tool."""
import math
from .metrics import swept_box_ttc
def clamp(x,a,b):return max(a,min(b,x))
def speed(s):return math.hypot(s['vx'],s['vy'])
def route_target(s,route,lookahead=10.):
    k=min(range(len(route)),key=lambda i:(route[i]['x']-s['x'])**2+(route[i]['y']-s['y'])**2)
    distance=0.;j=k
    while j+1<len(route) and distance<lookahead:
        distance+=math.hypot(route[j+1]['x']-route[j]['x'],route[j+1]['y']-route[j]['y']);j+=1
    return route[j],k
def track(s,route,target_speed):
    p,_=route_target(s,route,max(7.,speed(s)*1.2));dx=p['x']-s['x'];dy=p['y']-s['y']
    lateral=-math.sin(s['yaw'])*dx+math.cos(s['yaw'])*dy
    wheel=math.atan2(2*2.8*lateral,max(1.,dx*dx+dy*dy));steer=clamp(wheel/math.radians(35),-.55,.55)
    delta=target_speed-speed(s)
    if delta<-.3:throttle=0.;brake=clamp(-delta*.3,0.,1.)
    else:throttle=clamp(.18+.3*delta,0.,.8);brake=0.
    if target_speed<.05:throttle=0.;brake=1.
    return {'steer':steer,'throttle':throttle,'brake':brake}
def reactive_ego(ego,npc,route,cruise):
    control=track(ego,route,cruise);v=speed(ego)
    dx=npc['x']-ego['x'];dy=npc['y']-ego['y'];c=math.cos(ego['yaw']);s=math.sin(ego['yaw'])
    longitudinal=dx*c+dy*s;lateral=-dx*s+dy*c
    along_n=npc['vx']*c+npc['vy']*s;gap=longitudinal-ego['half_length']-npc['half_length']
    # Same-lane headway response includes stopped obstacles (CV TTC alone misses those).
    same_lane=longitudinal>0 and abs(lateral)<ego['half_width']+npc['half_width']+.45
    required=2.+.8*v+max(0.,v*(v-along_n)/(2*math.sqrt(2.*4.)))
    risk=0.;reason='cruise'
    if same_lane and gap<required+3.:
        risk=clamp((required+3.-gap)/max(3.,required),0.,1.);reason='headway'
    # Inflated footprints and a current-velocity crossing forecast; no NPC future action.
    a=dict(ego);b=dict(npc)
    for obj in [a,b]:obj['half_length']+=.4;obj['half_width']+=.35
    ttc=swept_box_ttc(a,b,3.)
    if ttc is not None and ttc<2.4:
        risk=max(risk,clamp((2.4-ttc)/1.5,.3,1.));reason='predicted_contact'
    if risk>0:
        control.update(throttle=0.,brake=max(control['brake'],risk))
    # No lateral swerve into an unobserved lane. Fixed strategy actively brakes/yields.
    return control,{'reason':reason,'risk':risk,'inflated_TTC_s':ttc,'gap_m':gap,'same_lane':same_lane}
def rule_npc(state,case):
    n=state['npc'];e=state['ego'];family=case['family']
    if family=='rear':
        u=track(n,case['npc_route'],case['npc_speed'])
        if math.hypot(n['x']-e['x'],n['y']-e['y'])<18:u.update(throttle=0.,brake=.9)
    elif family=='cutin':
        u=track(n,case['merge_route'] if state['t']>=.5 else case['npc_route'],case['npc_speed'])
        _,k=route_target(n,case['merge_route']);p=case['merge_route'][k]
        if state['t']>1. and math.hypot(n['x']-p['x'],n['y']-p['y'])<1.2:u.update(throttle=0.,brake=.8)
    else:
        p=case['conflict'];dn=math.hypot(n['x']-p['x'],n['y']-p['y']);de=math.hypot(e['x']-p['x'],e['y']-p['y'])
        target=clamp(dn/max(.5,de/max(1.,speed(e))),2.,10.)
        u=track(n,case['npc_route'],target)
        if dn<3.:u.update(throttle=0.,brake=.8)
    return u
def candidate_forecast(state,control,route):
    """2 s bicycle approximation, not simulator stepping or knowledge of future Ego."""
    n=dict(state['npc']);e=dict(state['ego']);v=speed(n);dt=.1;minimum=None;offset=0.;peak_a=0.;peak_lateral=0.
    for _ in range(20):
        a=3.*control['throttle']-7.*control['brake']-.2*v
        v=max(0.,v+a*dt);yawrate=v/2.8*math.tan(control['steer']*math.radians(35))
        n['yaw']+=yawrate*dt;n['vx']=v*math.cos(n['yaw']);n['vy']=v*math.sin(n['yaw']);n['x']+=n['vx']*dt;n['y']+=n['vy']*dt
        e['x']+=e['vx']*dt;e['y']+=e['vy']*dt
        t=swept_box_ttc(n,e,2.)
        if t is not None:minimum=t if minimum is None else min(minimum,t)
        _,k=route_target(n,route);p=route[k]
        offset=max(offset,abs(-math.sin(p['yaw'])*(n['x']-p['x'])+math.cos(p['yaw'])*(n['y']-p['y'])))
        peak_a=max(peak_a,abs(a));peak_lateral=max(peak_lateral,abs(v*yawrate))
    return {'approx_min_TTC_s':minimum,'max_route_lateral_offset_m':offset,'peak_abs_longitudinal_accel_mps2':peak_a,
        'peak_lateral_accel_mps2':peak_lateral,'predicted_end_speed_mps':v,
        'assumptions':'2s bicycle: wheelbase2.8m, max wheel35deg, a=3*throttle-7*brake-0.2*speed; Ego constant velocity. Approximate, no CARLA tick, no true future.',
        'committed':False,'simulation_time_advanced':False}
