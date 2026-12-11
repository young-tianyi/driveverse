"""Causal NPC candidates on the supplied route; no simulator or outcome access."""
import math
from harness.policies import speed,clamp,track
from harness.control import validate_control

def project(actor,route):
    best=None;arc=0.
    for i,(a,b) in enumerate(zip(route,route[1:])):
        dx=b['x']-a['x'];dy=b['y']-a['y'];length=math.hypot(dx,dy)
        if length<1e-9:continue
        f=clamp(((actor['x']-a['x'])*dx+(actor['y']-a['y'])*dy)/length**2,0.,1.)
        x=a['x']+f*dx;y=a['y']+f*dy;yaw=math.atan2(dy,dx)
        distance=math.hypot(actor['x']-x,actor['y']-y)
        item=dict(distance_m=distance,signed_offset_m=-math.sin(yaw)*(actor['x']-x)+math.cos(yaw)*(actor['y']-y),arc_m=arc+f*length,segment=i,fraction=f,x=x,y=y,yaw=yaw)
        if best is None or distance<best['distance_m']:best=item
        arc+=length
    if best is None:raise ValueError('No nondegenerate supplied route segment')
    return best

def ahead(route,start_arc,lookahead,offset):
    target=start_arc+lookahead;arc=0.
    for a,b in zip(route,route[1:]):
        length=math.hypot(b['x']-a['x'],b['y']-a['y'])
        if length<1e-9:continue
        if arc+length>=target:
            f=clamp((target-arc)/length,0.,1.)
            yaw=a['yaw']+f*math.atan2(math.sin(b['yaw']-a['yaw']),math.cos(b['yaw']-a['yaw']))
            return dict(x=a['x']+f*(b['x']-a['x'])-offset*math.sin(yaw),y=a['y']+f*(b['y']-a['y'])+offset*math.cos(yaw))
        arc+=length
    raise ValueError('Precision target exceeds supplied route; no extrapolation')

def control(state,proposal):
    n=state['npc'];route=state['npc_route_ahead'];projection=project(n,route)
    p=ahead(route,projection['arc_m'],proposal['lookahead'],proposal['offset'])
    dx=p['x']-n['x'];dy=p['y']-n['y'];lateral=-math.sin(n['yaw'])*dx+math.cos(n['yaw'])*dy
    steer=clamp(math.atan2(2*2.8*lateral,max(1.,dx*dx+dy*dy))/math.radians(35),-.55,.55)
    u=track(n,route,proposal.get('target',state['desired_npc_speed_mps']));u['steer']=steer
    u['brake']=min(u['brake'],proposal['brake_limit'])
    if proposal['kind']=='precision_coast':u.update(throttle=0.,brake=0.)
    return validate_control(u)

def proposals():
    out=[]
    for lookahead in (3.5,5.):
        for offset in (0.,.35):
            for target in (3.5,4.5,5.5,6.5):
                out.append(dict(id=f'precision_v{target:g}_L{lookahead:g}_O{offset:g}',kind='precision',target=target,lookahead=lookahead,offset=offset,brake_limit=.12))
            out.append(dict(id=f'precision_coast_L{lookahead:g}_O{offset:g}',kind='precision_coast',lookahead=lookahead,offset=offset,brake_limit=0.))
    return out

def current_geometry(state):
    p=project(state['npc'],state['npc_route_ahead'])
    return dict(signed_route_offset_m=p['signed_offset_m'],route_distance_m=p['distance_m'],heading_error_rad=math.atan2(math.sin(p['yaw']-state['npc']['yaw']),math.cos(p['yaw']-state['npc']['yaw'])))
