# -*- coding: utf-8 -*-
"""CARLA body frame: +x forward, +y right, +steer right; same for every treatment."""
import math
from .policies import route_target
from .route_coverage import coverage
def local(n,p):
    dx=p['x']-n['x'];dy=p['y']-n['y'];c=math.cos(n['yaw']);s=math.sin(n['yaw'])
    return {'forward_m':c*dx+s*dy,'right_m':-s*dx+c*dy}
def enrich(state):
    n=state['npc'];e=state['ego'];route=(state['merge_route_ahead'] if state['merge_route_ahead'] is not None else state['npc_route_ahead'])
    support=coverage(n,route)
    target=route_target(n,route,max(7,math.hypot(n['vx'],n['vy'])*1.2))[0] if support['forecast_supported'] else None
    rel=local(n,e);c=math.cos(n['yaw']);s=math.sin(n['yaw']);dvx=e['vx']-n['vx'];dvy=e['vy']-n['vy']
    rel.update(relative_forward_speed_mps=c*dvx+s*dvy,relative_right_speed_mps=-s*dvx+c*dvy)
    state['body_frame']={'convention':'+forward is ahead; +right is RIGHT; positive steer turns RIGHT, negative LEFT. CARLA world uses x/y, yaw radians. No future measurements.',
      'ego_relative':rel,'route_support':support,'target_route_lookahead':local(n,target) if target else None,'target_heading_error_rad':math.atan2(math.sin(target['yaw']-n['yaw']),math.cos(target['yaw']-n['yaw'])) if target else None,
      'target_route_points':[local(n,p) for p in route],'conflict':local(n,state['conflict_point']) if state['conflict_point'] else None}
    return state
