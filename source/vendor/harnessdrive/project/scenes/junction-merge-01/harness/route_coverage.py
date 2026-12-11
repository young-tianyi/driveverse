# -*- coding: utf-8 -*-
"""Finite supplied route support, never manufactured future geometry."""
import math

def validate_route(route, optional=False):
    if route is None and optional:return None
    if not isinstance(route,list) or len(route)>256:raise ValueError('Invalid bounded route')
    clean=[]
    for p in route:
        if not isinstance(p,dict):raise ValueError('Invalid route point')
        q={}
        for k in ('x','y','yaw','width'):
            if k not in p:
                if k=='width':continue
                raise ValueError('Missing route '+k)
            v=p[k]
            if isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v):raise ValueError('Invalid route '+k)
            if k=='width' and v<=0:raise ValueError('Invalid route width')
            q[k]=v
        clean.append(q)
    return clean

def coverage(actor,route,horizon=.25):
    """Support guard, not road legality or probabilistic confidence."""
    route=validate_route(route)
    lengths=[math.hypot(b['x']-a['x'],b['y']-a['y']) for a,b in zip(route,route[1:])]
    best=None
    for i,(a,b) in enumerate(zip(route,route[1:])):
        length=lengths[i]
        if length<1e-6:continue
        dx=b['x']-a['x'];dy=b['y']-a['y']
        raw=((actor['x']-a['x'])*dx+(actor['y']-a['y'])*dy)/(length*length)
        q=min(1.,max(0.,raw));distance=math.hypot(actor['x']-a['x']-q*dx,actor['y']-a['y']-q*dy)
        item=(distance,i,raw,(1-q)*length+sum(lengths[i+1:]))
        if best is None or item[0]<best[0]:best=item
    required=math.hypot(actor['vx'],actor['vy'])*horizon+4.*horizon*horizon/2+actor['half_length']
    if best is None:reason='empty_or_single_point' if len(route)<2 else 'degenerate_segments';remaining=0.;local=False
    else:
        _,i,raw,remaining=best
        local=0<=raw<=1
        reason='endpoint_context_only' if not local else 'insufficient_forward_coverage' if remaining<required else 'supported'
    return {'status':reason,'points':len(route),'local_segment_available':local,
            'remaining_supplied_route_m':remaining,'required_horizon_support_m':required,
            'forecast_supported':reason=='supported',
            'limitations':'Finite supplied centerline only. Four m/s^2 guard is a development assumption, not a physical bound. No extrapolation, future map, road legality or safety certification.'}

def supplied_slice(actor,route,points=25):
    """Include one existing predecessor; never extend the map beyond its endpoint."""
    if not route:return []
    k=min(range(len(route)),key=lambda i:(route[i]['x']-actor['x'])**2+(route[i]['y']-actor['y'])**2)
    return route[max(0,k-1):min(len(route),k+points)]
