# -*- coding: utf-8 -*-
"""SI metrics; TTC is constant-velocity swept oriented-box contact time."""
import math
import statistics

def swept_box_ttc(a,b,horizon=10.0):
    """a,b: x,y,vx,vy,yaw(rad),half_length,half_width; None means no contact."""
    axes=[]
    for obj in (a,b):
        c,s=math.cos(obj['yaw']),math.sin(obj['yaw']);axes.extend([(c,s),(-s,c)])
    begin,end=0.0,horizon
    for ux,uy in axes:
        d=(b['x']-a['x'])*ux+(b['y']-a['y'])*uy
        v=(b['vx']-a['vx'])*ux+(b['vy']-a['vy'])*uy
        radius=0.0
        for obj in (a,b):
            c,s=math.cos(obj['yaw']),math.sin(obj['yaw'])
            radius+=obj['half_length']*abs(c*ux+s*uy)+obj['half_width']*abs(-s*ux+c*uy)
        if abs(v)<1e-9:
            if abs(d)>radius:return None
        else:
            lo,hi=sorted([(-radius-d)/v,(radius-d)/v])
            begin=max(begin,lo);end=min(end,hi)
            if begin>end:return None
    return begin if begin<=end else None

def feature_rows(rows):
    result=[];previous=None;previous_accel=None
    for r in rows:
        n=r['npc'];speed=math.hypot(n['vx'],n['vy'])
        f={'t':r['t'],'speed_mps':speed,'accel_mps2':None,'curvature_inv_m':None,'jerk_mps3':None,
           'TTC_s':swept_box_ttc(n,r['ego']) if r.get('ego') else None}
        if previous:
            dt=r['t']-previous['t'];p=previous['npc']
            if dt<=0:raise ValueError('Trajectory times must strictly increase')
            ax=(n['vx']-p['vx'])/dt;ay=(n['vy']-p['vy'])/dt
            f['accel_mps2']=ax*math.cos(n['yaw'])+ay*math.sin(n['yaw'])
            yaw_delta=math.atan2(math.sin(n['yaw']-p['yaw']),math.cos(n['yaw']-p['yaw']))
            if speed>0.5:f['curvature_inv_m']=yaw_delta/(dt*speed)
            if previous_accel is not None:
                f['jerk_mps3']=(f['accel_mps2']-previous_accel)/dt
            previous_accel=f['accel_mps2']
        result.append(f);previous=r
    return result

def percentile(values,q):
    xs=sorted(values)
    if not xs:return None
    p=(len(xs)-1)*q;i=int(p);a=p-i
    return xs[i]*(1-a)+xs[min(i+1,len(xs)-1)]*a

def summary(rows,events):
    features=feature_rows(rows);result={'samples':len(rows),'simulated_seconds':rows[-1]['t']-rows[0]['t'] if len(rows)>1 else 0}
    result['collision_ego']=any(e['other_role']=='ego' for e in events)
    result['collision_any']=bool(events)
    result['collision_events_ego']=sum(e['other_role']=='ego' for e in events)
    ttcs=[f['TTC_s'] for f in features if f['TTC_s'] is not None]
    result['min_TTC_s']=min(ttcs) if ttcs else None
    result['TTC_no_contact_samples']=sum(f['TTC_s'] is None for f in features)
    result['distance_traveled_m']=sum(math.hypot(b['npc']['x']-a['npc']['x'],b['npc']['y']-a['npc']['y']) for a,b in zip(rows,rows[1:]))
    for name in ['speed_mps','accel_mps2','curvature_inv_m','jerk_mps3']:
        xs=[f[name] for f in features if f[name] is not None]
        result[name]={'valid_samples':len(xs),'mean':statistics.fmean(xs) if xs else None,
            'abs_p95':percentile([abs(x) for x in xs],.95)}
    return result,features

def wilson(success,total,z=1.96):
    if total==0:return None
    p=success/total;den=1+z*z/total
    center=(p+z*z/(2*total))/den
    half=z*math.sqrt(p*(1-p)/total+z*z/(4*total*total))/den
    return [max(0,center-half),min(1,center+half)]
