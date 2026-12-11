"""Causal vehicle-body occupancy for traffic execution (no model calls).

Background vehicles consider every physical participant, including Ego. Event
vehicle actors consider non-Ego bodies only. Walking actors also account for
Ego's moving body (v7), allowing short gaps that actually clear the corridor.
Uses the actual assigned paths/steering state; never reads recorded future motion.
"""
from __future__ import annotations
import math
import numpy as np


def body_separation(p, h, size, q, g, other_size):
    """Signed separating-axis clearance for oriented rectangles, batched in time.

    Positive means separated; negative means all four axes overlap. Unlike centre
    distance / lane-centre intersections this includes noses, tails and corners.
    """
    normal = np.stack([-h[...,1],h[...,0]],axis=-1)
    other_normal = np.stack([-g[...,1],g[...,0]],axis=-1)
    axes = np.stack([h,normal,g,other_normal],axis=-2)
    delta = q-p
    own = (np.abs(np.sum(axes*h[...,None,:],axis=-1))*size[0]
           +np.abs(np.sum(axes*normal[...,None,:],axis=-1))*size[1])*.5
    other = (np.abs(np.sum(axes*g[...,None,:],axis=-1))*other_size[0]
             +np.abs(np.sum(axes*other_normal[...,None,:],axis=-1))*other_size[1])*.5
    return (np.abs(np.sum(delta[...,None,:]*axes,axis=-1))-own-other).max(axis=-1)


def travel(speed, accel, times):
    active=np.minimum(times,speed/max(1e-9,-accel)) if accel<0 else times
    return np.maximum(0.,speed*active+.5*accel*active*active)


def walking_travel(speed, accel, times, ceiling):
    if accel<=0:return travel(speed,accel,times)
    reach=max(0.,ceiling-speed)/accel
    active=np.minimum(times,reach)
    return speed*active+.5*accel*active*active+ceiling*np.maximum(0.,times-reach)


def path_poses(path, distances):
    # Vectorised equivalent of SmoothPath.pose, preserving its arc-length map.
    parameter=np.interp(distances,path.arc,path.parameter)
    p=path.curve(parameter)[...,:2];h=path.curve(parameter,1)[...,:2]
    return p,h/np.maximum(1e-9,np.linalg.norm(h,axis=-1,keepdims=True))


class TrafficOccupancy:
    def __init__(self, env, accelerations):
        self.env=env; self.accelerations=accelerations.copy()
        p,h=env._npc_poses()
        self.positions=np.vstack([p,env.ego_position]);self.headings=np.vstack([h,env.ego_heading])
        self.speeds=np.r_[env.npc_speed,env.ego_speed]
        self.sizes=np.array([[v['appearance']['length_m'],v['appearance']['width_m']]
                            for v in env._roster]+[[4.6,1.9]])
        self.ego=len(env._roster);self.controlled=set(getattr(env,'multi_specs',{}))
        if getattr(env,'actor_index',None) is not None:
            self.controlled.add(env.actor_index)
        self.times=np.arange(0.,3.01,.1)
        self.predictions={}; self.decisions=[]
        self.walking_v7=getattr(getattr(env,'config',None),'background_traffic_version',5)>=7

    def pedestrian(self,i):
        return i!=self.ego and self.env._roster[i].get('source_category','').startswith('human.pedestrian')

    def predict(self, i, acceleration, *, start_after_s=0.):
        env=self.env;v=self.speeds[i];ds=travel(v,acceleration,self.times)
        if self.walking_v7 and self.pedestrian(i):
            spec=getattr(env,'multi_specs',{}).get(i,{})
            ceiling=float(spec.get('speed_ceiling_mps',max(v,2.2)))
            active=np.maximum(0.,self.times-start_after_s)
            ds=v*np.minimum(self.times,start_after_s)+walking_travel(v,acceleration,active,ceiling)
        p,h=self.positions[i],self.headings[i]
        traffic=getattr(env,'_background_traffic',None)
        if i in getattr(env,'multi_specs',{}):
            spec=env.multi_specs[i];state=env.multi_states[i]
            if spec.get('native_policy'):
                from closed_loop.compatibility.native_control import advance
                native=state['native'];ps=[p.copy()];hs=[h.copy()]
                for _ in self.times[1:]:
                    for _ in range(2):native=advance(native,env.native_commands[i],spec['native_policy'])
                    ps.append([native['x'],-native['y']]);hs.append([math.cos(native['yaw']),-math.sin(native['yaw'])])
                return np.array(ps),np.array(hs)
            if spec['mode']=='path' and '_smooth_path' in spec:
                return path_poses(spec['_smooth_path'],state['distance']+ds)
            # Predict continuous route-lateral vehicle motion with the same
            # steering integrator, including a requested merge, not just yaw0.
            if spec.get('motion_model')=='smooth_v3':
                import copy
                from closed_loop.simulation.motion_smoothing import advance_lane
                st=copy.deepcopy(state);vehicle=env._roster[i];s=float(env.npc_s[i])
                command=env.multi_commands[i];ps=[p.copy()];hs=[h.copy()]
                for k,dt in enumerate(np.diff(self.times),1):
                    speed=max(0.,v+acceleration*self.times[k]);distance=ds[k]-ds[k-1]
                    s+=advance_lane(st,vehicle,command,speed,distance,dt,env.route,env.route_s,s,
                                    float(spec.get('target_lateral_m',0.)))
                    ps.append(st['position_xy'].copy());hs.append(st['heading_xy'].copy())
                return np.array(ps),np.array(hs)
        if i!=self.ego and traffic and i in traffic.plans and i not in self.controlled:
            plan=traffic.plans[i]
            if plan['parked']:
                return np.tile(p,(len(ds),1)),np.tile(h,(len(ds),1))
            if plan['path'] is not None:
                pp,hh=path_poses(plan['path'],traffic.distance(env,i)+ds)
                pp[0]=p;hh[0]=h
                return pp,hh
        if i in getattr(env,'_background_walking_paths',{}) and i not in self.controlled:
            vehicle=env._roster[i]
            distance=vehicle['direction']*(env.npc_s[i]-vehicle['s0'])
            return path_poses(env._background_walking_paths[i],distance+ds)
        # Current heading/curvature for Ego and unmapped traffic. No Ego action
        # from the next API call, and no source-future timestamps, are consulted.
        curvature=0.
        if i==self.ego and getattr(env,'_ego_motion',None):
            curvature=math.tan(env._ego_motion['steering_rad'])/2.76
        yaw=math.atan2(h[1],h[0]);angle=ds*curvature
        hh=np.stack([np.cos(yaw+angle),np.sin(yaw+angle)],axis=-1)
        pp=p+ds[:,None]*np.sinc(angle[:,None]/(2*math.pi))*np.stack(
            [np.cos(yaw+angle/2),np.sin(yaw+angle/2)],axis=-1)
        return pp,hh

    def others(self,i):
        candidates=[]
        for j in range(len(self.positions)):
            if j==i:continue
            if i in self.controlled and j==self.ego:
                # A walking Actor still challenges moving Ego; it must not
                # continue walking straight through an already stopped body.
                walking=self.pedestrian(i)
                if not (walking and (self.walking_v7 or
                        (getattr(getattr(self.env,'config',None),'background_traffic_version',5)>=6
                         and self.speeds[j]<.5))):continue
            if getattr(getattr(self.env,'config',None),'background_traffic_version',5)>=6 and j!=self.ego:
                v=self.env._roster[j]
                if v['category']!='automobile' and not v.get('source_category','').startswith(('human.','vehicle.')):continue
            if np.linalg.norm(self.positions[j]-self.positions[i]) > 12.+3.*(self.speeds[i]+self.speeds[j]):continue
            if j not in self.predictions:
                # Known submitted Actor commands; background/ego retain current
                # motion. Do not assume that another car will brake for us.
                accel=float(self.accelerations[j]) if j in self.controlled else 0.
                self.predictions[j]=self.predict(j,accel)
            candidates.append(j)
        return candidates

    def pedestrian_interaction(self,i):
        """Share the executor's causal footprint forecasts with Director/Actor."""
        spec=getattr(self.env,'multi_specs',{}).get(i,{})
        low,high=spec.get('acceleration_limits_mps2',[-2.,1.])
        others=self.others(i)
        p,h=self.positions[i],self.headings[i];q,g=self.positions[self.ego],self.headings[self.ego]
        delta=p-q;left=np.array([-g[1],g[0]])
        current=float(body_separation(p,h,self.sizes[i],q,g,self.sizes[self.ego]))
        profiles=[]
        for label,accel in [('brake',float(low)),('hold_speed',0.),('walk',float(high))]:
            pp,hh=self.predict(i,accel)
            ego_p,ego_h=self.predict(self.ego,0.)
            gaps=body_separation(pp,hh,self.sizes[i],ego_p,ego_h,self.sizes[self.ego])
            k=int(np.argmin(gaps));score,blocker,at=self.score(i,accel,others)
            order=self.walking_arrival_order(i,pp,hh,ego_p,ego_h)
            profiles.append(dict(motion=label,acceleration_mps2=accel,
                minimum_ego_body_gap_m=round(float(gaps[k]),3),at_s=round(float(self.times[k]),2),
                first_ego_overlap_s=next((round(float(t),2) for t,gap in zip(self.times,gaps) if gap<0),None),
                **order,ego_may_need_brake=bool(order['pedestrian_first'] and np.any(gaps<.2)),
                execution_allows=bool(score>=0),
                blocker=('ego' if blocker==self.ego else self.env._roster[blocker]['id'])
                    if score<0 and blocker is not None else None))
        timing=[]
        if self.speeds[i]<.3:
            step=float(getattr(self.env.config,'dt_s',.25))
            for delay in np.arange(0.,1.01,step):
                pp,hh=self.predict(i,float(high),start_after_s=float(delay))
                score,_,_=self.score(i,float(high),others,poses=(pp,hh))
                order=self.walking_arrival_order(i,pp,hh,ego_p,ego_h)
                timing.append(dict(start_after_s=round(float(delay),3),**order,
                    execution_allows=bool(score>=0)))
        return dict(ego_speed_mps=float(self.speeds[self.ego]),
            position_ego_forward_left_m=[float(delta@g),float(delta@left)],
            current_ego_body_gap_m=round(current,3),horizon_s=float(self.times[-1]),profiles=profiles,
            launch_options=timing,
            semantics='Full footprints at current vehicle speed/curvature; walking acceleration and speed limits. '
                'Pedestrian-first crossings may force ego braking. Vehicle-first body entry is blocked. '
                'launch_options compare starting now versus holding current speed for the stated delay, '
                'then walking at the allowed acceleration. Delays are sampled, not exact deadlines. '
                'blocker is non-null only when that tested motion is actually blocked. '
                'Predictions update with executed motion; no future ego response assumed.')

    def walking_route_context(self,i):
        """Actual compiled route and static body clearance, after route repair."""
        spec=self.env.multi_specs[i];state=self.env.multi_states[i]
        path=spec['_smooth_path'];start=state['distance']
        distances=np.linspace(start,path.length,max(2,int(max(0.,path.length-start)/.15)+1))
        p,h=path_poses(path,distances)
        indices=np.unique(np.linspace(0,len(p)-1,min(12,len(p))).astype(int))
        f=self.env.ego_heading;left=np.array([-f[1],f[0]])
        delta=p[indices]-self.env.ego_position
        obstacles=[];exit_obstacles=[]
        for j in range(self.ego):
            if j==i or self.speeds[j]>.5:continue
            v=self.env._roster[j]
            if v['category']!='automobile' and not v.get('source_category','').startswith(('human.','vehicle.')):continue
            other_h=np.broadcast_to(self.headings[j],h.shape)
            gaps=body_separation(p,h,self.sizes[i],self.positions[j],other_h,self.sizes[j])
            if np.min(gaps)<0:
                obstacles.append(dict(actor_id=self.env._roster[j]['id'],minimum_body_gap_m=round(float(np.min(gaps)),3)))
            if gaps[-1]<.2:
                exit_obstacles.append(dict(actor_id=self.env._roster[j]['id'],body_gap_m=round(float(gaps[-1]),3)))
        return dict(remaining_m=round(max(0.,path.length-start),3),
            waypoints_ego_forward_left_m=np.round(np.column_stack((delta@f,delta@left)),3).tolist(),
            static_body_overlaps=obstacles,exit_static_blockers=exit_obstacles,
            semantics='Compiled walking geometry, including detours. Static body tests use current stopped participants; '
                'dynamic entry timing is in pedestrian_interaction. Empty lists mean no identified static body obstruction, '
                'not a demand to wait for an additional clearance certificate.')

    def walking_arrival_order(self,i,p,h,q,g):
        # Compare each body's arrival into the spatially shared swept region,
        # not only simultaneous constant-speed contact. A pedestrian entering
        # first may legitimately force Ego to brake. Ego already there must not
        # be treated as empty space just because the mission says "clear".
        hh,gg=np.broadcast_arrays(h[:,None,:],g[None,:,:])
        gaps=body_separation(p[:,None,:],hh,self.sizes[i],
                            q[None,:,:],gg,self.sizes[self.ego])
        shared=gaps<.2
        walk=np.flatnonzero(shared.any(axis=1));car=np.flatnonzero(shared.any(axis=0))
        a=float(self.times[walk[0]]) if len(walk) else None
        b=float(self.times[car[0]]) if len(car) else None
        return dict(pedestrian_entry_s=a,ego_entry_s=b,
                    pedestrian_first=a is not None and b is not None and a<b-1e-8)

    def score(self,i,acceleration,others,*,poses=None):
        p,h=self.predict(i,acceleration) if poses is None else poses
        best=math.inf;blocker=None;hit=None
        for j in others:
            q,g=self.predictions[j]
            gaps=body_separation(p,h,self.sizes[i],q,g,self.sizes[j])
            # Existing source box overlaps must not immobilise traffic moving
            # apart. A worsening overlap still triggers braking.
            threshold=min(.2,float(gaps[0])-.02) if gaps[0]<.2 else .2
            if (self.walking_v7 and i in self.controlled and self.pedestrian(i)
                    and j==self.ego and np.min(gaps[1:])<threshold
                    and self.walking_arrival_order(i,p,h,q,g)['pedestrian_first']):
                continue
            k=int(np.argmin(gaps[1:]))+1
            value=float(gaps[k]-threshold)
            if value<best:best,blocker,hit=value,j,float(self.times[k])
        return best,blocker,hit

    def adjust(self,i,requested):
        others=self.others(i)
        if not others:return requested
        score,j,hit=self.score(i,requested,others)
        if score>=0:return requested
        best=(score,requested,j,hit)
        # Choose the gentlest feasible braking response. No teleport, positional
        # clipping, artificial stop after contact, or new case acceptance gate.
        pedestrian=self.env._roster[i].get('source_category','').startswith('human.pedestrian')
        for accel in ((0.,-.8,-1.5,-2.) if pedestrian else (0.,-1.5,-3.,-6.)):
            if accel>=requested:continue
            candidate=self.score(i,accel,others)
            if candidate[0]>best[0]+1e-6:best=(candidate[0],accel,candidate[1],candidate[2])
            if candidate[0]>=0:
                best=(candidate[0],accel,candidate[1],candidate[2]);break
        if best[1]<requested:
            self.decisions.append(dict(actor_id=self.env._roster[i]['id'],
                other_actor_id='ego' if j==self.ego else self.env._roster[j]['id'],
                requested_acceleration_mps2=float(requested),applied_acceleration_mps2=float(best[1]),
                predicted_conflict_s=hit,
                **({'reason':'walking body would enter an occupied vehicle footprint'}
                   if pedestrian and self.walking_v7 else {})))
        return best[1]


def apply_traffic_occupancy(env, accelerations):
    occupancy=TrafficOccupancy(env,accelerations)
    result=accelerations.copy();traffic=getattr(env,'_background_traffic',None)
    for i,vehicle in enumerate(env._roster):
        vru=(getattr(env.config,'background_traffic_version',5)>=6
             and (vehicle.get('source_category','').startswith('human.pedestrian')
                  or vehicle.get('source_category')=='vehicle.bicycle'))
        if vehicle['category']!='automobile' and not vru:continue
        if not vru and i not in occupancy.controlled and (not traffic or i not in traffic.plans or traffic.plans[i]['parked']):continue
        result[i]=occupancy.adjust(i,float(result[i]))
    env._traffic_interactions=occupancy.decisions
    return result
