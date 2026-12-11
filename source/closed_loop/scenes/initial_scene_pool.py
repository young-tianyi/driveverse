"""Shared pose interpolation and scene geometry for ClipGT and Waymo."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation,Slerp


def write_json(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n')


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def xyz(value):return np.array([value[k] for k in ('x','y','z')],float)
def quat(value):return np.array([value[k] for k in ('x','y','z','w')],float)
def points(value):return np.array([[p[k] for k in ('x','y','z')] for p in value],float)


class PoseSeries:
    def __init__(self,rows,field,position):
        values={int(r['key']['timestamp_micros']):r[field] for r in rows}
        self.times=np.array(sorted(values),np.int64)
        self.positions=np.array([xyz(values[int(t)][position]) for t in self.times])
        self.rotations=Rotation.from_quat([quat(values[int(t)]['orientation']) for t in self.times])
        self.start=int(self.times[0])
        self.seconds=(self.times-self.start)/1e6
        self.slerp=Slerp(self.seconds,self.rotations) if len(values)>1 else None

    def at(self,timestamp,max_gap_us=500000):
        t=int(timestamp)
        if t<self.times[0] or t>self.times[-1]:return None
        i=int(np.searchsorted(self.times,t));lo=max(0,i-1);hi=min(i,len(self.times)-1)
        if self.times[hi]==t:lo=hi
        if self.times[hi]-self.times[lo]>max_gap_us:return None
        seconds=(t-self.start)/1e6
        position=np.array([np.interp(seconds,self.seconds,self.positions[:,axis]) for axis in range(3)])
        rotation=self.slerp(seconds) if self.slerp else self.rotations[0]
        previous=max(t-500000,int(self.times[0]));following=min(t+100000,int(self.times[-1]))
        # Prefer a backward velocity estimate; first sample uses a local
        # derivative of the source track, never recorded future policy input.
        a,b=(previous,t) if previous<t else (t,following)
        velocity=np.zeros(3)
        if b>a:
            pa=np.array([np.interp((a-self.start)/1e6,self.seconds,self.positions[:,axis]) for axis in range(3)])
            pb=np.array([np.interp((b-self.start)/1e6,self.seconds,self.positions[:,axis]) for axis in range(3)])
            velocity=(pb-pa)/((b-a)/1e6)
        return {'position_xyz_m':position.tolist(),'orientation_xyzw':rotation.as_quat().tolist(),
                'velocity_world_mps':velocity.tolist(),'speed_mps':float(np.linalg.norm(velocity)),
                'source_bracket_us':[int(self.times[lo]),int(self.times[hi])],
                'interpolation':'linear position / SLERP orientation; no extrapolation'}


def nearest_polyline(poly,position):
    starts=poly[:-1];delta=poly[1:]-starts
    lengths=(delta[:,:2]**2).sum(axis=1)
    alpha=np.clip(((position[:2]-starts[:,:2])*delta[:,:2]).sum(axis=1)/np.maximum(lengths,1e-9),0,1)
    closest=starts+alpha[:,None]*delta
    index=int(np.argmin(np.linalg.norm(closest[:,:2]-position[:2],axis=1)))
    direction=delta[index,:2];direction=direction/max(np.linalg.norm(direction),1e-9)
    return closest[index],direction


def resample(poly,count=40):
    distance=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(poly,axis=0),axis=1))]
    grid=np.linspace(0,distance[-1],count)
    return np.column_stack([np.interp(grid,distance,poly[:,axis]) for axis in range(3)])


def local_features(ego,actors,lanes,areas):
    position=np.array(ego['position_xyz_m']);rotation=Rotation.from_quat(ego['orientation_xyzw'])
    forward=rotation.apply([1,0,0])[:2];forward/=np.linalg.norm(forward)
    left=np.array([-forward[1],forward[0]])
    nearby=[]
    for lane in lanes:
        # ClipGT stores shoulders, bike and bus corridors in the same table.
        # Their rail geometry must never count as an ordinary car neighbour.
        if 'SHOULDER_LANE' in lane.get('use_types',[]):continue
        if lane.get('vehicle_types') and 'CAR' not in lane['vehicle_types']:continue
        if lane['width_m']<2.4:continue
        center=lane['center'];point,tangent=nearest_polyline(center,position)
        if lane['direction']=='BACKWARD':tangent=-tangent
        if np.dot(tangent,forward)<.75 or abs(point[2]-position[2])>3.:continue
        relative=point[:2]-position[:2]
        if abs(relative@forward)>8 or abs(relative@left)>15:continue
        nearby.append({'lane_id':lane['lane_id'],'offset_left_m':float(relative@left),
                       'use_types':lane.get('use_types',[]),'vehicle_types':lane.get('vehicle_types',[]),
                       'width_m':lane['width_m'],'distance_m':float(np.linalg.norm(relative))})
    # A map can split a physical lane into adjoining segments at this station.
    slots=[]
    for lane in sorted(nearby,key=lambda x:x['distance_m']):
        if not any(abs(lane['offset_left_m']-x['offset_left_m'])<1.25 for x in slots):slots.append(lane)
    slots.sort(key=lambda x:x['offset_left_m'])
    current=min(slots,key=lambda x:abs(x['offset_left_m'])) if slots else None
    if current and abs(current['offset_left_m'])>current['width_m']/2+.4:current=None
    left_lane=min((l for l in slots if current and 2<l['offset_left_m']-current['offset_left_m']<5),
                  key=lambda l:l['offset_left_m'],default=None)
    right_lane=max((l for l in slots if current and -5<l['offset_left_m']-current['offset_left_m']<-2),
                   key=lambda l:l['offset_left_m'],default=None)
    roles={'left_actor_ids':[],'right_actor_ids':[],'lead_actor_ids':[]}
    for actor in actors:
        relative=np.array(actor['position_xyz_m'])[:2]-position[:2]
        actor['ego_relative_xy_m']=[float(relative@forward),float(relative@left)]
        heading=Rotation.from_quat(actor['orientation_xyzw']).apply([1,0,0])[:2]
        actor['same_heading_as_ego']=bool(np.dot(heading,forward)>.75)
        x,y=actor['ego_relative_xy_m']
        if actor['category']!='automobile' or not actor['same_heading_as_ego']:continue
        for label,lane in [('left',left_lane),('right',right_lane),('lead',current)]:
            if lane and abs(y-lane['offset_left_m'])<lane['width_m']/2 and (-15<x<60 if label!='lead' else 0<x<60):
                roles[label+'_actor_ids'].append(actor['actor_id'])
    area_distances={}
    for kind,polygons in areas.items():
        area_distances[kind+'_distance_m']=min((float(np.linalg.norm(poly[:,:2]-position[:2],axis=1).min()) for poly in polygons),default=None)
    return {'same_direction_lane_count':len(slots),'ego_lane_id':current['lane_id'] if current else None,
            'has_left_lane':bool(left_lane),'has_right_lane':bool(right_lane),
            'left_lane_id':left_lane['lane_id'] if left_lane else None,'right_lane_id':right_lane['lane_id'] if right_lane else None,
            'nearby_lane_sections':slots,**roles,**area_distances,
            'actor_count':len(actors),'ego_speed_mps':ego['speed_mps'],
            'topology_quality':'local rail geometry estimate; not a full lane connectivity/feasibility proof'}
