"""Add deterministic, HD-map-backed synthetic cross-traffic options.

These are candidate actors, not annotations from the source frame. A VLM still
chooses whether a mapped junction and the front image support the event.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
from shapely.geometry import LineString, Point


def _read(path):
    return json.loads(Path(path).read_text())


@lru_cache(maxsize=64)
def _map_features(path, transform_tuple):
    """Return local, directed Waymo lane centerlines from the cached HD map."""
    matrix=np.asarray(transform_tuple,dtype=float).reshape(4,4)
    data=_read(path)
    lanes=[]
    for feature in data.get('map_features',[]):
        lane=feature.get('lane')
        if not lane or lane.get('type') not in {'TYPE_SURFACE_STREET','TYPE_FREEWAY'}:
            continue
        raw=lane.get('polyline',[])
        if len(raw)<2: continue
        xyz=np.asarray([[float(p.get(k,0.)) for k in ('x','y','z')] for p in raw])
        local=xyz@matrix[:3,:3].T+matrix[:3,3]
        line=LineString(local[:,:2])
        if line.length<2: continue
        lanes.append((str(feature.get('id','')),local,line,
                      tuple(str(x) for x in lane.get('entry_lanes',[])),
                      tuple(str(x) for x in lane.get('exit_lanes',[]))))
    return lanes


def _join_lane(lane,by_id,*,backward=False,minimum_m=75.):
    """Join source-map entry/exit IDs without reversing a directed lane."""
    lid,points,line,entries,exits=lane
    chain=[lid];coords=points.copy();current=lane
    for _ in range(5):
        if LineString(coords[:,:2]).length>=minimum_m:break
        keys=current[3] if backward else current[4]
        candidates=[]
        own=coords[1,:2]-coords[0,:2] if backward else coords[-1,:2]-coords[-2,:2]
        own/=max(1e-9,np.linalg.norm(own))
        for key in keys:
            other=by_id.get(key)
            if other is None or key in chain:continue
            ps=other[1]
            gap=np.linalg.norm(ps[-1,:2]-coords[0,:2]) if backward else np.linalg.norm(ps[0,:2]-coords[-1,:2])
            if gap>1.5:continue
            direction=ps[-1,:2]-ps[-2,:2] if backward else ps[1,:2]-ps[0,:2]
            direction/=max(1e-9,np.linalg.norm(direction))
            candidates.append((float(direction@own),other))
        if not candidates:break
        _,current=max(candidates,key=lambda row:row[0])
        chain=([current[0]]+chain) if backward else (chain+[current[0]])
        coords=np.vstack([current[1][:-1],coords]) if backward else np.vstack([coords,current[1][1:]])
    return coords,chain


def _load_lanes(folder):
    initial=Path(folder)/'initial_scene';bundle=_read(initial/'bundle.json')
    scene_path=(initial/bundle['source_scene_state_path']).resolve()
    if not scene_path.is_file():return []
    scene=_read(scene_path);map_path=scene_path.parent/scene.get('map_path','')
    if not map_path.is_file():return []
    transform=tuple(np.asarray(scene['world_to_local'],dtype=float).reshape(-1).tolist())
    return _map_features(str(map_path),transform)


def navigation_options(folder,state=None):
    """Immutable recorded route plus optional directed HD-map continuations."""
    folder=Path(folder);initial=folder/'initial_scene';bundle=_read(initial/'bundle.json')
    state=state or _read(initial/bundle['state_path'])
    nav=_read(initial/bundle['navigation_path'])
    result=[{'id':'recorded','positions_xyz_m':nav['positions_xyz_m'],
        'source':'recorded ego route geometry','lane_ids':[]}]
    lanes=_load_lanes(folder)
    for i,line in enumerate(_ego_route_branches(state,nav,lanes)):
        origin=np.asarray(state['ego']['position_xyz_m'],float)
        points=[[float(v) for v in p] for p in line.coords]
        # IDs historically identified the XY branch. Keep existing Director
        # plans bindable while retaining the source elevation in its payload.
        legacy_points=[[p[0],p[1],float(origin[2])] for p in points]
        key='map-nav-'+hashlib.sha256(json.dumps(legacy_points).encode()).hexdigest()[:12]
        if any(r['id']==key for r in result):continue
        result.append({'id':key,'positions_xyz_m':points,'source':'directed Waymo HD-map lane geometry',
            'lane_ids':[str(state.get('features',{}).get('ego_lane_id',''))]})
    for option in result:
        line=LineString(np.asarray(option['positions_xyz_m'])[:,:2])
        option['length_m']=float(line.length)
        option['maximum_initial_speed_mps']=max(0.,min(25.,(line.length-3.)/(16/3)))
        option['use_note']='navigation geometry only, not a recorded speed or ego policy'
    return result


def _at(points,line,distance):
    d=float(np.clip(distance,0.,line.length))
    p=line.interpolate(d)
    eps=min(1.,max(.2,line.length*.005))
    p0=line.interpolate(max(0.,d-eps));p1=line.interpolate(min(line.length,d+eps))
    v=np.array([p1.x-p0.x,p1.y-p0.y],dtype=float)
    norm=float(np.linalg.norm(v))
    if norm<1e-8: return np.array([p.x,p.y]),np.array([1.,0.])
    return np.array([p.x,p.y]),v/norm


def _polyline_between(line,start,end,step=2.,dimensions=2):
    distances=np.arange(float(start),float(end),step).tolist()+[float(end)]
    return [list(line.interpolate(d).coords[0])[:dimensions] for d in distances]


def _ego_route_branches(state,navigation,lanes):
    """Extend a short/paused recorded route through directed map successors."""
    nav=np.asarray(navigation.get('positions_xyz_m',[]),dtype=float)
    branches=[]
    if nav.ndim==2 and len(nav)>=2:
        recorded=LineString(nav)
        if recorded.length>=15:branches.append(recorded)
    by_id={item[0]:item for item in lanes}
    ego=state['ego'];features=state.get('features',{})
    lane_id=str(features.get('ego_lane_id',''))
    if lane_id not in by_id:return branches
    _,points,source,entry_ids,exit_ids=by_id[lane_id]
    position=np.asarray(ego['position_xyz_m'],float)
    station=float(source.project(Point(position)))
    if source.distance(Point(position))>5:return branches
    _,heading=_at(points,source,station)
    forward=Rotation.from_quat(ego['orientation_xyzw']).apply([1.,0.,0.])[:2]
    reverse=bool(float(heading@forward)<0)
    # Waymo lane XYZ is a road surface; preserve the initial rig's vertical
    # offset above that surface rather than flattening a sloping route.
    surface=LineString(points)
    vertical_offset=float(position[2]-surface.interpolate(station).z)
    coords=points.copy();coords[:,2]+=vertical_offset
    if reverse:
        coords=coords[::-1]
        source=LineString(coords);station=float(source.project(Point(position)))
        next_ids=entry_ids
    else:
        source=LineString(coords)
        next_ids=exit_ids
    prefix=[position.tolist()]+_polyline_between(source,station,source.length,step=2.,dimensions=3)[1:]
    if len(prefix)<2:return branches
    base=LineString(prefix)
    if base.length>=12:branches.append(base)
    end=np.asarray(prefix[-1],float)
    for successor in next_ids:
        item=by_id.get(successor)
        if not item:continue
        _,_,next_line,_,_=item
        if next_line.length<8 or np.linalg.norm(np.asarray(next_line.coords[0])-end[:2])>4:continue
        next_points,_=_join_lane(item,by_id)
        next_points=next_points.copy();next_points[:,2]+=vertical_offset
        next_line=LineString(next_points)
        combined=prefix+_polyline_between(next_line,0.,next_line.length,step=2.,dimensions=3)[1:]
        route=LineString(combined)
        if route.length>=20:branches.append(route)
    return branches


def intersection_vehicle_proposals(state,navigation,geometry,*,scene_path=None):
    """Build up to four lawful-direction vehicle paths crossing the ego route.

    Lane direction comes from the Waymo map's directed lane polyline. We do not
    reverse a lane, infer a vehicle from pixels, or invent an unbounded path.
    """
    nav=np.asarray(navigation.get('positions_xyz_m',[]),dtype=float)
    if nav.ndim!=2 or nav.shape[0]<2:return []
    bundle_path=Path(scene_path or '')
    if not bundle_path.is_file():return []
    scene=_read(bundle_path)
    map_path=bundle_path.parent/scene.get('map_path','')
    if not map_path.is_file():return []
    transform=tuple(np.asarray(scene['world_to_local'],dtype=float).reshape(-1).tolist())
    lanes=_map_features(str(map_path),transform)
    if not lanes:return []
    routes=_ego_route_branches(state,navigation,lanes)
    if not routes:return []
    ego=state['ego']; origin=np.asarray(ego['position_xyz_m'][:2],float)
    ego_q=Rotation.from_quat(ego['orientation_xyzw'])
    ego_forward=ego_q.apply([1.,0.,0.])[:2]
    ego_forward/=max(1e-9,np.linalg.norm(ego_forward))
    ego_speed=float(ego.get('speed_mps',np.linalg.norm(ego.get('velocity_world_mps',[0,0,0]))))
    occupied=[np.asarray(a['position_xyz_m'][:2],float) for a in state.get('actors',[])
              if a.get('source_object_type') in {'car','truck','bus'}]
    proposals=[]
    by_id={lane[0]:lane for lane in lanes}
    for lane_id,points,line,_,_ in lanes:
        if line.distance(Point(origin))>95:continue
        # Junction connectors are often short map features. Join only explicit
        # graph predecessors/successors instead of discarding those connectors.
        left,pre_ids=_join_lane(by_id[lane_id],by_id,backward=True,minimum_m=65.)
        right,post_ids=_join_lane(by_id[lane_id],by_id,minimum_m=65.)
        points=np.vstack([left[:-len(by_id[lane_id][1])],right]) if len(left)>len(by_id[lane_id][1]) else right
        line=LineString(points[:,:2])
        # The official directed centerline is valid trajectory geometry even
        # when Waymo did not provide enough boundary features to polygonize it.
        # Keep locality bounded by the route-intersection checks below.
        crosses=[]
        for route in routes:
            overlap=route.buffer(2.5).intersection(line)
            if overlap.is_empty:continue
            points_of_interest=[]
            if isinstance(overlap,Point): points_of_interest=[overlap]
            elif overlap.geom_type=='LineString':
                points_of_interest=[overlap.interpolate(.5,normalized=True)]
            elif hasattr(overlap,'geoms'):
                points_of_interest=[g for g in overlap.geoms if isinstance(g,Point)]
                if not points_of_interest:
                    points_of_interest=[g.interpolate(.5,normalized=True) for g in overlap.geoms if g.geom_type=='LineString']
            if not points_of_interest:continue
            conflict=min(points_of_interest,key=lambda p:route.project(p))
            route_s=float(route.project(conflict))
            if route_s<3 or route_s>min(route.length-5,58):continue
            crosses.append((route,conflict,route_s))
        if not crosses:continue
        route,conflict,route_s=min(crosses,key=lambda row:row[2])
        lane_s=float(line.project(conflict))
        if lane_s<20 or line.length-lane_s<12:continue
        _,route_tangent=_at(np.asarray(route.coords),route,route_s)
        _,lane_tangent=_at(points,line,lane_s)
        crossing=abs(float(route_tangent@lane_tangent))
        if crossing>.82:continue
        start_s=lane_s-19.
        start,tangent=_at(points,line,start_s)
        end_s=min(line.length,lane_s+65.)
        if end_s-lane_s<12:continue
        # Search upstream on the same mapped path for a hidden initial vehicle.
        # It exists from t=0 and moves into view, never appears in an empty pixel.
        visibility=None
        camera=state.get('camera',{})
        if camera.get('sensor_to_ego') and camera.get('intrinsics'):
            from closed_loop.scenes.waymo_hidden_pedestrian import hidden_status
            for approach in (19.,24.,29.,34.,39.):
                if lane_s<approach+1.:continue
                station=lane_s-approach
                center,direction=_at(points,line,station)
                if any(np.linalg.norm(center-pos)<5.5 for pos in occupied):continue
                road=points[min(len(points)-1,int(np.searchsorted(
                    np.cumsum(np.r_[0,np.linalg.norm(np.diff(points[:,:2],axis=0),axis=1)]),station)))]
                initial={'position_xyz_m':[float(center[0]),float(center[1]),float(road[2])+.75],
                    'orientation_xyzw':Rotation.from_euler('z',math.atan2(direction[1],direction[0])).as_quat().tolist(),
                    'dimensions_lwh_m':[4.6,1.9,1.5]}
                mode=hidden_status(initial,state)
                blocker_id=None
                if mode is None:
                    for blocker in state.get('actors',[]):
                        if blocker.get('source_object_type')!='car' or blocker.get('speed_mps',1.)>.3:continue
                        mode=hidden_status(initial,state,blocker)
                        if mode:blocker_id=blocker['actor_id'];break
                if mode:
                    start_s=station;start=center;tangent=direction
                    visibility={'mode':mode,'hidden_at_start':True,'occluder_actor_id':blocker_id,
                        'approach_distance_to_conflict_m':round(approach,2)}
                    break
            if visibility is None:continue
        elif any(np.linalg.norm(start-pos)<5.5 for pos in occupied):continue
        path=_polyline_between(line,start_s,end_s)
        if len(path)<3:continue
        aid='map-cross-'+hashlib.sha256(f"{state['candidate_id']}:{lane_id}".encode()).hexdigest()[:12]
        yaw=math.atan2(float(tangent[1]),float(tangent[0]))
        speed=float(np.clip((lane_s-start_s)/2.6,4.,12.))
        path_xyz=LineString(points)
        z=float(path_xyz.interpolate(start_s).z)+.75
        delta=start-np.array([conflict.x,conflict.y])
        side='left' if float(route_tangent[0]*delta[1]-route_tangent[1]*delta[0])>0 else 'right'
        proposals.append({'actor_id':aid,'actor_type':'vehicle','origin':'synthetic_proposed',
            'side':side,'lane_id':lane_id,'event_id':'vehicle.cross_traffic',
            'initially_present_in_source':False,'initially_visible':None,
            'vehicle_visibility_entry':visibility,
            'initial_state':{'position_xyz_m':[float(start[0]),float(start[1]),z],
                'orientation_xyzw':Rotation.from_euler('z',yaw).as_quat().tolist(),
                'velocity_world_mps':[float(tangent[0]*speed),float(tangent[1]*speed),0.],
                'speed_mps':speed,'dimensions_lwh_m':[4.6,1.9,1.5]},
            'recorded_path_candidate':{'positions_xyz_m':[
                [float(x),float(y),float(path_xyz.interpolate(line.project(Point(x,y))).z)+.75]
                for x,y in path],
                'source':'directed Waymo HD-map lane centerline',
                'usage':'synthetic junction cross-traffic path; map geometry, not recorded actor motion',
                'usable_polyline':True},
            'map_evidence':{'lane_id':lane_id,'ego_route_intersection_m':round(route_s,1),
                'directed_lane_chain':list(dict.fromkeys(pre_ids+post_ids)),
                'crossing_angle_deg':round(math.degrees(math.acos(min(1.,crossing))),1),
                'approach_side':side},
            'status':'optional_map_backed_cross_traffic_pending_director',
            'limitations':['vehicle is absent from source RGB and is counterfactually added',
                'Director must confirm the visible intersection and choose whether to use this approach']})
    # Avoid presenting many almost identical lane segments. Keep the closest
    # feasible approach from each map side, then at most four alternatives.
    selected=[]
    ordered=sorted(proposals,key=lambda a:a['map_evidence']['ego_route_intersection_m'])
    first=[next((a for a in ordered if a['side']==side),None) for side in ('left','right')]
    for actor in [a for a in first if a]+ordered:
        key=(actor['side'],actor['lane_id'])
        if key in {(x['side'],x['lane_id']) for x in selected}:continue
        if any(np.linalg.norm(np.asarray(actor['initial_state']['position_xyz_m'][:2])-
            np.asarray(other['initial_state']['position_xyz_m'][:2]))<3. for other in selected):continue
        if len(selected)>=4:break
        selected.append(actor)
    return selected


def apply_vehicle_settings(record,plan):
    """Validate VLM speed adjustments for authorized synthetic vehicle paths."""
    settings=plan.get('synthetic_vehicle_settings',[])
    if not isinstance(settings,list):raise ValueError('synthetic_vehicle_settings must be an array')
    if not settings:return record
    result=copy.deepcopy(record)
    actors={a['actor_id']:a for a in result['participants']}
    selected={a['actor_id'] for a in plan.get('actor_instructions',[])}
    seen=set()
    for setting in settings:
        aid=setting.get('actor_id')
        actor=actors.get(aid)
        if aid in seen or aid not in selected or actor is None or actor.get('origin')!='synthetic_proposed' or actor.get('actor_type')=='pedestrian':
            raise ValueError('synthetic vehicle setting must name one selected synthetic vehicle')
        seen.add(aid)
        speed=setting.get('initial_speed_mps')
        if isinstance(speed,bool) or not isinstance(speed,(int,float)) or not math.isfinite(speed) or not .5<=speed<=18.:
            raise ValueError('synthetic vehicle initial speed must be within 0.5–18 m/s')
        if not all(isinstance(setting.get(k),str) and setting[k].strip() for k in ('visual_evidence','emergence_plan')):
            raise ValueError('synthetic vehicle requires visual evidence and a continuous emergence plan')
        initial=actor['initial_state']
        heading=Rotation.from_quat(initial['orientation_xyzw']).apply([1.,0.,0.])
        initial['speed_mps']=float(speed)
        initial['velocity_world_mps']=(heading*float(speed)).tolist()
    return result


def augment_intersection_base(record,folder):
    """Attach map-backed proposals identically for Director and binder inputs."""
    folder=Path(folder);bundle=_read(folder/'initial_scene/bundle.json')
    initial=folder/'initial_scene'
    state=_read(initial/bundle['state_path'])
    navigation=_read(initial/bundle['navigation_path'])
    geometry=_read(initial/bundle['map_geometry_path'])
    scene_path=(initial/bundle['source_scene_state_path']).resolve()
    proposals=intersection_vehicle_proposals(state,navigation,geometry,scene_path=scene_path)
    if not proposals:return record
    result=copy.deepcopy(record)
    actors={a['actor_id'] for a in result['participants']}
    additions=[a for a in proposals if a['actor_id'] not in actors]
    result['participants'].extend(additions)
    result['participant_factor_candidates'].extend({'event_id':'vehicle.cross_traffic',
        'subtypes':['map_backed_junction_crossing'],'participant_ids':[a['actor_id']],
        'evidence':'directed source HD-map lane intersects the recorded ego route; counterfactual actor requires Director visual review',
        'status':'geometry_candidate_pending_director','origin':'synthetic_proposed'} for a in additions)
    return result
