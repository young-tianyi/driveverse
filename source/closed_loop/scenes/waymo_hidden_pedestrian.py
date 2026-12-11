"""Conservative hidden-at-start pedestrian proposals for Waymo FRONT bases.

Visibility is a calibrated geometric check, not a claim about generated pixels.
Director must still verify the source image and a plausible walking surface.
"""
from __future__ import annotations
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
from shapely.geometry import LineString, Point, Polygon


def corners(actor):
    l, w, h = actor['dimensions_lwh_m']
    points = np.array([[x*l/2, y*w/2, z*h/2] for x in (-1,1) for y in (-1,1) for z in (-1,1)])
    return Rotation.from_quat(actor['orientation_xyzw']).apply(points)+actor['position_xyz_m']


def camera_origin(state):
    ego = state['ego']
    return (Rotation.from_quat(ego['orientation_xyzw']).apply(
        state['camera']['sensor_to_ego']['translation_xyz_m'])+ego['position_xyz_m'])


def fully_occluded(actor, blocker, origin):
    """Every corner ray crosses the interior of a shrunken source 3D OBB first."""
    rotation = Rotation.from_quat(blocker['orientation_xyzw']).inv()
    start = rotation.apply(np.asarray(origin)-blocker['position_xyz_m'])
    targets = rotation.apply(corners(actor)-blocker['position_xyz_m'])
    half = np.asarray(blocker['dimensions_lwh_m'])/2-.08
    if np.any(half <= 0) or np.all(np.abs(start) <= half):
        return False
    for target in targets:
        delta = target-start
        lo, hi = 0., 1.
        for axis in range(3):
            if abs(delta[axis]) < 1e-9:
                if abs(start[axis]) >= half[axis]:
                    return False
                continue
            a, b = sorted(((-half[axis]-start[axis])/delta[axis], (half[axis]-start[axis])/delta[axis]))
            lo, hi = max(lo, a), min(hi, b)
        if lo >= hi or lo <= 0 or hi >= .99:
            return False
    return True


def hidden_status(actor, state, blocker=None, margin_px=24):
    from closed_loop.rendering.nuscenes_hdmap import camera_points
    from closed_loop.rendering.omnidream_hdmap import project
    camera = state['camera']
    points = camera_points(corners(actor), state)
    if np.any(points[:,2] <= .3):
        return None  # Do not exploit the camera near plane or spawn behind ego.
    uv = project(points, camera)
    if uv[:,0].max() < -margin_px:
        return 'outside_left'
    if uv[:,0].min() > camera['width_px']+margin_px:
        return 'outside_right'
    if blocker is not None and fully_occluded(actor, blocker, camera_origin(state)):
        return 'behind_parked_vehicle'
    return None


def crossing_fit(actor, state, blocker, ego_speed_mps):
    """Check continuous entry at source speed; no ego freeze or deferred spawn."""
    ego = state['ego']; origin = np.asarray(ego['position_xyz_m'])
    f = Rotation.from_quat(ego['orientation_xyzw']).apply([1,0,0])[:2]
    f /= np.linalg.norm(f); left = np.array([-f[1],f[0]])
    delta = np.asarray(actor['position_xyz_m'])[:2]-origin[:2]
    x, y = float(delta@f), float(delta@left)
    speed = actor['speed_mps']; crossing_time = abs(y)/speed
    gap = x-ego_speed_mps*crossing_time
    if not .8 <= crossing_time <= 4.8 or not 3 <= gap <= 18:
        return None
    # A fixed-world pedestrian is present from the first condition. Check that
    # ordinary forward ego motion does not keep it out of view for the clip.
    velocity = np.asarray(actor['velocity_world_mps'])
    first_visible = None
    for t in np.arange(0., min(4., crossing_time)+.001, .1):
        moved = {**actor, 'position_xyz_m':(np.asarray(actor['position_xyz_m'])+velocity*t).tolist()}
        view = {**state, 'ego':{**ego, 'position_xyz_m':(origin+np.r_[f*ego_speed_mps*t,0.]).tolist()}}
        if hidden_status(moved, view, blocker, margin_px=0) is None:
            first_visible = float(t)
            break
    if first_visible is None or first_visible < .6 or first_visible > 2.5:
        return None
    return {'ego_speed_mps':float(ego_speed_mps), 'estimated_first_visible_s':round(first_visible,2),
            'estimated_lane_center_arrival_s':round(crossing_time,2), 'estimated_front_gap_m':round(gap,2),
            'assumptions':'constant measured ego speed and initial walking speed; image/route still require Director confirmation'}


def hidden_pedestrian_candidates(state, geometry, *, require_immediate_fit=True):
    camera = state.get('camera', {})
    if not (camera.get('model')=='pinhole' and camera.get('sensor_to_ego') and camera.get('intrinsics')):
        return []
    ego = state['ego']; origin = np.asarray(ego['position_xyz_m'])
    f = Rotation.from_quat(ego['orientation_xyzw']).apply([1,0,0])[:2]
    f /= np.linalg.norm(f); left = np.array([-f[1],f[0]])
    ground = float(geometry.get('ground_z_m',origin[2]))
    actors = state.get('actors',[])
    footprints = [(a, Polygon(corners(a)[[0,2,6,4],:2])) for a in actors if a.get('dimensions_lwh_m')]
    lanes = [Polygon(p) for p in geometry.get('lane_polygons',{}).values() if len(p)>=3]
    sites = []
    # Crosswalk extensions offer map-supported offscreen entrances. The VLM
    # must confirm an actual accessible curb/sidewalk, not infer one from text.
    for line in geometry.get('geometry',[]):
        if line.get('role')!='ped_crossing' or len(line.get('xy_m',[]))<3:
            continue
        polygon = Polygon(line['xy_m'])
        local = (np.asarray(line['xy_m'])-origin[:2])@np.column_stack([f,left])
        x = float(np.mean(local[:,0]))
        if not 4 <= x <= 32:
            continue
        for sign in (-1,1):
            for y in (5.,6.,7.,8.):
                center = origin[:2]+x*f+sign*y*left
                if polygon.buffer(1.5).covers(Point(center)) and not any(lane.covers(Point(center)) for lane in lanes):
                    sites.append((center,None,'mapped_crosswalk_extension'))
    # Use only tall, stationary, aligned side vehicles as occluders. Walk
    # across beyond their forward bumper so the crossing cannot pass through it.
    for blocker in actors:
        if blocker.get('source_object_type')!='car' or blocker.get('speed_mps',99)>.15:
            continue
        l,w,h = blocker['dimensions_lwh_m']
        if h < 1.9:
            continue
        heading = Rotation.from_quat(blocker['orientation_xyzw']).apply([1,0,0])[:2]
        d = np.asarray(blocker['position_xyz_m'])[:2]-origin[:2]
        x,y = float(d@f),float(d@left)
        if abs(heading@f)<.95 or not (5 <= x <= 30 and 2.5 <= abs(y) <= 8):
            continue
        for extra_x in (.7,1.2):
            for extra_y in (.65,1.,1.4):
                center=origin[:2]+(x+l/2+extra_x)*f+(y+math.copysign(w/2+extra_y,y))*left
                if any(p.covers(Point(center)) for p in lanes):
                    continue  # Do not label a traffic lane as a pedestrian origin.
                sites.append((center,blocker,'parked_vehicle_far_corner'))
    result=[]; sides=set()
    for center,blocker,support in sites:
        y=float((center-origin[:2])@left); side='left' if y>0 else 'right'
        if side in sides:
            continue
        direction=-math.copysign(1.,y)*left
        speed=1.8
        initial={'position_xyz_m':[*center.tolist(),ground+.85],
                 'orientation_xyzw':Rotation.from_euler('z',math.atan2(direction[1],direction[0])).as_quat().tolist(),
                 'velocity_world_mps':[*(direction*speed).tolist(),0.], 'speed_mps':speed,
                 'dimensions_lwh_m':[.6,.6,1.7]}
        mode=hidden_status(initial,state,blocker)
        if not mode:
            continue
        end=center+direction*(abs(y)+2.)
        path=LineString([center,end]).buffer(.4,cap_style=2)
        if any(path.intersects(p) for _,p in footprints):
            continue
        fit=crossing_fit(initial,state,blocker,ego.get('speed_mps',0.))
        if require_immediate_fit and not fit:
            continue
        aid='injected-ped-'+hashlib.sha256((state['candidate_id']+side+str(center.tolist())).encode()).hexdigest()[:12]
        result.append({'actor_id':aid,'actor_type':'pedestrian','origin':'synthetic_proposed','side':side,
            'event_id':'vru.pedestrian_crossing','subtypes':['hidden_entry_pedestrian_crossing'],
            'initially_present_in_source':False,'initially_visible':False,'initial_state':initial,
            'mode':'fixed_world_direction','status':'optional_hidden_spawn_pending_director',
            'visibility_entry':{'mode':mode,'occluder_actor_id':blocker['actor_id'] if blocker else None,
                'support':support,'full_body_hidden_geometry':True,'crossing_fit':fit,
                'policy':'present continuously from t=0; walk into view; no spawn toggle, fade or teleport'},
            'evidence':'calibrated full-body offscreen / source 3D OBB occlusion; clear fixed crossing segment',
            'limitations':['geometry alone does not verify source pixels or walkable surface; Director visual confirmation required',
                          'generated visual continuity still needs review']})
        sides.add(side)
    return result


def augment_base(record, folder, state=None):
    """Expose new proposals for frozen old bases without rewriting source files."""
    folder=Path(folder)
    if state is None:
        state=json.loads((folder/'initial_scene/state.json').read_text())
    if not state.get('camera',{}).get('sensor_to_ego'):
        return record
    bundle=json.loads((folder/'initial_scene/bundle.json').read_text())
    path=folder/'initial_scene'/bundle['map_geometry_path']
    geometry=json.loads(path.read_text())
    proposals=hidden_pedestrian_candidates(state,geometry)
    # Recompute synthetic pedestrians rather than trusting stale saved geometry.
    keep=[a for a in record['participants'] if not (a.get('actor_type')=='pedestrian' and a.get('origin')=='synthetic_proposed')]
    ids={a['actor_id'] for a in keep}
    factors=[{**f,'participant_ids':[aid for aid in f['participant_ids'] if aid in ids]} for f in record['participant_factor_candidates']]
    factors=[f for f in factors if f['participant_ids']]
    factors += [{'event_id':a['event_id'],'participant_ids':[a['actor_id']], 'subtypes':a['subtypes'],
                 'evidence':a['evidence'],'status':a['status'],'origin':a['origin']} for a in proposals]
    return {**record,'participants':keep+proposals,'participant_factor_candidates':factors}


def validate_entry(actor, state, speed, plan):
    entry=actor['visibility_entry']
    blocker=next((a for a in state['actors'] if a['actor_id']==entry.get('occluder_actor_id')),None)
    if hidden_status(actor['initial_state'],state,blocker)!=entry['mode']:
        raise ValueError('injected pedestrian is not fully hidden at the first frame')
    if not crossing_fit(actor['initial_state'],state,blocker,speed):
        raise ValueError('hidden pedestrian entry is infeasible at selected ego speed')
    confirmation=next((v for v in plan.get('synthetic_pedestrian_entries',[]) if v.get('actor_id')==actor['actor_id']),{})
    if (confirmation.get('hidden_at_start') is not True or confirmation.get('entry_mode')!=entry['mode'] or
            any(not isinstance(confirmation.get(k),str) or not confirmation[k].strip() for k in ('visual_evidence','emergence_plan'))):
        raise ValueError('Director must visually confirm the hidden pedestrian origin and continuous emergence')
