"""Optional t0 participants, hidden in the unchanged reference photograph.

The Director selects IDs from this catalog just like recorded participants.
Only selected additions enter the derived bundle; there is no deferred spawn.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from closed_loop.rendering.actor_conditioning import visibility, validate_reference_seed
from closed_loop.simulation.environment import write_json
from closed_loop.simulation.motion_smoothing import MODEL as SMOOTH_MODEL


def optional_additions(core):
    if not core.is_waymo:
        return []
    from closed_loop.scenes.waymo_hidden_pedestrian import hidden_pedestrian_candidates
    from closed_loop.scenes.waymo_intersection_proposals import intersection_vehicle_proposals
    from closed_loop.simulation.road_height import RoadHeight
    from closed_loop.simulation.geometry import body_polygon

    state=core.initial
    geometry=json.loads(Path(core.bundle['map_geometry_path']).read_text())
    navigation=json.loads(Path(core.bundle['navigation_path']).read_text())
    # No constant-ego-speed arrival filter: the Director can use the entry as
    # the second event after ego reacts, with live Actor timing.
    proposals=hidden_pedestrian_candidates(state,geometry,require_immediate_fit=False)
    proposals+=intersection_vehicle_proposals(state,navigation,geometry,
        scene_path=core.bundle.get('source_scene_state_path'))
    height=RoadHeight(geometry.get('geometry',[]))
    f=core.ego_heading;left=np.array([-f[1],f[0]])
    result=[]
    def footprint(actor):
        heading=Rotation.from_quat(actor['orientation_xyzw']).apply([1.,0.,0.])[:2]
        return body_polygon(actor['position_xyz_m'][:2],heading,*actor['dimensions_lwh_m'][:2])
    occupied=[footprint(a) for a in state['actors']]+[
        footprint({**state['ego'],'dimensions_lwh_m':[4.6,1.9,1.5]})]
    for proposal in proposals:
        ped=proposal['actor_type']=='pedestrian'
        actor=copy.deepcopy(proposal['initial_state'])
        xy=np.array(actor['position_xyz_m'][:2]);delta=xy-core.ego_position
        x,y=float(delta@f),float(delta@left)
        if not (0.<x<70. and abs(y)<60.):
            continue
        # Pedestrian source helper uses a scene-wide ground level. Anchor the
        # added body to the local road instead (including sloped approaches).
        if ped:
            z=height.plane(*xy,actor['position_xyz_m'][2]-.85)[0]+.85
            actor['position_xyz_m'][2]=float(z)
        actor.update(actor_id=proposal['actor_id'],
            category='human.pedestrian' if ped else 'automobile',
            source_category='human.pedestrian.adult' if ped else 'vehicle.car',
            source_object_type='pedestrian' if ped else 'car',origin='synthetic',
            initially_present_in_source=False,
            visibility_entry=copy.deepcopy(proposal.get('visibility_entry') or proposal.get('vehicle_visibility_entry')))
        first=visibility(actor,state)
        if first['status'] not in {'outside_view','occluded'}:
            continue
        body=footprint(actor)
        if any(body.intersection(other).area>1e-6 for other in occupied):
            continue
        if ped:
            direction=Rotation.from_quat(actor['orientation_xyzw']).apply([1.,0.,0.])[:2]
            path=np.array([xy+d*direction for d in (0.,(abs(y)+4.)/2,abs(y)+4.)])
            xyz=np.column_stack((path,[height.height(p,actor['position_xyz_m'],.85) for p in path]))
        else:
            xyz=np.array(proposal['recorded_path_candidate']['positions_xyz_m'],float)
            xyz[0]=actor['position_xyz_m']
            xyz=xyz[np.r_[True,np.linalg.norm(np.diff(xyz[:,:2],axis=0),axis=1)>1e-6]]
            path=xyz[:,:2]
        motion={'actor_id':actor['actor_id'],'mode':'path','path_xy_m':path.tolist(),
            'path_xyz_m':xyz.tolist(),
            'path_note':'Added participant exists continuously from t=0, initially outside FRONT or source-occluded. '
                'Follow this continuous walking / directed-map path; Actor controls live speed and timing.'}
        if ped:
            motion.update(speed_ceiling_mps=2.2,acceleration_limits_mps2=[-2.,1.])
        else:
            motion['motion_model']=SMOOTH_MODEL
        rel=(path-core.ego_position)@np.column_stack((f,left))
        brief={'actor_id':actor['actor_id'],'ws_label':f'ADD{len(result)+1}',
            'label_note':'Optional addition; not drawn among the recorded WS participants.',
            'selectable':True,'origin':'synthetic_proposed',
            'category':actor['source_category'],'forward_m':x,'left_m':y,
            'speed_mps':actor['speed_mps'],'heading_alignment':float(
                Rotation.from_quat(actor['orientation_xyzw']).apply([1.,0.,0.])[:2]@f),
            'capabilities':['pedestrian'] if ped else ['crossing'],
            'motion_mode':'path','initial_visibility':first,
            'dimensions_m':actor['dimensions_lwh_m'][:2],
            'path_length_m':float(np.linalg.norm(np.diff(path,axis=0),axis=1).sum()),
            'path_relative_waypoints_m':rel[np.unique(np.linspace(0,len(rel)-1,min(12,len(rel))).astype(int))].tolist(),
            'speed_ceiling_mps':2.2 if ped else max(14.,actor['speed_mps']),
            'entry_policy':'Present from t=0; continuous physical entry, never spawn/teleport. '
                'Use only if the current RGB supports this sidewalk/road approach.'}
        if ped:
            brief['walking_path_editable']=True
        result.append({'actor':actor,'motion':motion,'context':brief})
        occupied.append(body)
    return result


def materialize_selected(cfg, additions, selected_ids, dest):
    """Keep the recorded bundle intact and append selected t0 bodies locally."""
    chosen=[a for a in additions if a['actor']['actor_id'] in selected_ids]
    if not chosen:
        return
    source=Path(cfg['scenario']['initial_bundle_path']).resolve()
    bundle=json.loads(source.read_text())
    for field in ('state_path','navigation_path','map_geometry_path','map_tables_dir','source_scene_state_path'):
        if bundle.get(field) and not Path(bundle[field]).is_absolute():
            bundle[field]=str((source.parent/bundle[field]).resolve())
    for key in ('path','original_path'):
        if bundle.get('image',{}).get(key) and not Path(bundle['image'][key]).is_absolute():
            bundle['image'][key]=str((source.parent/bundle['image'][key]).resolve())
    state=json.loads(Path(bundle['state_path']).read_text())
    state['actors'].extend(copy.deepcopy(a['actor']) for a in chosen)
    # Existing reference-image contract: additions must not contradict t0 RGB.
    validate_reference_seed(state, {'method':'reference'})
    folder=Path(dest)/'added_initial_scene';folder.mkdir()
    write_json(folder/'state.json',state)
    bundle.update(state_path=str(folder/'state.json'),
        state_sha256=hashlib.sha256((folder/'state.json').read_bytes()).hexdigest())
    write_json(folder/'bundle.json',bundle)
    write_json(Path(dest)/'design/selected_additions.json',chosen)
    cfg['scenario']['initial_bundle_path']=str(folder/'bundle.json')
