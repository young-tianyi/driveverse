"""Waymo road geometry and materialization of a prepared scene."""
import json
from pathlib import Path

import numpy as np
from shapely.geometry import LineString

from closed_loop.scenes.initial_scene_pool import digest, write_json, local_features, nearest_polyline


class WaymoMap:
    def __init__(self, data, world_to_local):
        self.data = data
        self.transform = np.asarray(world_to_local)
        self.by_id = {str(f['id']): f for f in data['map_features']}
        self.geometry = []
        self.lanes = []
        self.areas = {'crosswalk': []}
        for feature in data['map_features']:
            fid = str(feature['id'])
            if 'lane' in feature:
                lane = feature['lane']
                if lane.get('type') not in {'TYPE_FREEWAY', 'TYPE_SURFACE_STREET'}: continue
                center = self.points(lane.get('polyline', []))
                if len(center) < 2: continue
                widths = [self.boundary_width(lane, center, side) for side in ('left', 'right')]
                width = sum(w if w is not None else 1.75 for w in widths)
                if not 2.4 <= width <= 6.: continue
                # Conservative corridor only where both source boundaries exist.
                polygon = LineString(center[:, :2]).buffer(min(w for w in widths if w is not None),
                    cap_style=2, join_style=2) if all(w is not None for w in widths) else None
                self.lanes.append(dict(lane_id=fid, center=center, width_m=width,
                    direction='FORWARD', vehicle_types=['CAR'], use_types=[], polygon=polygon,
                    width_source='source boundaries' if polygon is not None else 'nominal fallback'))
            for kind, role, field in [('road_line', 'lane_divider', 'polyline'),
                                       ('road_edge', 'road_divider', 'polyline'),
                                       ('crosswalk', 'ped_crossing', 'polygon')]:
                if kind not in feature: continue
                points = self.points(feature[kind].get(field, []))
                if len(points) < 2: continue
                style = feature[kind].get('type', '')
                self.geometry.append({'feature_id': fid, 'role': role,
                    'xy_m': points[:, :2].tolist(), 'xyz_m': points.tolist(), 'style': style})
                if kind == 'crosswalk': self.areas['crosswalk'].append(points)

    def points(self, values):
        if not values: return np.empty((0, 3))
        xyz = np.array([[p.get(a, 0.) for a in ('x', 'y', 'z')] for p in values])
        return xyz @ self.transform[:3, :3].T + self.transform[:3, 3]

    def boundary_width(self, lane, center, side):
        distances = []
        for ref in lane.get(side + '_boundaries', []):
            feature = self.by_id.get(str(ref['boundary_feature_id']), {})
            line = feature.get('road_line', feature.get('road_edge', {}))
            boundary = self.points(line.get('polyline', []))
            if len(boundary) < 2: continue
            a = ref.get('lane_start_index', 0); b = ref.get('lane_end_index', len(center)-1)
            for p in center[a:b+1:3]:
                nearest, _ = nearest_polyline(boundary, p)
                distance = float(np.linalg.norm(nearest[:2]-p[:2]))
                if 1.2 <= distance <= 3.: distances.append(distance)
        return float(np.percentile(distances, 20)) if distances else None

    def features(self, ego, actors):
        f = local_features(ego, actors, self.lanes, self.areas)
        for side in ('lead', 'left', 'right'):
            moving = {a['actor_id'] for a in actors if a['speed_mps'] >= 1.}
            f[side+'_actor_ids'] = [i for i in f[side+'_actor_ids'] if i in moving]
        f['topology_quality'] = 'Waymo source lane centerlines; boundary-derived or nominal widths; local geometric adjacency'
        return f


def materialize(candidate, output):
    scene_path=Path(candidate['scene_state_path']); scene=json.loads(scene_path.read_text())
    state=next(s for s in scene['states'] if s['candidate_id']==candidate['candidate_id'])
    if state['dataset']!='waymo': raise ValueError('Waymo materializer requires Waymo state')
    output=Path(output).resolve(); output.mkdir(parents=True,exist_ok=True)
    write_json(output/'state.json',state); anchor=state['source_timestamp_us']; route=scene['ego_route']
    navigation=[state['ego']['position_xyz_m']]+[p for t,p in zip(route['timestamps_us'],route['positions_xyz_m']) if t>anchor]
    write_json(output/'navigation.json',{'positions_xyz_m':navigation,'usage':'geometry only; no recorded speed policy'})
    geometry=json.loads((scene_path.parent/'map_geometry.json').read_text())
    # A later sampled anchor can sit above/below the first frame on a slope.
    # This scalar is only the injection fallback; map rendering keeps full 3D.
    geometry['ground_z_m']=state['ego']['position_xyz_m'][2]
    write_json(output/'map_geometry.json',geometry)
    bundle={'schema_version':'initial_scene.bundle.v1','dataset':'waymo','candidate_id':candidate['candidate_id'],
        'source_timestamp_us':anchor,'source_sample_timestamp_us':state['annotation_timestamp_us'],
        'image':dict(candidate['image'],sha256=digest(candidate['image']['path'])),
        'source_scene_state_path':str(scene_path),'coordinate_frame':state['coordinate_frame'],
        'world_to_local':scene['world_to_local'],'timestamp_source':state['timestamp_source']}
    for key,name in [('state','state.json'),('navigation','navigation.json'),('map_geometry','map_geometry.json')]:
        bundle[key+'_path']=str(output/name); bundle[key+'_sha256']=digest(output/name)
    write_json(output/'bundle.json',bundle)
    return output/'bundle.json'
