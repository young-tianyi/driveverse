"""Calibrated nuScenes pinhole semantic raster; 2D map and online 3D boxes."""
from __future__ import annotations
import json
from pathlib import Path
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from closed_loop.rendering.omnidream_hdmap import clip_near, project, CAR_EDGE_RGB, CAR_RGB, LANE_RGB
from closed_loop.rendering.semantic_boxes import render_actor_boxes

# Official OmniDreams v3 palette (interactive_drive.colors). These pixels
# encode semantic classes, not the visible paint/body color in the RGB image.
MAP_COLORS={'lane_divider':LANE_RGB,'road_divider':(253,1,232),
            'ped_crossing':(139,93,255),'stop_line':(108,179,59)}


def actor_colors(actor):
    """Return v3 front/back colours (the second is not an outline colour)."""
    category=actor.get('source_category',actor['category'])
    if category.startswith(('vehicle.bus','vehicle.truck','vehicle.trailer','vehicle.construction')):
        return (204,55,0),(255,192,64)
    if category=='automobile' or category.startswith('vehicle.car'):
        return CAR_RGB,CAR_EDGE_RGB
    if category.startswith('human.pedestrian'):
        return (148,0,62),(255,124,171)
    if category.startswith(('vehicle.bicycle','vehicle.motorcycle')):
        return (0,80,66),(102,208,198)
    return (53,26,20),(166,136,125)


def camera_points(xyz,state):
    ego=state['ego'];extrinsic=state['camera']['sensor_to_ego']
    rig=np.eye(4);rig[:3,:3]=Rotation.from_quat(ego['orientation_xyzw']).as_matrix();rig[:3,3]=ego['position_xyz_m']
    sensor=np.eye(4);sensor[:3,:3]=Rotation.from_quat(extrinsic['orientation_xyzw']).as_matrix();sensor[:3,3]=extrinsic['translation_xyz_m']
    matrix=np.linalg.inv(rig@sensor)
    return np.asarray(xyz)@matrix[:3,:3].T+matrix[:3,3]


class NuScenesHDMap:
    def __init__(self,scene):
        self.geometry=json.loads(Path(scene['initial_bundle']['map_geometry_path']).read_text())
        # Older bundles omitted divider styles. Recover them from their own
        # source map so existing audited selections use the corrected renderer.
        source=self.geometry.get('source_map_path')
        if source and not Path(source).is_absolute():
            source=str((Path(scene['initial_bundle']['map_geometry_path']).parent/source).resolve())
        if source and any('segment_types' not in g for g in self.geometry['geometry'] if g['role']=='lane_divider'):
            data=json.loads(Path(source).read_text())
            nodes={n['token']:[n['x'],n['y']] for n in data['node']}
            lines={l['token']:[nodes[n] for n in l['node_tokens']] for l in data['line']}
            styles={tuple(map(tuple,lines[r['line_token']])):r.get('lane_divider_segments',[])
                    for r in data['lane_divider']}
            for line in self.geometry['geometry']:
                if line['role']!='lane_divider' or 'segment_types' in line:continue
                segments=styles.get(tuple(map(tuple,line['xy_m'])),[])
                line['segment_types']=[s['segment_type'] for s in segments]
                line['segment_nodes_xy_m']=[nodes[s['node_token']] for s in segments]

    def render_one(self,state):
        camera=state['camera'];image=np.zeros((camera['height_px'],camera['width_px'],3),np.uint8)
        ground=self.geometry['ground_z_m']
        for line in self.geometry['geometry']:
            xy=np.array(line['xy_m']);points=camera_points(np.column_stack([xy,np.full(len(xy),ground)]),state)
            color=MAP_COLORS[line['role']]
            if line['role'] in ('ped_crossing','stop_line'):
                face=clip_near(points)
                if len(face)>=3 and face[:,2].mean()<150:
                    uv=np.clip(project(face,camera),-20000,20000).astype(np.int32)
                    cv2.fillPoly(image,[uv],color[::-1],cv2.LINE_AA)
                continue
            styles=line.get('segment_types',[]);nodes=line.get('segment_nodes_xy_m',[])
            distance=0.
            for i,(a,b) in enumerate(zip(xy[:-1],xy[1:])):
                segment=b-a;length=float(np.linalg.norm(segment))
                if length<1e-9:continue
                style=''
                if styles and nodes:
                    style=styles[int(np.argmin(np.linalg.norm(np.array(nodes)-a,axis=1)))]
                if style=='NIL':distance+=length;continue
                paint=(255,255,255) if 'WHITE' in style else (255,217,0) if 'YELLOW' in style else color
                # World-space ribbons give the model perspective-dependent
                # widths and visible forward motion; fixed pixel strokes do not.
                normal=np.array([-segment[1],segment[0]])/length*.075
                cuts=np.r_[np.arange(0,length,.25),length]
                for lo,hi in zip(cuts[:-1],cuts[1:]):
                    if 'DASHED' in style and (distance+(lo+hi)/2)%6>=3:continue
                    start=a+segment*(lo/length);end=a+segment*(hi/length)
                    corners=np.array([start-normal,start+normal,end+normal,end-normal])
                    face=clip_near(camera_points(np.column_stack([corners,np.full(4,ground)]),state))
                    if len(face)<3 or face[:,2].mean()>150:continue
                    uv=np.clip(project(face,camera),-20000,20000).astype(np.int32)
                    cv2.fillConvexPoly(image,uv,paint[::-1],cv2.LINE_AA)
                distance+=length
        image=cv2.cvtColor(image,cv2.COLOR_BGR2RGB)
        boxes=render_actor_boxes(state,camera_points,actor_colors)
        mask=boxes.any(axis=2);image[mask]=boxes[mask]
        return image

    def render(self,conditions):
        return [self.render_one(c['state']) for c in conditions]
