"""Waymo 3D road ribbons and boxes in the rectified FRONT camera."""
from __future__ import annotations
import json
from pathlib import Path
import cv2
import numpy as np
from closed_loop.rendering.nuscenes_hdmap import actor_colors, camera_points, MAP_COLORS
from closed_loop.rendering.omnidream_hdmap import clip_near, project
from closed_loop.rendering.semantic_boxes import render_actor_boxes


class WaymoHDMap:
    def __init__(self, scene):
        self.geometry=json.loads(Path(scene['initial_bundle']['map_geometry_path']).read_text())['geometry']

    def render_one(self, state):
        camera=state['camera']; image=np.zeros((camera['height_px'],camera['width_px'],3),np.uint8)
        def fill(xyz, color):
            points=camera_points(xyz,state)
            if points[:,2].max()<.3 or points[:,2].min()>150: return
            face=clip_near(points)
            if len(face)<3: return
            uv=np.clip(project(face,camera),-20000,20000).astype(np.int32)
            cv2.fillPoly(image,[uv],color[::-1],cv2.LINE_AA)
        for line in self.geometry:
            xyz=np.asarray(line['xyz_m']); role=line['role']; style=line.get('style','')
            color=MAP_COLORS[role]
            if role=='ped_crossing':
                fill(xyz,color); continue
            color=(255,217,0) if 'YELLOW' in style else (255,255,255) if 'WHITE' in style else color
            broken='BROKEN' in style; distance=0.
            for a,b in zip(xyz[:-1],xyz[1:]):
                delta=b-a; length=float(np.linalg.norm(delta[:2]))
                if length<1e-8: continue
                normal=np.array([-delta[1],delta[0],0.])/length*.075
                cuts=np.r_[np.arange(0,length,.5),length]
                for lo,hi in zip(cuts[:-1],cuts[1:]):
                    if broken and (distance+(lo+hi)/2)%6>=3: continue
                    start=a+delta*(lo/length); end=a+delta*(hi/length)
                    fill(np.array([start-normal,start+normal,end+normal,end-normal]),color)
                distance+=length
        boxes=render_actor_boxes(state,camera_points,actor_colors)
        mask=boxes.any(axis=2)
        image=cv2.cvtColor(image,cv2.COLOR_BGR2RGB); image[mask]=boxes[mask]
        return image

    def render(self, conditions):
        return [self.render_one(c['state']) for c in conditions]
