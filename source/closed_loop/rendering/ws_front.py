"""Calibrated geometric FRONT for Ego; internal WS remains available to actors."""
import copy
import subprocess
import cv2
import numpy as np


def export_comparison(directory, *, ego_label='EGO INPUT - GEOMETRIC FRONT'):
    """Both streams are captured at the same physics steps, without retiming."""
    from pathlib import Path
    directory=Path(directory)
    layout=(f"[0:v]pad=iw:ih+40:0:40:black,drawtext=text='{ego_label.replace(':',' -')}':"
            "x=12:y=10:fontsize=20:fontcolor=white[f];"
            "[1:v]scale=768:640,pad=iw:ih+40:0:40:black,drawtext=text='HUMAN REVIEW - BEV':"
            "x=12:y=10:fontsize=20:fontcolor=white[b];[f][b]hstack[v]")
    # Match the front height for both Waymo and nuScenes camera aspect ratios.
    cap=cv2.VideoCapture(str(directory/'scenario_front.mp4'))
    height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT));cap.release()
    bev_width=round(height*960/800/2)*2
    layout=layout.replace('scale=768:640',f'scale={bev_width}:{height}')
    subprocess.run(['ffmpeg','-v','error','-y','-i',str(directory/'scenario_front.mp4'),
        '-i',str(directory/'scenario_evolution.mp4'),'-filter_complex',layout,'-map','[v]',
        '-an','-c:v','libx264','-preset','fast','-crf','20','-pix_fmt','yuv420p',
        '-movflags','+faststart',str(directory/'front_and_bev.mp4')],check=True)

PROMPT='''You drive EGO using only current and past geometric FRONT camera images.
This is a perspective semantic WS rendering, not a photograph or bird's-eye view.
Blue solid boxes are cars; orange/red boxes are large vehicles; pink boxes are
pedestrians; teal boxes are cyclists. Darker/lighter ends indicate front/rear,
not adversarial roles. All participants use the same class palette. Road lines
are calibrated map geometry. Boxes occlude each other. Buildings and vegetation
are not modeled, so do not assume photorealistic visibility.
Estimate approach and motion from time-labelled FRONT history. You have your own
speed and navigation but NO ground-truth actor positions, velocities, IDs, plans,
rear traffic or hidden-object list. Do not infer a clear adjacent/rear lane from
absence in this forward camera. Brake or steer based on visible evidence; resume
normal progress when the route clears rather than stopping indefinitely.
The top two panels are older and newer FRONT history, the bottom is current.
Road bends follow navigation automatically. Control acceleration_mps2 and route-
relative lateral_speed_mps (positive left). Steering and heading evolve smoothly,
and stopped bodies do not rotate. Inference pauses simulation. Obey interface
limits and return only the required driving.action.v1 JSON action and reason.
No tools, code, future-state knowledge or deliberate contact.'''


class PreparedWaymoMap:
    """Reuse static road ribbons and transform their vertices once per frame."""
    def __init__(self,scene):
        from closed_loop.rendering.waymo_hdmap import WaymoHDMap
        from closed_loop.rendering.nuscenes_hdmap import MAP_COLORS
        faces=[];self.colors=[]
        def add(points,color):
            faces.append(points);self.colors.append(color)
        for line in WaymoHDMap(scene).geometry:
            xyz=np.asarray(line['xyz_m']);role=line['role'];style=line.get('style','')
            color=MAP_COLORS[role]
            if role=='ped_crossing':add(xyz,color);continue
            color=(255,217,0) if 'YELLOW' in style else (255,255,255) if 'WHITE' in style else color
            distance=0.
            for a,b in zip(xyz[:-1],xyz[1:]):
                delta=b-a;length=float(np.linalg.norm(delta[:2]))
                if length<1e-8:continue
                normal=np.array([-delta[1],delta[0],0.])/length*.075
                cuts=np.r_[np.arange(0,length,.5),length]
                for lo,hi in zip(cuts[:-1],cuts[1:]):
                    if 'BROKEN' in style and (distance+(lo+hi)/2)%6>=3:continue
                    start=a+delta*(lo/length);end=a+delta*(hi/length)
                    add(np.array([start-normal,start+normal,end+normal,end-normal]),color)
                distance+=length
        self.offsets=np.r_[0,np.cumsum([len(f) for f in faces])]
        self.points=np.concatenate(faces) if faces else np.empty((0,3))

    def render_one(self,state):
        from closed_loop.rendering.nuscenes_hdmap import camera_points,actor_colors
        from closed_loop.rendering.omnidream_hdmap import clip_near,project
        from closed_loop.rendering.semantic_boxes import render_actor_boxes
        camera=state['camera'];image=np.zeros((camera['height_px'],camera['width_px'],3),np.uint8)
        points=camera_points(self.points,state)
        for i,color in enumerate(self.colors):
            face=points[self.offsets[i]:self.offsets[i+1]]
            if face[:,2].max()<.3 or face[:,2].min()>150:continue
            face=clip_near(face)
            if len(face)<3:continue
            uv=np.clip(project(face,camera),-20000,20000).astype(np.int32)
            cv2.fillPoly(image,[uv],color,cv2.LINE_AA)
        boxes=render_actor_boxes(state,camera_points,actor_colors)
        mask=boxes.any(axis=2);image[mask]=boxes[mask]
        return image

class FrontGeometry:
    def __init__(self,core,width=960):
        self.camera=copy.deepcopy(core._camera_metadata['front_wide'])
        scale=width/self.camera['width_px']
        self.camera['width_px']=width
        self.camera['height_px']=round(self.camera['height_px']*scale)
        for key in ('fx_px','fy_px','cx_px','cy_px'):self.camera['intrinsics'][key]*=scale
        self.camera.update(view='ws_front_geometry',renderer='calibrated_semantic_boxes_depth_test')
        if core.is_waymo or getattr(core, 'is_pav', False):
            cls=PreparedWaymoMap
        else:
            from closed_loop.rendering.nuscenes_hdmap import NuScenesHDMap
            cls=NuScenesHDMap
        self.renderer=cls({'initial_bundle':core.bundle})

    def render(self,core):
        state=core.world_state(self.camera)
        # Source-RGB eligibility is irrelevant to a live physical camera: render
        # ALL physical bodies, then camera clipping and depth decide visibility.
        for actor in state['actors']:actor['conditioning_eligible']=True
        rgb=self.renderer.render_one(state)
        return cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR)

def ego_observation(observation,history,camera):
    keep=('schema_version','observation_id','episode_id','time_s','control_period_s',
          'ego','route_remaining_m','coordinate_frames','navigation')
    result={k:copy.deepcopy(observation[k]) for k in keep}
    now=observation['time_s'];current=history[-1]
    past=[]
    for age in (1.,.5):
        eligible=[h for h in history if h['time_s']<=now-age+1e-7]
        past.append(eligible[-1] if eligible else history[0])
    def labelled(item,width):
        frame=item['frame'];h=round(frame.shape[0]*width/frame.shape[1])
        frame=cv2.resize(frame,(width,h))
        cv2.putText(frame,f"FRONT t={item['time_s']:.2f}s",(10,24),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),1,cv2.LINE_AA)
        return frame
    result.update(image=np.vstack((np.hstack([labelled(p,480) for p in past]),labelled(current,960))),
        image_view='ws_front_geometry',camera=copy.deepcopy(camera),
        observation_backend=dict(name='cpu_ws_front_geometry',generated=False,
            policy_input='geometric FRONT history + ego proprioception + navigation',
            history_times_s=[x['time_s'] for x in past]+[current['time_s']],
            occlusion='depth-tested participant boxes; no buildings or vegetation'))
    return result
