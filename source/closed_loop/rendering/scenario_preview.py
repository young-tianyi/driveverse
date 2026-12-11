"""Stack saved FRONT frames over their synchronized scenario BEV; no model calls."""
from __future__ import annotations

import json
import copy
from bisect import bisect_right
import math
from pathlib import Path
import subprocess

import cv2
import numpy as np


def recorded_frames(run):
    """Use the same unique timestamps as the pure FRONT export."""
    frames = {}
    blocks = []
    for file in (Path(run)/'world_model').rglob('omnidream_block.json'):
        block = json.loads(file.read_text())
        blocks.append((block['block_index'], file.parent, block))
    for _, folder, block in sorted(blocks):
        for frame in block['frames']:
            frames[round(frame['time_s'], 8)] = (folder, frame, block)
    if not frames:
        raise ValueError('no saved model frames for scenario preview')
    return sorted(frames.items())


def resample_video_frames(frames, end_time_s, fps=30):
    """Choose the latest executed frame on each video tick; preserve source times.

    A .25 s decision produces eight native model frames, whose last gap is
    1/60 s. Counting them all at 30 FPS would slow the video by 6.7 percent.
    """
    times=[row[0] for row in frames]
    count=math.ceil(end_time_s*fps-1e-8)
    return [frames[max(0,bisect_right(times,i/fps+1e-8)-1)] for i in range(count)]


def video_frames(run, *, end_time_s=None, fps=30):
    frames=recorded_frames(run)
    end=frames[-1][0]+1/fps if end_time_s is None else end_time_s
    return resample_video_frames(frames,end,fps)


def condition_state_path(run, folder, frame, block):
    path = Path(frame['state_path'])
    if not path.is_absolute():
        path = folder/path
    if not path.is_file():
        path = Path(run)/'world_model'/block['episode_id']/'conditions'/path.parent.name/'state.json'
    if not path.is_file():
        raise ValueError('missing matching scenario state: '+str(path))
    return path


def export_scenario_video(run, path, *, end_time_s=None):
    run, path = Path(run), Path(path)
    frames = video_frames(run,end_time_s=end_time_s)
    if not frames:raise ValueError('empty scenario video interval')
    temporary = path.with_name(path.stem+'_encoding.mp4')
    encoded = path.with_name(path.stem+'_ready.mp4')
    video = cv2.VideoWriter(str(temporary), cv2.VideoWriter_fourcc(*'mp4v'), 30, (960, 960))
    if not video.isOpened():
        raise RuntimeError('scenario video writer failed')
    timeline = []

    def fit(canvas, image, top, height):
        scale = min(960/image.shape[1], height/image.shape[0])
        width, h = max(1, round(image.shape[1]*scale)), max(1, round(image.shape[0]*scale))
        x, y = (960-width)//2, top+(height-h)//2
        canvas[y:y+h, x:x+width] = cv2.resize(image, (width, h))

    try:
        for timestamp, (folder, item, block) in frames:
            state_path = condition_state_path(run, folder, item, block)
            state = json.loads(state_path.read_text())
            if abs(state['time_s']-item['time_s']) > 1e-7:
                raise ValueError('scenario state/frame timestamp mismatch')
            front = cv2.imread(str(folder/item['image_path']))
            bev = cv2.imread(str(state_path.with_name('topdown.png')))
            if front is None or bev is None:
                raise ValueError('missing saved FRONT or scenario BEV frame')
            canvas = np.full((960, 960, 3), (25, 20, 16), dtype=np.uint8)
            fit(canvas, front, 28, 540)
            fit(canvas, bev, 596, 364)
            for text, y in [(f'Generated FRONT | simulation t={timestamp:.2f}s', 20),
                            (f'Scenario evolution (recorded geometry) | ego {state["ego"]["speed_mps"]:.1f}m/s', 588)]:
                cv2.putText(canvas, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, .52,
                            (235, 230, 220), 1, cv2.LINE_AA)
            video.write(canvas)
            timeline.append({'video_time_s': len(timeline)/30, 'time_s': item['time_s'],
                             'state_path': str(state_path), 'frame_path': str(folder/item['image_path'])})
        video.release()
        subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', str(temporary), '-an',
                        '-c:v', 'libx264', '-preset', 'fast', '-crf', '20', '-pix_fmt', 'yuv420p',
                        '-movflags', '+faststart', str(encoded)], check=True)
        encoded.replace(path)
        path.with_suffix('.timeline.json').write_text(json.dumps({
            'schema_version': 'scenario.preview_timeline.v1', 'fps': 30, 'frames': timeline,
            'source': 'saved generated FRONT and matching recorded scenario BEV; no model calls'
        }, ensure_ascii=False, indent=2)+'\n')
    finally:
        video.release()
        temporary.unlink(missing_ok=True)
        encoded.unlink(missing_ok=True)
    return path.resolve()


def export_geometry_videos(run, directory, *, end_time_s=None):
    """Project executed states and expose exact model controls, without inference.

    Runtime rgb.png can be a static bootstrap photograph, so never use it as
    geometry. Project saved poses with the same calibrated renderer as WS Ego.
    hdmap_path preserves the exact semantic pixels actually used by OmniDreams.
    """
    run,directory=Path(run),Path(directory)
    directory.mkdir(parents=True,exist_ok=True)
    episode=json.loads((run/'episode.json').read_text())
    bundle_path=Path(episode['config']['initial_bundle_path'])
    bundle=json.loads(bundle_path.read_text())
    map_path=Path(bundle['map_geometry_path'])
    if not map_path.is_absolute():bundle['map_geometry_path']=str((bundle_path.parent/map_path).resolve())
    if bundle['dataset']=='waymo':
        from closed_loop.rendering.ws_front import PreparedWaymoMap
        renderer=PreparedWaymoMap({'initial_bundle':bundle})
    else:
        from closed_loop.rendering.nuscenes_hdmap import NuScenesHDMap
        renderer=NuScenesHDMap({'initial_bundle':bundle})
    frames=video_frames(run,end_time_s=end_time_s)
    if not frames:raise ValueError('empty geometry video interval')
    names={'geometry':'geometry_front.mp4','conditioning':'omnidream_condition_front.mp4',
        'comparison':'generated_geometry_and_ws.mp4'}
    targets={k:directory/name for k,name in names.items()}
    temporary={k:p.with_name(p.stem+'_encoding.mp4') for k,p in targets.items()}
    encoded={k:p.with_name(p.stem+'_ready.mp4') for k,p in targets.items()}
    videos={};timeline=[]

    def fit(canvas,image,x,y,width,height):
        scale=min(width/image.shape[1],height/image.shape[0])
        w,h=max(1,round(image.shape[1]*scale)),max(1,round(image.shape[0]*scale))
        left,top=x+(width-w)//2,y+(height-h)//2
        canvas[top:top+h,left:left+w]=cv2.resize(image,(w,h))

    try:
        for timestamp,(folder,item,block) in frames:
            state_path=condition_state_path(run,folder,item,block)
            state=json.loads(state_path.read_text())
            if abs(state['time_s']-timestamp)>1e-7:raise ValueError('geometry/state timestamp mismatch')
            paths=dict(geometry=state_path.with_name('geometry_front.png'),
                conditioning=folder/item['hdmap_path'],generated=folder/item['image_path'],
                bev=state_path.with_name('topdown.png'))
            geometry_state=copy.deepcopy(state)
            for actor in geometry_state['actors']:actor['conditioning_eligible']=True
            geometry=cv2.cvtColor(renderer.render_one(geometry_state),cv2.COLOR_RGB2BGR)
            if not cv2.imwrite(str(paths['geometry']),geometry):raise RuntimeError('could not save geometric FRONT')
            images={k:cv2.imread(str(p)) for k,p in paths.items() if k!='geometry'}
            images['geometry']=geometry
            if any(v is None for v in images.values()):raise ValueError('missing saved geometry or semantic condition frame')
            panels=[('generated','SimWAM generated FRONT'),('geometry','SimWAM runtime geometry FRONT'),
                ('conditioning','OmniDreams actual semantic FRONT input'),('bev','SimWAM executed WS / BEV')]
            canvas=np.full((864,1440,3),(25,20,16),dtype=np.uint8)
            for i,(key,label) in enumerate(panels):
                x,y=(i%2)*720,(i//2)*432
                fit(canvas,images[key],x,y+30,720,402)
                cv2.putText(canvas,f'{label} | t={timestamp:.2f}s',(x+10,y+21),
                    cv2.FONT_HERSHEY_SIMPLEX,.47,(235,230,220),1,cv2.LINE_AA)
            images['comparison']=canvas
            for key in targets:
                im=images[key]
                if key not in videos:
                    videos[key]=cv2.VideoWriter(str(temporary[key]),cv2.VideoWriter_fourcc(*'mp4v'),30,(im.shape[1],im.shape[0]))
                    if not videos[key].isOpened():raise RuntimeError('geometry video writer failed')
                videos[key].write(im)
            timeline.append(dict(video_time_s=len(timeline)/30,time_s=timestamp,state_path=str(state_path),
                geometry_path=str(paths['geometry']),conditioning_path=str(paths['conditioning']),
                generated_path=str(paths['generated']),condition_id=item['condition_id']))
        for video in videos.values():video.release()
        for key in targets:
            subprocess.run(['ffmpeg','-v','error','-y','-i',str(temporary[key]),'-an',
                '-c:v','libx264','-threads','2','-preset','fast','-crf','20','-pix_fmt','yuv420p',
                '-movflags','+faststart',str(encoded[key])],check=True)
            encoded[key].replace(targets[key])
        manifest=dict(schema_version='simwam.geometry_preview.v2',fps=30,frames=timeline,
            frame_count=len(timeline),duration_s=len(timeline)/30,world_model_called=False,
            policy_input='generated RGB, not runtime geometry or semantic condition image',
            geometry_source='calibrated WS FRONT projection of saved SimWAM executed states; all physical actors',
            conditioning_source='saved exact OmniDreams hdmap_path; no rerendering',
            videos={k:str(p.resolve()) for k,p in targets.items()})
        targets['comparison'].with_suffix('.timeline.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    finally:
        for video in videos.values():video.release()
        for p in [*temporary.values(),*encoded.values()]:p.unlink(missing_ok=True)
    return manifest
