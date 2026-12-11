"""Preview all recorded model-block frames with their actual states and controls."""
from __future__ import annotations
import json
from pathlib import Path
import subprocess
import cv2

from closed_loop.simulation.environment import file_hash,write_json
from closed_loop.simulation.driving_video import annotated_frame
from closed_loop.simulation.global_base_pipeline import writer,transcode_browser_video


def make_block_video(directory):
    directory=Path(directory).resolve()
    episode=json.loads((directory/'episode.json').read_text())
    trace_path=directory/'agent_trace.json'
    trace=json.loads(trace_path.read_text()) if trace_path.exists() else {'agent':'HTTP/manual','receipts':[]}
    receipts=[r for r in trace['receipts'] if r['status']=='executed']
    blocks=[]
    for path in (directory/'world_model').rglob('omnidream_block.json'):
        block=json.loads(path.read_text())
        if block['episode_id']==episode['episode_id']:blocks.append((path.parent,block))
    blocks.sort(key=lambda item:item[1]['block_index'])
    if not blocks:raise ValueError('no recorded OmniDreams blocks')
    if abs(blocks[-1][1]['time_s']-episode['final_info']['time_s'])>1e-7:
        raise ValueError('final model block is missing; numeric episode remains available')
    path=directory/'omnidream_control_preview.mp4';video=writer(path,(1600,720),fps=30)
    if not video.isOpened():raise RuntimeError('video writer failed')
    timeline=[]
    class SavedState:
        def __init__(self,state,receipt):
            self.time_s=state['time_s'];self.ego_speed=state['ego']['speed_mps']
            self.ego_lateral=state['ego']['lateral_offset_m'];self.receipt=receipt
            self.actor_intervention=state.get('actor_intervention',{})
            self.actor_control=state.get('actor_control',{})
            self.terminated=episode['final_info']['terminated'] and abs(self.time_s-episode['final_info']['time_s'])<1e-7
        def info(self):return {'execution_receipt':self.receipt,'actor_intervention':self.actor_intervention,'actor_control':self.actor_control}
        def render(self,view):
            if view!='topdown':raise ValueError('only recorded debug BEV is supported')
            image=cv2.imread(str(self.bev_path))
            if image is None:raise ValueError('missing recorded BEV')
            return image
    try:
        for folder,block in blocks:
            # Bootstrap/terminal padding shares a timestamp; keep its final
            # output, which is the image actually delivered to the policy.
            frames={item['time_s']:item for item in block['frames']}
            # The first model call repeats the t=0 condition to initialize the
            # temporal cache. The final frame is the observation actually
            # returned to the policy; preview that exact frame so displayed
            # pixels and the model's temporal state stay aligned.
            index=block['block_index']
            policy=receipts[index-1] if index and index<=len(receipts) else {}
            execution=policy.get('execution_receipt',{})
            if not execution and index:
                record=episode['records'][index]
                execution={'requested_action':record['action']['requested'],
                           'applied_action':record['action']['applied']}
            for timestamp,item in sorted(frames.items()):
                image_path=folder/item['image_path']
                expected_hash = item.get('image_sha256')
                if expected_hash and file_hash(image_path)!=expected_hash:
                    raise ValueError('recorded bootstrap/model image hash mismatch')
                image=cv2.imread(str(image_path))
                if image is None:raise ValueError('missing generated block frame')
                state_path=Path(item['state_path'])
                # Conditions and videos remain usable after moving the run folder.
                if not state_path.is_relative_to(directory):
                    state_path=directory/'world_model'/block['episode_id']/'conditions'/state_path.parent.name/'state.json'
                state=json.loads(state_path.read_text())
                if abs(state['time_s']-timestamp)>1e-7:raise ValueError('recorded state/frame time mismatch')
                env=SavedState(state,execution);env.bev_path=state_path.with_name('topdown.png')
                frame=annotated_frame(env,policy,label='OmniDreams / '+trace['agent'],camera_image=image)
                video.write(frame)
                timeline.append({'video_time_s':(len(timeline))/30,'time_s':timestamp,
                    'block_index':index,'action':execution.get('applied_action'),
                    'frame_path':str(image_path.relative_to(directory)),
                    'generation_latency_s':block['model_latency_s'],
                    'actor_intervention':state.get('actor_intervention'),
                    'actor_control':state.get('actor_control'),
                    'bootstrap_source':'world_model_policy_observation' if index == 0 else None,
                    'agent_latency_s':policy.get('inference_latency_s')})
    finally:video.release()
    transcode_browser_video(path)
    subprocess.run(['ffmpeg','-y','-i',str(path),'-an','-c:v','libvpx-vp9','-deadline','realtime',
                    '-cpu-used','6','-b:v','0','-crf','36',str(path.with_suffix('.webm'))],
                   check=True,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE)
    write_json(directory/'omnidream_control_timeline.json',{'schema_version':'omnidreams.video_timeline.v1',
        'fps':30,'frames':timeline,'source':'recorded actual model blocks; no regeneration'})
    return {'video':str(path),'frames':len(timeline),'world_model_called':False}
