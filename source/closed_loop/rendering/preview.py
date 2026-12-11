"""Build a preview from saved generated frames; never rerun a stochastic model."""
from __future__ import annotations
import json
from pathlib import Path
import subprocess
import cv2

from closed_loop.simulation.environment import file_hash, write_json
from closed_loop.simulation.driving_replay import replay_episode
from closed_loop.simulation.driving_video import annotated_frame, recording_timeline
from closed_loop.simulation.global_base_pipeline import writer, transcode_browser_video


def make_recorded_video(directory):
    directory=Path(directory).resolve()
    episode=json.loads((directory/'episode.json').read_text())
    indices=[json.loads(line) for line in (directory/'world_model/frame_index.jsonl').read_text().splitlines()]
    selected=[item for item in indices if item['episode_id']==episode['episode_id']]
    by_time={item['time_s']:item for item in selected}
    timeline=recording_timeline(directory)
    if not timeline['frames']:raise ValueError('no executed action to preview')
    trace_path=directory/'agent_trace.json'
    trace=json.loads(trace_path.read_text()) if trace_path.exists() else {'agent':'HTTP / manual controller','receipts':[]}
    receipts=[r for r in trace['receipts'] if r['status']=='executed']
    path=directory/'control_preview.mp4'
    video=writer(path,(1600,720),fps=20)
    if not video.isOpened():raise RuntimeError('video writer failed')
    index=0
    def render(env,observation,info):
        nonlocal index
        entry=by_time.get(env.time_s)
        if not entry:raise ValueError(f'generated frame missing at t={env.time_s}; numeric state is still recorded')
        image_path=(directory/entry['image_path']).resolve()
        if not image_path.is_relative_to(directory) or file_hash(image_path)!=entry['sha256']:
            raise ValueError('recorded generated image path/hash mismatch')
        image=cv2.imread(str(image_path))
        if image is None:raise ValueError('could not decode saved generated image')
        receipt=receipts[index] if index<len(receipts) else {}
        frame=annotated_frame(env,receipt,label=entry['backend_name'],camera_image=image)
        for _ in range(max(1,round(info['execution_receipt']['executed_duration_s']*20))):video.write(frame)
        timeline['frames'][index]['generation_latency_s']=entry['generation_latency_s']
        index+=1
    try:_,verified=replay_episode(directory/'episode.json',on_step=render)
    finally:video.release()
    transcode_browser_video(path)
    subprocess.run(['ffmpeg','-y','-i',str(path),'-an','-c:v','libvpx-vp9','-deadline','realtime',
                    '-cpu-used','6','-b:v','0','-crf','36',str(path.with_suffix('.webm'))],
                   check=True,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE)
    timeline['label']=selected[0]['backend_name']+' / '+trace['agent']
    write_json(directory/'control_timeline.json',timeline)
    result={'video':str(path),'world_model_called':False,'numeric_replay':verified}
    if any((directory/'world_model').rglob('omnidream_block.json')):
        from closed_loop.rendering.omnidream_preview import make_block_video
        result['model_blocks']=make_block_video(directory)
    return result
