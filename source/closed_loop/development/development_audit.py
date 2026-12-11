"""Audit the executed single-camera observation and policy timeline."""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np

from closed_loop.rendering.scenario_preview import video_frames, export_scenario_video, export_geometry_videos


def read(path):return json.loads(Path(path).read_text())


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def audit(trial,*,export=False):
    trial=Path(trial).resolve();branch=trial/'simwam';run=branch/'ws_run'
    decisions=read(branch/'policy_process/policy/decisions.json')
    deployment=read(branch/'policy_process/deployment.json')
    episode=read(run/'episode.json');metrics=read(branch/'metrics.json')
    receipts=read(run/'agent_trace.json')['receipts']
    frames=[json.loads(line) for line in (run/'world_model/frame_index.jsonl').read_text().splitlines()]
    byid={r['observation_id']:r for r in frames};errors=[]
    if not metrics['numeric_replay']['verified']:errors.append('numeric replay failed')
    if not frames or not all(r['generated'] for r in frames):errors.append('not a real generated RGB run')
    if len(decisions)!=len(episode['records'])-1:errors.append('decision/execution count mismatch')
    if len(receipts)!=len(decisions):errors.append('missing action receipts')
    if len(frames)!=len(decisions)+1:errors.append('missing reset or post-action RGB, including terminal interval')
    if frames and abs(frames[-1]['time_s']-episode['final_info']['time_s'])>1e-8:errors.append('final executed state was never rendered')
    observations={r['observation_id']:r for r in map(read,sorted((run/'observations').glob('*.json')))}
    tracking=[]
    for i,d in enumerate(decisions):
        oid=d['observation_id'];f=byid.get(oid);obs=observations.get(oid)
        if f is None or obs is None:
            errors.append(f'decision {i}: missing current RGB/observation');continue
        if abs(f['time_s']-d['time_s'])>1e-8:errors.append(f'decision {i}: stale RGB time')
        path=run/f['image_path']
        if sha(path)!=f['sha256']:errors.append(f'decision {i}: changed RGB bytes')
        if obs['observation_backend']['image_sha256']!=f['sha256']:errors.append(f'decision {i}: wrong RGB input')
        decoded=cv2.imdecode(np.frombuffer(base64.b64decode(obs['image_jpeg_base64']),np.uint8),cv2.IMREAD_COLOR)
        native=cv2.imread(d['image_path'])
        if decoded is None or native is None or not np.array_equal(decoded,native):
            errors.append(f'decision {i}: native model input differs from current JPEG')
        if np.asarray(d['raw_policy_trajectory_ego_xy_m']).shape!=(20,2):errors.append(f'decision {i}: wrong trajectory shape')
        execution=d.get('execution') or {}
        if not execution.get('applied_action_verified'):errors.append(f'decision {i}: unverified applied action')
        if execution.get('time_s')!=episode['records'][i+1]['time_s']:errors.append(f'decision {i}: wrong endpoint time')
        if i>=len(receipts) or execution.get('applied_action')!=receipts[i]['execution_receipt']['applied_action']:
            errors.append(f'decision {i}: executed control differs')
        if 'actor_execution' in execution.get('environment_receipt',{}):errors.append(f'decision {i}: Actor receipt crossed policy boundary')
        tracking.append(execution.get('tracking_endpoint_error_m',0.))
        # Each next RGB request is conditioned on the action just executed.
        nextid=frames[i+1]['observation_id'] if i+1<len(frames) else None
        if nextid:
            request=read(run/'world_model'/episode['episode_id']/'generated'/nextid/'request.json')
            if request['executed_action_receipt']['applied_action']!=execution.get('applied_action'):
                errors.append(f'decision {i}: next WM request used another action')
            if abs(request['conditions'][-1]['time_s']-execution['time_s'])>1e-8:
                errors.append(f'decision {i}: next WM request used another time')
    report=dict(status='passed' if not errors else 'failed',errors=errors,
        checkpoint=deployment['checkpoint'],checkpoint_bytes=deployment['checkpoint_bytes'],
        decisions=len(decisions),world_model_calls=len(frames),elapsed_s=episode['final_info']['time_s'],
        numeric_replay=metrics['numeric_replay'],
        tracking_endpoint_error_mean_m=float(np.mean(tracking)) if tracking else None,
        tracking_endpoint_error_max_m=max(tracking,default=0.),
        visual_consistency='requires visual review; timestamp/byte checks do not certify geometry')
    path = trial/'closed_loop_audit.json'
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
    if export:
        try:
            report['videos'] = export_review(run, episode['final_info']['time_s'])
            report['video_export_status'] = 'completed'
        except Exception as error:
            report.update(video_export_status='error', video_export_error=str(error))
        path.write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
    return report


def export_review(run, end):
    branch=run.parent
    export_scenario_video(run,branch/'generated_rgb_and_ws.mp4',end_time_s=end)
    items=video_frames(run,end_time_s=end)
    first=cv2.imread(str(items[0][1][0]/items[0][1][1]['image_path']))
    temporary=branch/'front_rgb_encoding.mp4'
    writer=cv2.VideoWriter(str(temporary),cv2.VideoWriter_fourcc(*'mp4v'),30,(first.shape[1],first.shape[0]))
    try:
        for _,(folder,item,_) in items:writer.write(cv2.imread(str(folder/item['image_path'])))
    finally:writer.release()
    subprocess.run(['ffmpeg','-v','error','-y','-i',str(temporary),'-an','-c:v','libx264',
        '-preset','fast','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(branch/'front_rgb.mp4')],check=True)
    temporary.unlink()
    videos={'rgb':str(branch/'front_rgb.mp4'),'rgb_ws':str(branch/'generated_rgb_and_ws.mp4')}
    geometry=export_geometry_videos(run,branch,end_time_s=end)
    videos.update(geometry=geometry['videos']['geometry'],
        conditioning=geometry['videos']['conditioning'],geometry_comparison=geometry['videos']['comparison'])
    return videos


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trial', type=Path, required=True, help='Saved trial containing simwam/')
    parser.add_argument('--export-review-videos', action='store_true')
    args = parser.parse_args()
    report = audit(args.trial, export=args.export_review_videos)
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if report['status'] == 'passed' and report.get('video_export_status') != 'error' else 1)
