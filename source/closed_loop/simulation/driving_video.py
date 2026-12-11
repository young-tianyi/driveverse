"""Replay to a video with synchronized action keys beside the road views."""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np

from closed_loop.simulation.driving_replay import replay_episode
from closed_loop.simulation.global_base_pipeline import transcode_browser_video, writer


def action_keys(action):
    acceleration = action.get('acceleration_mps2', 0.)
    lateral = action.get('lateral_speed_mps', 0.)
    return {'accelerate': acceleration > 1e-6, 'brake': acceleration < -1e-6,
            'left': lateral > 1e-6, 'right': lateral < -1e-6}


def annotated_frame(env, receipt=None, *, label='Driving agent', camera_image=None):
    frame = np.full((720, 1600, 3), (27, 22, 18), dtype=np.uint8)
    # Preserve each view's aspect ratio; key display is outside policy images.
    frame[:360, 160:800] = cv2.resize(camera_image if camera_image is not None else env.render('front_wide'), (640, 360))
    frame[360:, 160:800] = cv2.resize(env.render('topdown'), (640, 360))
    receipt = receipt or {}
    executed = env.info().get('execution_receipt') or {}
    requested = executed.get('requested_action', {})
    applied = executed.get('applied_action', {})
    keys = action_keys(applied)
    def text(line, x, y, scale=.65, color=(226, 232, 235)):
        cv2.putText(frame, line, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)
    text(label[:42], 990, 42, .85)
    text('Executed action (key equivalents)', 990, 82)
    positions = [('W', 'Accelerate', 'accelerate', 1120, 120),
                 ('A', 'Left', 'left', 990, 220), ('S', 'Brake', 'brake', 1120, 220),
                 ('D', 'Right', 'right', 1250, 220)]
    for key, name, field, x, y in positions:
        color = (71, 131, 51) if keys[field] else (66, 54, 43)
        cv2.rectangle(frame, (x, y), (x+110, y+80), color, -1)
        cv2.rectangle(frame, (x, y), (x+110, y+80), (170, 173, 170), 1)
        text(key, x+41, y+33, .9)
        text(name, x+10, y+65, .48)
    text(f'Simulation time   {env.time_s:.2f} s', 990, 350)
    text(f'Speed             {env.ego_speed * 3.6:.2f} km/h', 990, 385)
    text(f'Lane offset       {env.ego_lateral:+.3f} m', 990, 420)
    text(f'Accel requested   {requested.get("acceleration_mps2", 0.):+.3f} m/s2', 990, 465)
    text(f'Accel applied     {applied.get("acceleration_mps2", 0.):+.3f} m/s2', 990, 500)
    text(f'Lateral command   {applied.get("lateral_speed_mps", 0.):+.3f} m/s', 990, 535)
    text(f'Lateral observed  {executed.get("observed_lateral_speed_mps", 0.):+.3f} m/s', 990, 570)
    text(f'Inference latency {receipt.get("inference_latency_s", 0.):.2f} s', 990, 615)
    text('World pauses during inference', 990, 650, .52)
    text('Route bends tracked automatically', 990, 680, .52)
    intervention=env.info().get('actor_intervention') or {}
    if intervention.get('enabled'):
        text('NPC right cut-in: '+intervention['phase'],160,25,.58,(0,230,255))
        text('NPC '+intervention['plan']['actor_id'][:12]+f"  {intervention.get('progress',0)*100:.0f}%",
             160,51,.48,(0,230,255))
    actor=env.info().get('actor_control') or {}
    if actor.get('enabled') and actor.get('multi_actor'):
        text(f"NPC composition / {len(actor['actors'])} controlled actors",160,25,.5,(0,230,255))
        for index,controlled in enumerate(actor['actors']):
            text(f"{controlled['actor_id'][:10]}  v={controlled['speed_mps']:.1f}m/s",160,51+index*22,.45,(0,230,255))
    elif actor.get('enabled'):
        text('NPC control / '+actor['difficulty']+f" / front {actor['front_distance_m']:.1f}m",160,25,.5,(0,230,255))
        command=actor.get('action') or {}
        npc_keys=action_keys(command)
        keys_text=' '.join(k for k,f in [('W','accelerate'),('S','brake'),('A','left'),('D','right')] if npc_keys[f]) or 'coast'
        text(f"NPC {keys_text}  a={command.get('acceleration_mps2',0):+.1f}  vy={command.get('lateral_speed_mps',0):+.1f}",160,51,.48,(0,230,255))
    if env.terminated:
        text('CONTACT - episode stopped', 20, 35, .8, (90, 100, 255))
    return frame


def recording_timeline(directory):
    directory = Path(directory)
    episode = json.loads((directory/'episode.json').read_text())
    trace_path = directory/'agent_trace.json'
    trace = json.loads(trace_path.read_text()) if trace_path.exists() else {}
    receipts = [r for r in trace.get('receipts', []) if r.get('status') == 'executed']
    frames = []
    # Video repeats each post-step state for the actual executed duration.
    # This mapping uses presentation time, including partial last steps.
    cursor = 0.
    for index, record in enumerate(episode['records'][1:]):
        duration = record['time_s'] - episode['records'][index]['time_s']
        action = record['action']['applied']
        receipt = receipts[index] if index < len(receipts) else {}
        frames.append({'video_time_s': cursor, 'time_s': record['time_s'],
                       'ego': record['ego'], 'action': action, 'keys': action_keys(action),
                       'requested_action': record['action']['requested'],
                       'execution_receipt': receipt.get('execution_receipt'),
                       'inference_latency_s': receipt.get('inference_latency_s')})
        cursor += max(1, round(duration * 20)) / 20
    return {'schema_version': 'driving.video_timeline.v1', 'label': trace.get('agent', 'Driving agent'),
            'fps': 20, 'duration_s': cursor, 'frames': frames}


def make_video(episode_path, output_path=None):
    episode_path = Path(episode_path)
    timeline = recording_timeline(episode_path.parent)
    if not timeline['frames']:
        raise ValueError('episode has no executed actions to visualize')
    output_path = Path(output_path) if output_path else episode_path.parent/'control_preview.mp4'
    output_path.parent.mkdir(parents=True, exist_ok=True)
    video = writer(output_path, (1600, 720), fps=20)
    if not video.isOpened():
        raise RuntimeError('could not open video writer')
    trace_path = episode_path.parent/'agent_trace.json'
    trace = json.loads(trace_path.read_text()) if trace_path.exists() else {}
    receipts = [r for r in trace.get('receipts', []) if r.get('status') == 'executed']
    index = 0
    def render(env, observation, info):
        nonlocal index
        receipt = receipts[index] if index < len(receipts) else {}
        duration = info['execution_receipt']['executed_duration_s']
        frame = annotated_frame(env, receipt, label=timeline['label'])
        for _ in range(max(1, round(duration * 20))):
            video.write(frame)
        index += 1
    try:
        _, verified = replay_episode(episode_path, on_step=render)
    finally:
        video.release()
    transcode_browser_video(output_path)
    # WebM also plays in browser builds without proprietary H.264 codecs.
    subprocess.run(['ffmpeg', '-y', '-i', str(output_path), '-an',
                    '-c:v', 'libvpx-vp9', '-deadline', 'realtime', '-cpu-used', '6',
                    '-b:v', '0', '-crf', '36', str(output_path.with_suffix('.webm'))],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    (output_path.parent/'control_timeline.json').write_text(json.dumps(timeline, ensure_ascii=False, indent=2))
    return {'video': str(output_path.resolve()), 'replay': verified}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('episode', type=Path)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    print(json.dumps(make_video(args.episode, args.out), indent=2))


if __name__ == '__main__':
    main()
