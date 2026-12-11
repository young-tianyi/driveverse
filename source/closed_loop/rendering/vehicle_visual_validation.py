"""Local vehicle detection and geometry matching; never calls a policy/VLM API.

Reports are review signals, not a guarantee of video fidelity. False negatives,
small objects, occlusion by buildings, and appearance identity remain limitations.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import threading

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from closed_loop.rendering.actor_conditioning import eligible_actors, is_vehicle, projection, annotate_roster

_DETECTOR = None
_LOCK = threading.RLock()


def write_report(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    temporary.replace(path)


def detect_vehicles(rgb):
    """Use cached COCO SSDLite weights on CPU; no implicit network download."""
    global _DETECTOR
    import torch
    from torchvision.models.detection import (SSDLite320_MobileNet_V3_Large_Weights,
                                              ssdlite320_mobilenet_v3_large)
    weights = SSDLite320_MobileNet_V3_Large_Weights.DEFAULT
    checkpoint = Path(torch.hub.get_dir())/'checkpoints'/weights.url.rsplit('/', 1)[1]
    if not checkpoint.is_file():
        raise RuntimeError('local vehicle detector weights missing: '+str(checkpoint))
    with _LOCK:
        if _DETECTOR is None:
            torch.set_num_threads(min(4, torch.get_num_threads()))
            model = ssdlite320_mobilenet_v3_large(weights=None, weights_backbone=None)
            model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True))
            _DETECTOR = model.eval()
        # The native detector is only 320px wide. Overlapping crops preserve
        # small distant cars that would disappear when resizing a 1920px view.
        height, width = rgb.shape[:2]
        crops = [(0, 0, width, height)]
        if max(height, width) > 640:
            xs = sorted(set([*range(0, max(1, width-640), 480), max(0, width-640)]))
            ys = sorted(set([*range(0, max(1, height-640), 480), max(0, height-640)]))
            crops.extend((x, y, min(width,x+640), min(height,y+640)) for y in ys for x in xs)
        detections = []
        for x1,y1,x2,y2 in crops:
            image = torch.from_numpy(np.ascontiguousarray(rgb[y1:y2,x1:x2])).permute(2, 0, 1).float()/255.
            with torch.inference_mode():
                result = _DETECTOR([image])[0]
            for box, score, label in zip(result['boxes'], result['scores'], result['labels']):
                if int(label) not in {3,6,8} or float(score) < .45:
                    continue
                box = box + torch.tensor([x1,y1,x1,y1])
                detections.append({'bbox_xyxy_px':box.tolist(), 'score':float(score), 'coco_label':int(label)})
        if not detections:
            return []
        from torchvision.ops import nms
        keep = nms(torch.tensor([d['bbox_xyxy_px'] for d in detections]),
                   torch.tensor([d['score'] for d in detections]), .45)
        return [detections[int(i)] for i in keep]


def iou(a, b):
    a, b = np.asarray(a), np.asarray(b)
    overlap = np.maximum(0., np.minimum(a[2:], b[2:])-np.maximum(a[:2], b[:2]))
    inter = float(np.prod(overlap))
    return inter/max(1., float(np.prod(a[2:]-a[:2])+np.prod(b[2:]-b[:2])-inter))


def match_vehicles(detections, expected):
    """One detection per projected actor, with overlap/size/center gates."""
    cost = np.full((len(detections), len(expected)), 1e6)
    for i, detection in enumerate(detections):
        a = np.asarray(detection['bbox_xyxy_px'])
        for j, actor in enumerate(expected):
            b = np.asarray(actor['bbox_xyxy_px'])
            size = np.maximum(1., b[2:]-b[:2])
            ratio = float(np.prod(a[2:]-a[:2])/np.prod(size))
            center = float(np.linalg.norm(((a[:2]+a[2:]-b[:2]-b[2:])/2)/size))
            overlap = iou(a, b)
            if .12 <= ratio <= 8. and (overlap >= .12 or center < .45):
                cost[i, j] = 1-overlap + .1*center
    rows, columns = linear_sum_assignment(cost)
    matches = [{'detection_index': int(i), 'actor_id': expected[j]['actor_id'],
                'iou': iou(detections[i]['bbox_xyxy_px'], expected[j]['bbox_xyxy_px'])}
               for i, j in zip(rows, columns) if cost[i, j] < 1e5]
    used = {m['detection_index'] for m in matches}
    return matches, [i for i in range(len(detections)) if i not in used]


def expected_vehicles(state):
    result = []
    for actor in eligible_actors(state):
        if not is_vehicle(actor):
            continue
        box = projection(actor, state)
        if box['bbox_xyxy_px'] is None:
            continue
        # An OBB can project through another vehicle. Do not count a fully
        # hidden expected actor as a missing detection or an early appearance.
        from closed_loop.rendering.actor_conditioning import visibility
        normalized = {**actor, 'dimensions_lwh_m':actor.get('dimensions_lwh_m', actor.get('dimensions_m'))}
        view = {**state, 'actors':[{**a, 'dimensions_lwh_m':a.get('dimensions_lwh_m', a.get('dimensions_m'))}
                                  for a in eligible_actors(state)]}
        if visibility(normalized, view, allow_synthetic_occluders=True)['status'] == 'occluded':
            continue
        x1, y1, x2, y2 = box['bbox_xyxy_px']
        if x2-x1 < 12 or y2-y1 < 8:
            continue
        result.append({'actor_id': actor['actor_id'], **box,
                       'origin':actor.get('origin'), 'director_participant':actor.get('director_participant', False)})
    return result


def check_frame(rgb, state, *, detector=detect_vehicles):
    detections = detector(rgb)
    expected = expected_vehicles(state)
    matched, extra = match_vehicles(detections, expected)
    return {'expected':expected, 'detections':detections, 'matches':matched,
            'unmatched_detection_indices':extra,
            'missing_actor_ids':sorted({a['actor_id'] for a in expected}-{m['actor_id'] for m in matched})}


def confirm_source_visibility(state, rgb, *, detector=detect_vehicles):
    """Only match source cars; missing detections mean uncertain, not absent."""
    sources = [a for a in state['actors'] if a.get('origin') != 'synthetic' and is_vehicle(a)]
    expected = []
    for actor in sources:
        box = projection(actor, state)
        if box['bbox_xyxy_px'] is not None and actor['initial_visibility']['status'] != 'occluded':
            expected.append({'actor_id':actor['actor_id'], **box})
    detections = detector(rgb)
    matches, extra = match_vehicles(detections, expected)
    matched = {m['actor_id'] for m in matches}
    for actor in sources:
        # Preserve explicit, reviewed source visibility if supplied by a base.
        if actor['initial_visibility'].get('rgb_confirmed') is not None:
            continue
        confirmed = actor['actor_id'] in matched
        actor['initial_visibility'].setdefault('geometry_status', actor['initial_visibility']['status'])
        actor['initial_visibility'].update(rgb_confirmed=True if confirmed else None,
            status='confirmed_visible' if confirmed else 'not_confirmed_in_rgb',
            evidence='local_vehicle_detection_matched_to_calibrated_source_box')
        actor['conditioning_eligible'] = confirmed or actor['director_participant']
        if not actor['director_participant']:
            actor['conditioning_reason'] = 'source_vehicle_matched_in_initial_rgb' if confirmed else 'source_vehicle_visibility_unconfirmed'
    state['actor_conditioning']['eligible_actor_ids'] = [a['actor_id'] for a in state['actors'] if a['conditioning_eligible']]
    state['actor_conditioning']['source_vehicle_visibility'] = {
        'method':'local_detection_and_3d_projection_match', 'matches':matches,
        'unmatched_detections':[detections[i] for i in extra],
        'unconfirmed_source_actor_ids':[a['actor_id'] for a in sources
                                         if a['initial_visibility'].get('rgb_confirmed') is not True],
        'missing_detection_means':'uncertain, not evidence of absence'}
    return state


def validate_seed(rgb, state, *, detector=detect_vehicles, reference_rgb=None):
    report = check_frame(rgb, state, detector=detector)
    # An image edit may preserve cars in the reference that could not be
    # associated with the source roster. Keep this residual explicit; only
    # exact, nonempty, unchanged uint8 crops can establish preservation.
    preserved = []
    if (reference_rgb is not None and rgb.dtype == np.uint8
            and reference_rgb.dtype == np.uint8 and rgb.shape == reference_rgb.shape):
        height, width = rgb.shape[:2]
        for index in report['unmatched_detection_indices']:
            box = np.asarray(report['detections'][index]['bbox_xyxy_px'], dtype=float)
            if box.shape != (4,) or not np.all(np.isfinite(box)):
                continue
            x1, y1 = np.floor(box[:2]).astype(int)
            x2, y2 = np.ceil(box[2:]).astype(int)
            x1, x2 = max(0, x1), min(width, x2)
            y1, y2 = max(0, y1), min(height, y2)
            if x2 > x1 and y2 > y1 and np.array_equal(
                    rgb[y1:y2, x1:x2], reference_rgb[y1:y2, x1:x2]):
                preserved.append({'detection_index':index,
                    'bbox_xyxy_px':[int(v) for v in (x1, y1, x2, y2)],
                    'reason':'reference pixels unchanged; source actor association unknown'})
    preserved_ids = {item['detection_index'] for item in preserved}
    unexplained = [i for i in report['unmatched_detection_indices'] if i not in preserved_ids]
    report['preserved_reference_detections'] = preserved
    report['unexplained_detection_indices'] = unexplained
    from closed_loop.rendering.actor_conditioning import visibility
    required = {a['actor_id'] for a in eligible_actors(state) if is_vehicle(a)
                and a.get('origin') == 'synthetic'
                and visibility({**a, 'dimensions_lwh_m':a.get('dimensions_lwh_m',a.get('dimensions_m'))},
                    {**state, 'actors':[{**b, 'dimensions_lwh_m':b.get('dimensions_lwh_m',b.get('dimensions_m'))}
                                       for b in eligible_actors(state)]},
                    allow_synthetic_occluders=True)['status'] == 'geometrically_visible'}
    missing = required-{m['actor_id'] for m in report['matches']}
    missing_all = set(report['missing_actor_ids']) | missing
    report.update(status='passed' if not missing_all and not unexplained else 'invalid_pending_review',
                  missing_required_synthetic_actor_ids=sorted(missing),
                  missing_required_actor_ids=sorted(missing_all),
                  scope='vehicle count and calibrated 2D box alignment; appearance identity unverified')
    return report


def audit_frames(frames, *, detector=detect_vehicles):
    """Check ordered RGB/state pairs, including t=0 and all generated frames."""
    checked, issues = [], []
    previous, before_previous = None, None
    history = {}
    for frame in frames:
        if previous is not None and float(frame['time_s']) <= previous['time_s']:
            raise ValueError('vehicle audit requires strictly increasing frame timestamps')
        current = check_frame(frame['rgb'], frame['state'], detector=detector)
        stamp = float(frame['time_s'])
        current['time_s'] = stamp
        extra = current['unmatched_detection_indices']
        if previous is not None:
            for index in extra:
                box = current['detections'][index]['bbox_xyxy_px']
                if any(iou(box, previous['detections'][i]['bbox_xyxy_px']) > .15
                       for i in previous['unmatched_detection_indices']):
                    issues.append({'type':'unexpected_vehicle', 'time_s':stamp, 'bbox_xyxy_px':box})
        matched = {m['actor_id'] for m in current['matches']}
        if previous is None:
            for actor in current['expected']:
                if actor.get('origin') == 'synthetic' and actor['actor_id'] not in matched:
                    issues.append({'type':'initial_vehicle_missing', 'actor_id':actor['actor_id'], 'time_s':stamp})
        for actor in current['expected']:
            aid = actor['actor_id']
            history.setdefault(aid, []).append(aid in matched)
            if (len(history[aid]) >= 3 and history[aid][-3:] == [False, False, True]
                    and previous is not None and before_previous is not None
                    and aid in {a['actor_id'] for a in previous['expected']}
                    and aid in {a['actor_id'] for a in before_previous['expected']}):
                issues.append({'type':'late_or_sudden_appearance', 'actor_id':aid, 'time_s':stamp})
            if (len(history[aid]) >= 3 and history[aid][-3:] == [False]*3
                    and (len(history[aid]) == 3 or history[aid][-4])):
                issues.append({'type':'missing_expected_vehicle', 'actor_id':aid, 'time_s':stamp})
        checked.append(current)
        before_previous, previous = previous, current
    if not checked:
        raise ValueError('no frames to validate')
    return {'schema_version':'driving.vehicle_visual_validation.v1',
            'status':'invalid_pending_review' if issues else 'passed',
            'detector':'torchvision.ssdlite320_mobilenet_v3_large.coco; overlapping 640px crops; score >= 0.45',
            'frames_checked':len(checked), 'issues':issues, 'frames':checked,
            'scope':'local detection versus admitted actor projections; no driving-policy evaluation',
            'limitations':['small/occluded vehicles may be missed', 'detector errors require human review',
                           'box matching does not certify appearance identity or scene geometry']}


def audit_episode(episode, output=None, *, detector=detect_vehicles):
    episode = Path(episode).resolve()
    numeric = json.loads((episode/'run/episode.json').read_text())
    blocks = {}
    block_indices = []
    for file in (episode/'run/world_model').glob('*/generated/*/omnidream_block.json'):
        block = json.loads(file.read_text())
        if block['episode_id'] != numeric['episode_id']:
            continue
        block_indices.append(block['block_index'])
        for frame in block['frames']:
            blocks[round(float(frame['time_s']), 8)] = (file.parent, frame)
    if not blocks:
        raise ValueError('no saved OmniDreams frames for vehicle validation')
    if sorted(block_indices) != list(range(len(block_indices))) or min(blocks) != 0.:
        raise ValueError('vehicle validation requires all consecutive blocks starting at t=0')
    duration = float(numeric['final_info']['time_s'])
    if abs(max(blocks)-duration) > 1e-6:
        raise ValueError('vehicle validation must cover the complete executed video')
    if any(abs(t-i/30) > 1e-6 for i,t in enumerate(sorted(blocks))):
        raise ValueError('vehicle validation requires every saved 30Hz video frame')
    config = json.loads((episode/'config.json').read_text())
    initial = json.loads((episode/'initial_scene/state.json').read_text())
    plan = json.loads((episode/'03_director_plan.json').read_text())
    annotate_roster(initial, [a['actor_id'] for a in plan.get('actor_instructions', [])])
    if initial.get('camera', {}).get('intrinsics'):
        pixels = cv2.imread(str(episode/'initial_rgb.jpg'))
        if pixels is None: raise ValueError('could not read source RGB for audit visibility')
        confirm_source_visibility(initial, cv2.cvtColor(pixels, cv2.COLOR_BGR2RGB), detector=detector)
    policy = {a['actor_id']: {k:a[k] for k in ('origin', 'conditioning_eligible', 'director_participant')}
              for a in initial['actors']}
    assets = []
    def frames():
        for stamp, (folder, item) in sorted(blocks.items()):
            image_path, state_path = folder/item['image_path'], Path(item['state_path'])
            rgb = cv2.imread(str(image_path))
            if rgb is None:
                raise ValueError('missing model frame: '+str(image_path))
            state = json.loads(state_path.read_text())
            if abs(float(state['time_s'])-stamp) > 1e-6:
                raise ValueError('generated frame/state timestamp mismatch')
            if state.get('actor_conditioning',{}).get('schema_version')!='driving.actor_conditioning.v2':
                for actor in state['actors']:
                    actor.update(policy.get(actor['actor_id'], {'conditioning_eligible':False}))
            assets.append({'time_s':stamp, 'image_path':str(image_path),
                'image_sha256':hashlib.sha256(image_path.read_bytes()).hexdigest(),
                'state_path':str(state_path), 'state_sha256':hashlib.sha256(state_path.read_bytes()).hexdigest()})
            yield {'time_s':stamp, 'rgb':cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB), 'state':state}
    report = audit_frames(frames(), detector=detector)
    from closed_loop.rendering.actor_conditioning import validate_reference_seed
    try:
        validate_reference_seed(initial, config['world_model']['settings'].get('initial_frame', {}))
    except ValueError as exc:
        report['issues'].insert(0, {'type':'initial_seed_state_conflict', 'reason':str(exc)})
        report['status'] = 'invalid_pending_review'
    report.update(episode=str(episode), inputs=assets,
        validation_code_sha256={name:hashlib.sha256((Path(__file__).parent/name).read_bytes()).hexdigest()
                                for name in ('vehicle_visual_validation.py','actor_conditioning.py')},
        config_sha256=hashlib.sha256((episode/'config.json').read_bytes()).hexdigest(),
        initial_state_sha256=hashlib.sha256((episode/'initial_scene/state.json').read_bytes()).hexdigest(),
        proposed_conditioning=initial['actor_conditioning'],
        front_video_sha256=(hashlib.sha256((episode/'front.mp4').read_bytes()).hexdigest()
                            if (episode/'front.mp4').is_file() else None),
        director_plan_sha256=hashlib.sha256((episode/'03_director_plan.json').read_bytes()).hexdigest())
    if output is not None:
        write_report(output, report)
    return report


def review_block_reason(folder):
    """New packages cannot be admitted when checks failed or were not run."""
    folder = Path(folder)
    binding_path = folder/'binding_manifest.json'
    try:
        binding = json.loads(binding_path.read_text()) if binding_path.is_file() else {}
    except (OSError, ValueError):
        return 'Participant binding manifest could not be read; manual review required'
    if not binding.get('visual_validation_required'):
        return None
    report_path = folder/'vehicle_visual_validation.json'
    if not report_path.is_file():
        return 'Vehicle count/position visual validation has not been completed'
    try:
        report = json.loads(report_path.read_text())
    except (OSError, ValueError):
        return 'Visual validation report could not be read; re-validation required'
    if report.get('status') != 'passed':
        return 'Vehicle visual validation failed; sample marked for review'
    for name, key in [('config.json','config_sha256'), ('initial_scene/state.json','initial_state_sha256'),
                      ('front.mp4','front_video_sha256'), ('03_director_plan.json','director_plan_sha256')]:
        if not (folder/name).is_file() or hashlib.sha256((folder/name).read_bytes()).hexdigest() != report.get(key):
            return 'Scenario config or initial state changed after visual validation; re-validation required'
    return None
