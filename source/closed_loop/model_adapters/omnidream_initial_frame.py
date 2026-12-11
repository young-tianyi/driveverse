"""Call a replaceable initial-image generator without advancing the runtime."""
from __future__ import annotations
import hashlib
import copy
import importlib
import json
from pathlib import Path
import time

import cv2


def preparation_blocks(settings):
    if not isinstance(settings,dict):
        raise ValueError('initial_frame settings must be an object')
    method=settings.get('method','reference')
    if method=='stationary_layout':
        raise ValueError('stationary_layout was withdrawn: repeated OmniDreams I2V blocks retained reference vehicles and failed layout alignment. Use a real image-edit factory instead.')
    if method not in ('reference','factory'):
        raise ValueError('initial_frame.method must be reference or factory')
    if method=='reference':return 0
    if method=='factory':
        if not isinstance(settings.get('factory'),str) or ':' not in settings['factory']:
            raise ValueError('initial_frame.factory must be module:function')
        if not isinstance(settings.get('settings',{}),dict):
            raise ValueError('initial_frame.settings must be an object')
        return 0


def prepare_factory_seed(reference,hdmap,*,request,settings,prompt,seed,folder):
    """Call a replaceable reference + layout image generator before driving.

    The factory function accepts (request, settings), writes a generated PNG
    under output_dir, and returns driving.initial_frame.result.v1. A valid
    transport result does not imply validated visual alignment.
    """
    preparation_blocks(settings)
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    started=time.perf_counter()
    for name,rgb in [('reference.png',reference),('hdmap_initial.png',hdmap)]:
        if not cv2.imwrite(str(folder/name),cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR)):
            raise RuntimeError(f'could not save initial-frame input: {name}')
    state=request['conditions'][0]
    generation={'schema_version':'driving.initial_frame.request.v1','time_s':0.,
        'episode_id':request['episode_id'],'condition_id':state['condition_id'],
        'reference_image_path':str(folder/'reference.png'),
        'reference_sha256':hashlib.sha256((folder/'reference.png').read_bytes()).hexdigest(),
        'hdmap_path':str(folder/'hdmap_initial.png'),'state_path':state['state_path'],
        'scene_path':request['scene_path'],'scene_sha256':request['scene_sha256'],
        'state':copy.deepcopy(state['state']),'camera':copy.deepcopy(request['camera']),
        'prompt':prompt,'seed':seed,'output_dir':str(folder),
        'output_shape_hw':[reference.shape[0],reference.shape[1]],
        'layout_authority':'current runtime state; do not infer NPC truth from reference pixels'}
    (folder/'request.json').write_text(json.dumps(generation,indent=2,allow_nan=False))
    module,name=settings['factory'].split(':',1)
    result=getattr(importlib.import_module(module),name)(copy.deepcopy(generation),copy.deepcopy(settings.get('settings',{})))
    if not isinstance(result,dict) or result.get('schema_version')!='driving.initial_frame.result.v1':
        raise ValueError('initial-frame factory must return driving.initial_frame.result.v1')
    if result.get('condition_id')!=generation['condition_id'] or result.get('generated') is not True:
        raise ValueError('initial-frame result must be generated for this initial condition')
    if not isinstance(result.get('backend_name'),str) or not result['backend_name']:
        raise ValueError('initial-frame result must identify backend_name')
    path=Path(result['image_path']).resolve()
    if not path.is_relative_to(folder.resolve()) or path in ((folder/'reference.png').resolve(),(folder/'hdmap_initial.png').resolve()):
        raise ValueError('initial-frame result must be a new image under output_dir')
    candidate=cv2.imread(str(path),cv2.IMREAD_UNCHANGED)
    if candidate is None or candidate.shape!=reference.shape or candidate.dtype!=reference.dtype:
        raise ValueError('initial-frame result must be uint8 RGB with exact requested dimensions')
    candidate=cv2.cvtColor(candidate,cv2.COLOR_BGR2RGB)
    from closed_loop.rendering.vehicle_visual_validation import validate_seed, write_report
    from closed_loop.rendering.actor_conditioning import is_vehicle
    alignment = None
    if any(is_vehicle(a) for a in state['state'].get('actors', [])):
        alignment = validate_seed(candidate, state['state'], reference_rgb=reference)
        write_report(folder/'vehicle_alignment.json', alignment)
        if alignment['status'] != 'passed':
            raise ValueError('generated initial frame failed vehicle count/position alignment; see vehicle_alignment.json')
    metadata={'schema_version':'omnidreams.initial_frame.v1','method':'factory',
        'factory':settings['factory'],'backend_name':result['backend_name'],
        'selected_image':{'path':str(path.relative_to(folder.resolve())),
                          'sha256':hashlib.sha256(path.read_bytes()).hexdigest()},
        'world_time_s':0.,'executed_actions':0,'condition_id':state['condition_id'],
        'state_path':state['state_path'],'scene_sha256':request['scene_sha256'],
        'latency_s':time.perf_counter()-started,
        'alignment_status':'vehicle_boxes_checked' if alignment else 'unverified_candidate',
        'vehicle_alignment':alignment,
        'driving_cache':'must be freshly initialized from selected_image'}
    (folder/'initial_frame.json').write_text(json.dumps(metadata,indent=2,allow_nan=False))
    return candidate,metadata
