"""One-shot scene VLM role: select and plan an existing NPC's maneuver."""
from __future__ import annotations
import base64
import copy
import json
import time
from pathlib import Path
import cv2
import numpy as np
from closed_loop.agents.scenario_director import (_config_value,_extract_chat_content,_json_content,
                               _post_json,_responses_payload,completion_url)
from closed_loop.director.actor_intervention import PLAN_SCHEMA,compile_plan,right_cutin_candidates
from closed_loop.rendering.nuscenes_hdmap import camera_points
from closed_loop.rendering.omnidream_hdmap import project


def build_context(env):
    candidates=right_cutin_candidates(env)
    if not candidates:raise ValueError('no moving right-side forward actor suitable for cut-in; choose another scene')
    positions,headings=env._npc_poses();forward=env.ego_heading;left=np.array([-forward[1],forward[0]])
    actors=[]
    for i,v in enumerate(env._roster):
        delta=positions[i]-env.ego_position
        if not -15<float(delta@forward)<80:continue
        actors.append({'actor_id':v['id'],'forward_m':float(delta@forward),'left_m':float(delta@left),
            'speed_mps':float(env.npc_speed[i]),'parked':v['parked'],
            'same_direction':bool(headings[i]@forward>.9),
            'length_m':v['appearance']['length_m'],'width_m':v['appearance']['width_m']})
    return {'coordinate_frames':env._coordinate_frames(),'time_s':0.,
        'ego_speed_mps':env.ego_speed,'episode_duration_s':env.config.duration_s,
        'eligible_actors':candidates,'nearby_actors':actors,
        'control_boundary':'actor-only; ego actions belong exclusively to the upstream driving agent',
        'limits':{'start_time_s':[.5,2.],'duration_s':[2.5,4.],
            'desired_speed_mps':[3.,14.],'maximum_speed_change_from_initial_mps':3.,
            'target_lateral_m':[0.], 'target':'fixed navigation center, not moving ego'}}


def request_plan(env,settings,directory):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    context=build_context(env)
    model=settings.get('model') or _config_value('ACTOR_DIRECTOR_MODEL',default='gpt-6-astra')
    base=_config_value('ACTOR_DIRECTOR_BASE_URL','DIRECTOR_BASE_URL')
    key=_config_value('ACTOR_DIRECTOR_API_KEY','DIRECTOR_API_KEY')
    api_format=_config_value('ACTOR_DIRECTOR_API_FORMAT','DIRECTOR_API_FORMAT',default='responses')
    if not base:raise ValueError('configure ACTOR_DIRECTOR_BASE_URL or DIRECTOR_BASE_URL')
    if api_format not in ('responses','chat'):raise ValueError('actor director API format must be responses or chat')
    image=cv2.imread(env.bundle['image']['path'])
    if image is None:raise ValueError('missing actor director initial image')
    image=cv2.resize(image,(960,540))
    # Stable IDs are provided alongside the image; numbered projected centers
    # help the VLM bind an eligible real car to the correct actor ID.
    if env.is_nuscenes or getattr(env,'is_waymo',False) or getattr(env,'is_pav',False):
        state=env.world_state(copy.deepcopy(env._camera_metadata['front_wide']))
        byid={a['actor_id']:a for a in state['actors']}
        for number,candidate in enumerate(context['eligible_actors'],1):
            actor=byid[candidate['actor_id']]
            point=camera_points([actor['position_xyz_m']],state)
            if point[0,2]<=.3:continue
            uv=project(point,state['camera'])[0]*[960/state['camera']['width_px'],540/state['camera']['height_px']]
            x,y=map(int,uv)
            if not 0<=x<960 or not 0<=y<540:continue
            candidate['image_label']=f'NPC {number}'
            cv2.putText(image,candidate['image_label'],(x,y-15),cv2.FONT_HERSHEY_SIMPLEX,.65,(0,255,255),2)
            cv2.circle(image,(x,y),5,(0,255,255),2)
    (directory/'context.json').write_text(json.dumps(context,indent=2)+'\n')
    cv2.imwrite(str(directory/'candidate_image.jpg'),image)
    ok,encoded=cv2.imencode('.jpg',image)
    if not ok:raise RuntimeError('could not encode actor director image')
    template={'schema_version':PLAN_SCHEMA,'primitive':'right_cutin',
        'actor_id':context['eligible_actors'][0]['actor_id'],'start_time_s':.8,'duration_s':3.,
        'target_lateral_m':0.,'desired_speed_mps':context['eligible_actors'][0]['speed_mps'],
        'reason':'Explain why the selected existing right-side car can merge into the route ahead of ego.'}
    system=(
        'You are the SCENARIO ACTOR DIRECTOR, not the ego driving agent. Plan one right-side cut-in '
        'using ONLY an existing eligible NPC in the initial image and snapshot. Never control ego, '
        'invent a vehicle, teleport, set camera motion, or output driving.action.v1. '
        'Pick a visible right-front car, preserve its initial state, and merge smoothly onto the fixed '
        'navigation route with target_lateral_m=0. Positive lateral is left. Check source and target '
        'vehicles, their sizes, gaps and relative speeds; prefer a slot behind the existing lead car. '
        'Use a mild speed adjustment only when needed to avoid a blocked slot. A local executor '
        'integrates NPC speed with bounded acceleration and geometry-based following; it interpolates '
        'lateral motion with a quintic curve and does not change ego actions. '
        'Return only the exact json template fields, respecting every provided bound. '
        'start_time_s + duration_s must fit the episode.'
    )
    content=[{'type':'text','text':settings.get('instruction','A right-side vehicle cuts into the lane ahead of ego.')
        +'\nReturn json matching this template:\n'+json.dumps(template)+'\nSnapshot:\n'+json.dumps(context)},
        {'type':'image_url','image_url':{'url':'data:image/jpeg;base64,'+base64.b64encode(encoded).decode()}}]
    messages=[{'role':'system','content':system},{'role':'user','content':content}]
    effort=settings.get('reasoning_effort','low')
    if api_format=='responses':
        payload=_responses_payload(messages,model,effort,'message_array')
        fields={k:{'type':'number'} for k in ('start_time_s','duration_s','target_lateral_m','desired_speed_mps')}
        fields.update(schema_version={'type':'string','enum':[PLAN_SCHEMA]},primitive={'type':'string','enum':['right_cutin']},
            actor_id={'type':'string','enum':[c['actor_id'] for c in context['eligible_actors']]},reason={'type':'string'})
        payload['text']['format']={'type':'json_schema','name':'npc_cutin_plan','strict':True,
            'schema':{'type':'object','additionalProperties':False,'required':list(fields),'properties':fields}}
    else:payload={'model':model,'messages':messages,'stream':False,'reasoning_effort':effort,
                  'response_format':{'type':'json_object'}}
    record={'schema_version':'actor.director_call.v1','model_requested':model,'status':'pending',
        'control_target':'non_ego_actor','context':context}
    started=time.perf_counter()
    try:
        response=_post_json(completion_url(base,_config_value('ACTOR_DIRECTOR_API_PATH'),api_format),payload,key,
            float(settings.get('timeout_s',180)),timeout_retries=2)
        record.update(response=response,model_returned=response.get('model'))
        raw=_json_content(_extract_chat_content(response,api_format))
        record['proposal']=raw
        plan=compile_plan(raw,env)
        record.update(status='accepted',plan=plan)
        (directory/'plan.json').write_text(json.dumps(plan,ensure_ascii=False,indent=2)+'\n')
        return plan
    except Exception as exc:
        record.update(status='error',error=str(exc).replace(key,'[REDACTED]') if key else str(exc))
        raise
    finally:
        record['latency_s']=time.perf_counter()-started
        (directory/'model_call.json').write_text(json.dumps(record,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
