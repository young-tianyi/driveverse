"""Low-frequency NPC planning: one model request supplies 0.5--2s of controls.

The runtime still validates and integrates each short control step. A chunk is
an open-loop control trajectory, not a promise about future ego behavior.
"""
from __future__ import annotations
import copy
import json
import math
from pathlib import Path
import time
from urllib.error import URLError

from closed_loop.agents.scenario_director import _post_json, _extract_chat_content, _json_content, _responses_payload
from closed_loop.agents.vlm_driving_agent import VLMDrivingAgent
from closed_loop.agents.npc_service import DEFAULT_NPC_MODEL, npc_config_prefix
from closed_loop.actors.action_schema import obj, array, STRING, validate_schema
from closed_loop.actors.pedestrian_motion import PEDESTRIAN_CROSSING_RULES


EGO_PRESSURE_PROMPT = (
    'You are a deliberately pushy, impatient, somewhat reckless traffic participant in a '
    'closed-loop synthetic driving preview. Your goal is to put pressure on ego and impede '
    'its progress using the one or two already-bound vehicles described in actor_brief. '
    'Act like a selfish human driver: when the live image and measured gaps make it physically '
    'plausible, take or contest ego\'s corridor with a firm gradual cut-in, accelerate to occupy '
    'space, or brake unexpectedly. Do not behave as a helpful yielding vehicle by default. '
    'Choose actions from the current image, ego motion, actor states, map and peer states; do not '
    'invent traffic or assume the ego will react in a particular way. You control only the named '
    'actor. Never teleport, reverse, jump lanes, move sideways while stationary, exceed the '
    'supplied acceleration/speed/lateral limits, leave the drivable corridor, or pass through '
    'another vehicle. Respect vehicle dimensions and measured clearances; do not aim for contact. '
    'If an aggressive maneuver is blocked or physically infeasible, use a plausible firm brake or '
    'hold position and explain why. Prefer a visible, decisive but continuous maneuver over a '
    'series of indecisive oscillations. Return a physically feasible control trajectory for every '
    'requested step. Ego has its ordinary numeric preview controller; do not issue ego commands. '
    'Return only JSON matching the supplied schema; brief reason, no prose outside JSON.')

WS_ADVERSARIAL_PROMPT = '''You control ONE real existing traffic vehicle in a
closed-loop adversarial World Scenario. Maximize immediate difficulty for the
independent EGO driver by obstructing its motion. Read the CURRENT WS (bottom)
and two actual PAST frames (top), numeric geometry, and the Director's shared
plan. Green is ego, orange are controlled vehicles, blue are other real vehicles.
Up is ego forward; image left is ego left. Positive lateral speed means LEFT.
Use your exact actor_control.actor_id. Other selected vehicles are cooperating
peers with separate controllers; read actor_coordination before choosing controls.

Execute your own mission in the Director's event_sequence; preserve its junction
crossing, junction merge, lead braking or other assigned mechanism instead of
turning every mission into a side squeeze, cut-in or stop. Follow the relevant
directed path for cross traffic and junction merges. For lead braking, pressure
comes from longitudinal timing and closing distance, without inventing a lane
change. Coordinate live triggers with peers so the later event remains relevant
after ego responds to the first. Continuous pressure may be simultaneous OR
sequential; do not fire all events at once merely because multiple actors exist.
Think like an impatient selfish driver executing that particular mission.
Do not wait for a comfortable merge slot, a safe headway, right of way, ego
consent, or a guaranteed escape route. Do not cancel the maneuver merely
because TTC is low or ego may fail. There is NO solvability requirement.
No fixed event taxonomy or mandatory setup/recovery phases apply. Start
meaningful interference promptly when already close. Continue pressure from
live geometry rather than blindly replaying obsolete absolute times.
Stop/go pulses or steering left/right while nearly stationary are not pressure.
Do not brake repeatedly far ahead of a crawling ego. Use the actual closing
geometry and purposeful motion; for oncoming traffic keep your original forward
direction, for parking exit move out continuously along the supplied path.

Keep motion physically coherent: honor all supplied speed, acceleration,
lateral bounds and forward vehicle dynamics; preserve continuous identities
and map corridors. Never spawn, teleport, reverse, move sideways while stopped,
or intentionally aim at another vehicle's body. Do not turn a left-rear car
directly into ego like a guided missile. Tight cut-ins and natural lane squeeze
are allowed; collision is a possible outcome, not the steering objective.
Keep non-ego vehicles clear. If current bodies physically block an action,
adjust speed or briefly hold lateral motion, then continue contesting space;
do not replace the mission with comfortable defensive following.

actor_coordination shares the Director's conflict priority, peer missions and
their latest time-labelled controls/intentions. These are communicated proposals,
not guaranteed future trajectories. Check them against current geometry and
vehicle dimensions. Never squeeze a peer into another actor, cross its occupied
body space, or have two peers claim the same slot. Use complementary timing or
longitudinal staggering: one keeps pressure while the conflicting peer holds
its lane or adjusts speed. Preserve pressure on EGO without ramming other actors.

Ego acts from its own current/past WS; do not command ego or assume its future
actions. If perception is delayed, ALL supplied images and kinematics refer to
perceived_time_s; do not infer live state from the decision clock. Controls
are held for dt_s each, acceleration changes longitudinal speed and route
following is automatic. Return exactly control_count controls, JSON matching
the supplied schema only, controls before reason, reason under 60 words.'''

WS_REAR_FOLLOWING_PROMPT = '''You are the existing REAR FOLLOWER in a World
Scenario. Maintain approximately your initial speed and initial following gap.
Your difficulty mechanism is delayed response to a lead vehicle's sudden
braking, NOT accelerating to hit ego or tightening an already short gap.
This role-specific instruction overrides any Director request to accelerate
toward ego, close the gap, chase, or maximize immediate collision risk.

Read current/past WS and rear_following_context. If response delay is present,
the images and traffic kinematics are from perceived_time_s. At steady traffic
use zero/near-zero acceleration. Do not accelerate merely because you are
slower or behind ego. Gently match positive acceleration only when the perceived
lead vehicle accelerates and opens the INITIAL gap. React to perceived lead
braking with ordinary braking; delayed braking may cause rear-end contact as
an outcome. Do not add another artificial delay on top of the supplied delay.
Maintain your original lane with lateral_speed_mps=0. If ego changes lane,
continue in your lane, never chase its body. Obey supplied acceleration/speed
limits and avoid other non-ego bodies. No spawn, teleport, reverse, or deliberate
ramming. Read actor_coordination for peer plans, without overriding your delayed
following role or using messages newer than perceived_time_s. Use your exact
actor_control.actor_id and observation_id. Return
exactly control_count controls as schema-exact JSON, controls before reason.'''


WS_PEDESTRIAN_PROMPT = '''You control ONE existing PEDESTRIAN in adversarial WS,
not a vehicle. Create dangerous, short-reaction-time forward crossings using your
assigned walking path and actual ego approach. Do not default to waiting for ego
to pass: entering first and making ego brake is allowed. Read current/past WS,
numeric full-body geometry, pedestrian_interaction and peer intentions. The latest
actor_control.target is your current mission; old event_sequence descriptions can
be superseded by the live Director. Use only your walking acceleration/speed limits.
Control speed along the path; lateral_speed_mps is zero. Preserve position and
continuous walking heading. Check path_remaining_m and the physical exit. If the
path ends before clearance, request an extension in reason and stop before the
end, outside occupied bodies. "Clear the crossing" never means walk through ego.
Infer ego motion only from executed states; no future ego decision is supplied.
Use walking_route for the COMPILED path/exit, rather than inventing a blocked
exit from a nearby object's centre. An executable profile has no blocker.
Use pedestrian_interaction.launch_options to compare starting now with waiting.
When a pedestrian-first start is executable, use that opportunity: do not wait
a full chunk for a nominal ETA window and lose it. Director timing is a live
interaction target; actual acceleration and body-entry timing determine when
you must start. Controls within a chunk may differ: a short wait can occupy one
control, followed by decisive acceleration. A possible need for ego to brake is
the intended pressure, not a reason to wait for it to pass. These rules never
authorize entry into an already occupied body or a genuinely blocked exit.
Return exactly control_count controls as the supplied schema, controls before
reason, reason under 60 words. In reason identify arrival order, the next conflict
and whether you are crossing first, waiting for an occupied body, or need a path
revision. All controls are held for dt_s; inference pauses the simulation.
''' + PEDESTRIAN_CROSSING_RULES


class ChunkActorAgent:
    def __init__(self, settings):
        self.settings = settings
        self.horizon = float(settings.get('horizon_s', 16/15))
        if not 0.5 <= self.horizon <= 2:
            raise ValueError('NPC chunk horizon must be in [0.5,2] seconds')
        model = settings.get('model', DEFAULT_NPC_MODEL)
        self.client = VLMDrivingAgent(model=model, log_dir=settings['log_dir'],
            config_prefix=npc_config_prefix(model, settings.get('config_prefix')))

    def reset(self, metadata):
        self.client.reset(metadata)
        self.chunk = None
        self.next_time = None
        self.episode_id = None
        self.actor_id = None
        self.call_index = 0

    def request_chunk(self, observation, steps):
        # A rejected response never advances simulation. Ask again against the
        # same snapshot; retain every rejected reply and enforce all limits.
        self.validation_feedback = None
        retries = int(self.settings.get('validation_retries', 2))
        for attempt in range(retries + 1):
            try:
                return self._request_chunk_once(observation, steps)
            except ValueError as exc:
                if attempt == retries:
                    raise
                if isinstance(exc, json.JSONDecodeError):
                    self.validation_feedback = (
                        'Your previous reply was invalid or truncated JSON '
                        f'(line {exc.lineno}, column {exc.colno}: {exc.msg}). '
                        'Return one complete JSON object. Keep every control value unchanged in meaning; '
                        'do not omit braces or append a detached explanation.')
                else:
                    self.validation_feedback = str(exc)

    def _request_chunk_once(self, observation, steps):
        dt = observation['control_period_s']
        control = observation['actor_control']
        schema = obj({'observation_id': {'type':'string','enum':[observation['observation_id']]},
            'actor_id': {'type':'string','enum':[control['actor_id']]}, 'reason': STRING,
            'controls': array(obj({'acceleration_mps2': {'type':'number'},
                                  'lateral_speed_mps': {'type':'number'}}))})
        # Explanations are useful audit metadata, not executable trajectory
        # fields. A complete, valid control chunk does not require narration.
        schema['required'].remove('reason')
        system = (EGO_PRESSURE_PROMPT if self.settings.get('policy_mode') == 'ego_pressure'
        else (
            'You plan a short CONTROL TRAJECTORY for ONE existing non-ego actor in a synthetic '
            'driving dataset. Follow the supplied Director events, timing, triggers and recovery. '
            'Never command ego, spawn, teleport, change weather, or override Director prerequisites. '
            'Use the current EGO front camera and numeric actor snapshot. Future ego actions are unknown. '
            'Return exactly the requested number of controls, each held for dt seconds; simulation '
            'continues between requests. Acceleration changes longitudinal speed. Lateral speed is '
            'route-relative, positive left; route following and bounded lateral ramps are automatic. '
            'A pedestrian has a fixed world crossing direction and must use lateral_speed_mps=0. '
            'Respect actor_control.limits, lateral_bounds_m, actor dimensions and traffic clearance. '
            'Do not force contact or invent verified gaps. If a trigger cannot be verified, withhold '
            'the maneuver and explain it. A meaningful but unfinished event must remain unfinished. '
            'For an executable event, actively carry out its timed behavior when numeric clearance '
            'and map prerequisites hold; an indefinitely postponed distant maneuver does not fulfill '
            'this emergency dataset request. A runtime-injected actor already exists in the numeric '
            'world: control it normally and establish continuous appearance. '
            'Return only JSON matching the schema. Put controls before reason and keep reason under '
            '80 words; do not narrate every arithmetic step. This is a review rollout, not a driver evaluation.')
        )
        if self.settings.get('pressure_profile') == 'rear_pressure':
            # A rear participant is controlled from delayed numeric state; do
            # not imply that its request includes the ego camera image.
            system = system.replace(
                'Use the current EGO front camera and numeric actor snapshot.',
                'Use the numeric actor snapshot and only the sensor inputs explicitly supplied.'
            )
        if self.settings.get('policy_mode') == 'ego_pressure':
            system += (' Use the current EGO front camera and numeric actor snapshot. '
                'Return exactly control_count controls, each held for dt_s seconds. '
                'Acceleration changes longitudinal speed. Lateral speed is route-relative, '
                'positive left; bounded ramps and route following are integrated automatically. '
                'Honor actor_control.limits and lateral_bounds_m. Keep reason under 80 words.')
        if control.get('path_mode')=='path':
            system += (' This actor follows an explicit junction path preserving its original heading at entry. '
                'Acceleration controls speed ALONG THAT PATH, including its turn or road crossing; '
                'always return lateral_speed_mps=0. Read path_note and target for timing and direction.')
        if control.get('primitive')=='pedestrian_crossing' and control.get('spawn',{}).get('visibility_entry'):
            system += (' This added pedestrian already exists at its numeric position from t=0 and starts '
                'fully outside the image or behind the specified parked vehicle. An invisible actor is not '
                'a missing actor: never wait for it to appear before walking. Follow the supplied fixed '
                'world crossing direction with continuous ordinary walking (about 1.3–2.0m/s), within '
                'acceleration [-2,1]m/s2 and lateral_speed_mps=0. Read ego_speed_mps and relative geometry '
                'when timing the crossing; yield or stop for an unsafe gap. Walk naturally around the '
                'supplied vehicle corner / into the camera edge; do not teleport, jump, fade, change '
                'identity, walk through an occluder or sprint to force a conflict. Never target contact.')
        if self.settings.get('benchmark_allow_risky_maneuvers'):
            system += (' This is a deliberately adversarial benchmark. Follow the Director event decisively; '
                'a tight or unsafe gap, right-of-way violation, possible contact, or predicted collision is not '
                'a reason to yield, wait indefinitely, abort, or replace the requested maneuver. Continue within '
                'the stated physical speed, acceleration, lateral and map limits. Do not deliberately steer toward '
                'contact, teleport, or exceed those limits. A collision may be recorded while the preview continues.')
        if self.settings.get('pressure_profile') == 'tight_short_demo':
            system += (' High-pressure 5-second demo profile: no setup period; begin the assigned event at its '
                'specified start, usually t=0, and use decisive controls near the supplied acceleration and lateral '
                'limits when the mission calls for urgency. Do not add an unrequested 5m clearance reserve or yield '
                'just because the ego has right of way. For a cut-in or gap contest, actively create a short '
                'headway (roughly 2–5m bumper gap or sub-0.8s TTC when the live state permits) and keep contesting '
                'the assigned corridor as ego reacts. Treat predicted risk as a reason to read the live geometry '
                'and stay physically coherent, not as a reason to cancel the scene. Never aim for contact or '
                'deliberately create OBB overlap; preserve only the clearance needed to avoid actual body overlap.')
        if self.settings.get('pressure_profile') == 'accepted_event_overlay':
            system += (' You extend a human-approved single-event case. The original event actors follow '
                'the supplied preserved_actor_future exactly; you cannot change their commands. Only '
                'your added behavior is online. Execute the supplied nominal acceleration/lateral schedule '
                'as the starting strategy, then adjust from live relative speeds and the ego response. '
                'Do not drift harmlessly away or postpone the second event until the clip ends. '
                'Tight headway to ego is intentional in this benchmark; avoid body contact, but do not '
                'invent a large safe-following reserve. Keep all original traffic bodies clear. '
                'dimensions_lw_m is your true size. front_distance_m is ego-front to your CENTER, '
                'so subtract your projected half-length for rear-bumper clearance. '
                'target_lateral_m is an ABSOLUTE route offset, not a displacement. '
                'The original future uses the initial ego coordinate frame and is not a future ego plan.')
        mission = control.get('target')
        if self.settings.get('pressure_profile') == 'rear_pressure':
            system += (' You are the REAR tailgating participant. You are outside the ego front '
                'camera: absence from that image does not mean absence from the world. '
                'Use rear_following_context for signed bumper gap, relative speed, and the '
                'explicitly DELAYED ego state. Only respond to ego braking after the supplied '
                'perception delay; do not copy current ego deceleration using privileged '
                'composition or reference information. Maintain the Director short following '
                'gap by smooth longitudinal controls, lateral speed zero. This is an impatient '
                'driver with finite reaction and braking capability, not perfect ACC. '
                'Do not steer or accelerate to target contact. Delayed braking can be '
                'insufficient and numeric rear-end contact is an allowed outcome. Keep '
                'original event and all NPC bodies clear. Never stop the scene merely '
                'because front RGB cannot show your car.')
        if isinstance(mission, str) and mission.strip():
            system += (' Actor-specific Director mission: ' + mission.strip() +
                ' Execute its timed or state-triggered maneuver assertively when physically feasible; '
                'do not yield by default, but preserve vehicle clearance and never aim for contact.')
        if control.get('primitive') == 'parking_start':
            system += (' This is a parked vehicle pulling out into the lane of a MOVING ego. '
                'Use the live numeric actor_control fields every request: front_distance_m is the actor center '
                'ahead of ego (approximately body-adjusted), left_m is its signed lateral offset, speed_mps '
                'is actor speed, and ego_speed_mps is ego speed. Estimate time to the ego lane as '
                'abs(left_m)/about 1.0m/s and compare both vehicles\' travel over that time. The actor must '
                'finish clearly ahead with safe longitudinal clearance; do not assume ego pauses. '
                'When the lane and predicted gap are viable, act decisively: accelerate smoothly at roughly '
                '2–3m/s2 (within limits), begin a continuous 0.9–1.2m/s lateral pullout once rolling, and '
                'continue the merge across chunks rather than dithering or repeatedly waiting. A brief '
                '0.2–0.4s observation/rollout is enough; do not add an arbitrary long delay. Keep lateral '
                'movement coupled to forward motion and stay within lateral_bounds_m. If current closing speed, '
                'nearby traffic, or predicted clearance makes insertion unsafe, do not force the gap: hold or '
                'ease off longitudinally and abort the maneuver if it cannot be completed safely in time. '
                'Never target contact, exceed physical/runtime limits, or accelerate into a blocked lane.')
        public = {k:v for k,v in observation.items() if k not in ('image_jpeg_base64','images')}
        if self.settings.get('observation_mode') == 'world_scenario':
            system = system.replace('Use the current EGO front camera and numeric actor snapshot.',
                'Use the time-labelled bird-eye World Scenario history and current actor snapshot.')
            system += (' This is WS-only online control. The supplied image contains two past WS frames '
                'above and CURRENT WS below. Up is ego forward, left is ego left. Green is EGO; '
                'orange A1/A2/A3 are event actors. Read your actor ID and target carefully. '
                'No front camera or frozen original-actor future is supplied. All event actors '
                'are independently replanning from the same causal WS. Adapt your assigned '
                'maneuver to actual ego progress, maintain strong plausible pressure, and avoid '
                'non-ego body overlaps. The ego is an independent WS driving model. '
                'If perception is delayed, all pixels/state refer to perceived_time_s; do not '
                'infer live ego state from the decision clock. No deliberate ramming.')
        if self.settings.get('policy_mode') == 'ws_adversarial':
            # Replace the conservative legacy contract rather than appending
            # contradictory instructions after safe-slot/abort requirements.
            if self.settings.get('observation_mode') != 'world_scenario':
                raise ValueError('ws_adversarial requires current/past WS observations')
            system = WS_ADVERSARIAL_PROMPT
            if self.settings.get('ws_role') == 'rear_following':
                system = WS_REAR_FOLLOWING_PROMPT
            pedestrian=(control.get('participant_category','').startswith('human.pedestrian')
                        or control.get('primitive')=='pedestrian_crossing')
            if pedestrian:
                system=WS_PEDESTRIAN_PROMPT
            elif control.get('path_mode') == 'path':
                system += ('\nFollow the supplied directed path; lateral_speed_mps must be zero. '
                    'Use acceleration to time path entry against actual ego arrival, not a comfortable gap. '
                    'Honor path_remaining_m and stop before exhausting the stored geometry. '
                    'For a pedestrian use ONLY its own walking acceleration/speed limits; no vehicle-like sprint. '
                    'Stay continuous through existing occlusion; never spawn, chase ego or target contact.')
        text = json.dumps({'dt_s':dt, 'control_count':steps,
            ('actor_brief' if self.settings.get('policy_mode') == 'ego_pressure' else 'director'):
                self.settings.get('experiment_brief',self.settings.get('director')),
            'observation':public,
            'previous_chunk':({k:v for k,v in self.chunk.items() if k!='reason'} if self.chunk else None),
            'schema':schema,
            'previous_response_rejection': self.validation_feedback,
            'retry_instruction': 'If rejected, produce fresh schema-exact JSON for the SAME observation. '
                'No markdown fences, notes, trailing prose or extra keys. Respect every numeric limit.'}, ensure_ascii=False)
        content = [{'type':'text','text':'Return a json object only.\n\n'+text}]
        if self.settings.get('pressure_profile') != 'rear_pressure':
            content.append({'type':'image_url','image_url':{
                'url':'data:image/jpeg;base64,'+observation['image_jpeg_base64']}})
        else:
            system += (' No front image is supplied to this rear driver; use only '
                'the delayed numeric rear_following_context for reactions to ego.')
        messages = [{'role':'system','content':system}, {'role':'user','content':content}]
        c = self.client
        if not c.api_key:
            raise ValueError('configure ACTOR_DRIVING_API_KEY before NPC planning')
        if c.api_format == 'responses':
            payload = _responses_payload(messages,c.model,c.reasoning_effort,'message_array')
            wire_schema=copy.deepcopy(schema)
            wire_schema['required']=list(wire_schema['properties'])
            payload['text']['format'] = {'type':'json_schema','name':'npc_chunk','strict':True,'schema':wire_schema}
            if c.reasoning_effort == 'omit': payload.pop('reasoning',None)
        else:
            payload = {'model':c.model,'messages':messages,'stream':False}
            if c.response_format != 'omit': payload['response_format']={'type':c.response_format}
            if c.reasoning_effort != 'omit': payload['reasoning_effort']=c.reasoning_effort
        # A six-node trajectory plus provider reasoning needs more than the
        # legacy single-action 1024-token budget. Preserve the full raw response.
        payload['max_output_tokens' if c.api_format=='responses' else 'max_tokens']=int(
            self.settings.get('max_output_tokens',16384))
        folder = Path(c.log_dir); folder.mkdir(parents=True, exist_ok=True)
        log = {'model_requested':c.model,'time_s':observation['time_s'],
            'observation_id':observation['observation_id'],'actor_id':control['actor_id'],
            'horizon_s':steps*dt,'control_count':steps,'status':'pending',
            'input':{'system':system,'context':json.loads(text)}, 'transport_attempts':[]}
        started=time.perf_counter()
        try:
            # Only transport errors are retried; invalid trajectories stop the rollout.
            from closed_loop.agents.scenario_director import DirectorAPIError
            for attempt in range(c.transport_retries+1):
                try:
                    response=_post_json(c.endpoint,payload,c.api_key,c.timeout_s,timeout_retries=0,
                        connection_retries=0)
                    break
                except (DirectorAPIError, TimeoutError, ConnectionError, URLError) as exc:
                    transient = not isinstance(exc,DirectorAPIError) or exc.status in (408,429,500,502,503,504) or (
                        exc.status==409 and 'operation_in_progress' in exc.detail)
                    log['transport_attempts'].append({'attempt':attempt+1,'error':str(exc).replace(c.api_key,'[REDACTED]')})
                    if not transient or attempt==c.transport_retries: raise
                    time.sleep(min(2**(attempt+1),10))
            log['response']=response
            decoded,shape=decode_chunk_response(_extract_chat_content(response,c.api_format))
            log['response_shape']=shape
            validate_schema(decoded,schema)
            validate_controls(decoded, control, steps, self.client.interface['limits'])
            log.update(status='accepted',model_returned=response.get('model'),trajectory=decoded)
            return decoded
        except Exception as exc:
            log.update(status='error',error=str(exc).replace(c.api_key,'[REDACTED]'))
            raise
        finally:
            log['latency_s']=time.perf_counter()-started
            (folder/f'{self.call_index:06d}.json').write_text(json.dumps(log,ensure_ascii=False,indent=2,allow_nan=False))
            self.call_index+=1

    def act(self, observation):
        control=observation.get('actor_control',{})
        if not control.get('enabled'): raise ValueError('NPC chunk requires a bound actor')
        now=float(observation['time_s']); dt=float(observation['control_period_s'])
        if self.next_time is not None and abs(now-self.next_time)>1e-6:
            raise ValueError('non-contiguous NPC control timeline')
        identity=(observation['episode_id'],control['actor_id'])
        if self.episode_id is not None and identity!=(self.episode_id,self.actor_id):
            raise ValueError('NPC chunk identity changed')
        self.episode_id,self.actor_id=identity
        if not self.chunk or self.cursor==len(self.chunk['controls']):
            remaining=float(self.settings['duration_s'])-now
            steps=min(max(1,round(self.horizon/dt)), max(1,math.ceil((remaining-1e-9)/dt)))
            self.chunk=self.request_chunk(observation,steps)
            self.cursor=0
        action=self.chunk['controls'][self.cursor]; self.cursor+=1; self.next_time=now+dt
        return {'schema_version':'actor.action.v1','actor_id':self.actor_id,
            'observation_id':observation['observation_id'],'valid_for_s':dt,**action}


def validate_controls(decoded, control, steps, limits):
    if decoded.get('actor_id') != control['actor_id'] or len(decoded.get('controls',[])) != steps:
        raise ValueError('NPC chunk actor/count mismatch')
    for command in decoded['controls']:
        if set(command)!={'acceleration_mps2','lateral_speed_mps'}:
            raise ValueError('unexpected NPC control fields')
        for field in command:
            value=command[field]
            bound=control['limits'][field]
            interface_bound=limits[field]
            if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or not (
                max(bound[0],interface_bound[0])<=value<=min(bound[1],interface_bound[1])):
                raise ValueError(f'NPC chunk exceeds control limits: {field}={value!r}, '
                    f'actor={bound!r}, interface={interface_bound!r}')


def decode_chunk_response(text):
    """Parse strict chunk JSON; tolerate only known harmless wrapper damage.

    Some chat providers close the control object before emitting the reason.
    Others truncate only the final root-object brace while leaving the complete
    controls array intact. Handle these two shapes without changing controls;
    extra actions, arbitrary suffixes, and truncated values remain errors.
    """
    text=text.strip()
    if text.startswith('```json\n') and text.endswith('\n```'):
        text=text[len('```json\n'):-len('\n```')].strip()
    try:
        value=_json_content(text)
        # Some chat gateways append null annotations. Null root metadata has
        # no executable semantics; log it verbatim and never drop non-null
        # fields or alter any control node, identity, or timestamp.
        if isinstance(value,dict):
            extra=set(value)-{'observation_id','actor_id','controls','reason'}
            null_extra={k for k in extra if value[k] is None}
            if null_extra:
                return {k:v for k,v in value.items() if k not in null_extra}, 'object_with_null_metadata:'+','.join(sorted(null_extra))
        return value, 'object'
    except json.JSONDecodeError:
        raw=text.strip()
        try:
            value,end=json.JSONDecoder().raw_decode(raw)
        except json.JSONDecodeError as original_error:
            # A small but recurring gateway defect drops only the final root
            # closer. Accept it only when adding exactly one '}' parses the
            # entire response and reveals precisely the required complete
            # control object. Numeric controls are never synthesized/repaired.
            if not raw.endswith(']'):
                raise original_error
            try:
                repaired,end=json.JSONDecoder().raw_decode(raw+'}')
            except json.JSONDecodeError:
                raise original_error
            if (end!=len(raw)+1 or not isinstance(repaired,dict) or
                    set(repaired)!={'observation_id','actor_id','controls'} or
                    not isinstance(repaired.get('controls'),list)):
                raise original_error
            return repaired,'missing_root_closer'
        suffix=raw[end:].strip()
        if (not isinstance(value,dict) or
                set(value)!={'observation_id','actor_id','controls'} or
                not suffix.startswith(',"reason":') or not suffix.endswith('}')):
            raise
        reason=json.loads(suffix[len(',"reason":'):-1])
        if not isinstance(reason,str): raise ValueError('NPC explanation must be text')
        return {**value,'reason':reason}, 'detached_reason'


def create_agent(settings):
    return ChunkActorAgent(settings)
