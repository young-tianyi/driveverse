"""Image-preserving VLM driving plugin using the project's private API config.

Only DRIVING_* overrides affect this role; endpoint/key may inherit Director
connection settings, but Director prompts and scenario generation are not run.
"""
from __future__ import annotations

import copy
import json
import math
import re
import time
from pathlib import Path
from urllib.error import URLError
from urllib.parse import urlsplit

from closed_loop.agents.driving_contract import ACTION_SCHEMA, INTERFACE_SCHEMA, normalize_agent_action
from closed_loop.agents.scenario_director import (_config_value, _extract_chat_content, _json_content,
                               _post_json, _responses_payload, completion_url, DirectorAPIError)


SYSTEM_PROMPT = """You are the driving policy of a closed-loop simulated vehicle.
Use the CURRENT camera images, ego state and navigation to choose ONE action.
Drive forward smoothly with ordinary traffic, avoid visible vehicles, and keep
near navigation.preferred_lateral_offset_m unless a visible obstacle calls for
an adjacent clear position. Aim for roughly 7 m/s when the visible road is clear.
World coordinates are meters; navigation is ego x-forward/y-left.
Road bends are followed automatically. You control acceleration_mps2 and
lane-relative lateral_speed_mps, NOT a steering angle. Positive lateral speed
moves left, negative moves right, zero holds offset. Negative acceleration
brakes, zero coasts. Do not treat lateral displacement as lateral velocity.
Inference pauses simulation; your action will be held for control_period_s.
Read interface limits. Return only a JSON object with action and reason.
action must contain schema_version=driving.action.v1, exact observation_id,
acceleration_mps2, lateral_speed_mps, and valid_for_s=control_period_s.
reason is a short explanation of visible evidence. Do not invent NPC ground
truth or future frames. No tools, code, markdown, or extra action fields."""


def _decode_action_response(content):
    """Parse contracted JSON with recovery for two exact wrapper defects.

    RightAPI sometimes appends one extra root brace or repeats valid_for_s just
    outside the complete action wrapper. Other suffixes remain errors; action
    fields still pass the normal strict validation below.
    """
    try:
        return _json_content(content), None
    except json.JSONDecodeError:
        text = content.strip() if isinstance(content, str) else content
        if isinstance(text, str) and text.startswith('```'):
            text = text.split('\n', 1)[1] if '\n' in text else text
            if text.endswith('```'):
                text = text[:-3].strip()
        if not isinstance(text, str):
            raise
        value, end = json.JSONDecoder().raw_decode(text)
        suffix = text[end:].strip()
        if not isinstance(value, dict):
            raise json.JSONDecodeError('unexpected content after driving action', text, end)
        wrapped = set(value) == {'action', 'reason'} and isinstance(value.get('action'), dict)
        root_action = ('schema_version' in value and 'observation_id' in value and
                       {'acceleration_mps2', 'lateral_speed_mps', 'valid_for_s'} <= set(value))
        duplicate_outer = re.fullmatch(
            r',\s*"valid_for_s"\s*:\s*-?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?\s*}',
            suffix)
        if wrapped and duplicate_outer:
            duplicate = json.loads('{' + suffix[1:])
            original = value['action'].get('valid_for_s')
            if (isinstance(original, (int, float)) and not isinstance(original, bool) and
                    math.isclose(float(duplicate['valid_for_s']), float(original), rel_tol=0., abs_tol=1e-9)):
                return value, 'duplicate_outer_valid_for_s'
        if suffix != '}':
            raise json.JSONDecodeError('unexpected content after driving action', text, end)
        if not (wrapped or root_action):
            raise json.JSONDecodeError('extra brace after a non-action object', text, end)
        return value, 'single_duplicate_root_brace'


class VLMDrivingAgent:
    system_prompt = SYSTEM_PROMPT
    def __init__(self, *, model=None, log_dir=None, config_prefix='DRIVING'):
        self.config_prefix = config_prefix
        own_base = _config_value(config_prefix+'_BASE_URL')
        def setting(name,*fallback,default=None):
            fields=[config_prefix+'_'+name]
            if config_prefix!='DRIVING' and not own_base:
                fields.append('DRIVING_'+name)
            return _config_value(*fields,*fallback,default=default)
        self.model = model or setting('MODEL', default='gpt-6-astra')
        self.base_url = setting('BASE_URL', 'DIRECTOR_BASE_URL')
        # A deliberately blank role key must stay blank. Never forward an old
        # provider's credentials to a newly configured host.
        self.api_key = _config_value(config_prefix+'_API_KEY', allow_empty=True)
        if self.api_key is None and self.base_url:
            inherited = (['DRIVING'] if config_prefix != 'DRIVING' else []) + ['DIRECTOR']
            for prefix in inherited:
                base = _config_value(prefix+'_BASE_URL')
                if base and urlsplit(base)[:2] == urlsplit(self.base_url)[:2]:
                    self.api_key = _config_value(prefix+'_API_KEY', allow_empty=True)
                    if self.api_key is not None:
                        break
        self.api_format = setting('API_FORMAT', 'DIRECTOR_API_FORMAT', default='responses')
        self.api_path = setting('API_PATH')
        self.reasoning_effort = setting('REASONING_EFFORT', default='low')
        self.response_format = setting('RESPONSE_FORMAT', default='json_object')
        if self.response_format not in {'json_object', 'omit'}:
            raise ValueError(config_prefix+'_RESPONSE_FORMAT must be json_object or omit')
        token_limit = setting('MAX_OUTPUT_TOKENS')
        self.max_output_tokens = int(token_limit) if token_limit else None
        if self.max_output_tokens is not None and self.max_output_tokens <= 0:
            raise ValueError(config_prefix+'_MAX_OUTPUT_TOKENS must be positive')
        self.timeout_s = float(setting('TIMEOUT_S', default='120'))
        self.transport_retries = int(setting('TRANSPORT_RETRIES', default='3'))
        if not 0 <= self.transport_retries <= 10:
            raise ValueError('DRIVING_TRANSPORT_RETRIES must be between 0 and 10')
        configured_dir = log_dir or setting('LOG_DIR', default='output/vlm_driving/model_calls')
        self.log_dir = Path(configured_dir)
        if not self.base_url:
            raise ValueError('configure DRIVING_BASE_URL or the existing DIRECTOR_BASE_URL')
        if self.api_format not in ('responses', 'chat'):
            raise ValueError('DRIVING_API_FORMAT must be responses or chat')
        self.endpoint = completion_url(self.base_url, self.api_path, self.api_format)

    def reset(self, metadata):
        if metadata.get('schema_version') != INTERFACE_SCHEMA:
            raise ValueError('unsupported driving interface')
        self.interface = copy.deepcopy(metadata)
        self.history = []
        self.call_index = 0
        self.log_dir.mkdir(parents=True, exist_ok=True)

    def act(self, observation):
        if not self.api_key:
            raise ValueError('fill '+self.config_prefix+'_API_KEY in the environment before calling this agent')
        public = {k: v for k, v in observation.items()
                  if k not in ('image_jpeg_base64', 'images')}
        template={'action':{'schema_version':ACTION_SCHEMA,'observation_id':observation['observation_id'],
            'acceleration_mps2':0.0,'lateral_speed_mps':0.0,'valid_for_s':observation['control_period_s']},
            'reason':'Explain the current visual evidence.'}
        content = [{'type': 'text', 'text': self.system_prompt+'\nReturn this exact json shape with your chosen acceleration and lateral speed:\n'
                   +json.dumps(template)+'\nCURRENT OBSERVATION:\n' + json.dumps({
            'observation': public, 'recent_decisions': self.history[-4:]}, ensure_ascii=False)}]
        images = observation.get('images', {})
        if observation.get('image_jpeg_base64'):
            images = {observation['image_view']: {
                'encoding': 'jpeg_base64', 'data': observation['image_jpeg_base64']}}
        if not images:
            raise ValueError('VLM driving requires camera images; do not use --no-image')
        for view, encoded in images.items():
            if encoded.get('encoding') != 'jpeg_base64':
                raise ValueError('expected jpeg_base64 camera encoding')
            content.extend([{'type': 'text', 'text': f'CURRENT camera: {view}'},
                            {'type': 'image_url', 'image_url': {
                                'url': 'data:image/jpeg;base64,' + encoded['data']}}])
        instructions = self.system_prompt + '\nInterface:\n' + json.dumps(self.interface, ensure_ascii=False)
        messages = [{'role': 'system', 'content': instructions},
                    {'role': 'user', 'content': content}]
        if self.api_format == 'responses':
            # Never downgrade to string input: doing so silently drops images.
            payload = _responses_payload(messages, self.model, self.reasoning_effort, 'message_array')
            payload['text']['format']={'type':'json_schema','name':'driving_decision','strict':True,
                'schema':{'type':'object','additionalProperties':False,'required':['action','reason'],
                    'properties':{'reason':{'type':'string'},'action':{'type':'object',
                        'additionalProperties':False,
                        'required':['schema_version','observation_id','acceleration_mps2','lateral_speed_mps','valid_for_s'],
                        'properties':{'schema_version':{'type':'string','enum':[ACTION_SCHEMA]},
                            'observation_id':{'type':'string','enum':[observation['observation_id']]},
                            'acceleration_mps2':{'type':'number'},'lateral_speed_mps':{'type':'number'},
                            'valid_for_s':{'type':'number','enum':[observation['control_period_s']]}}}}}}
        else:
            payload = {'model': self.model, 'messages': messages, 'stream': False}
            if self.response_format != 'omit':
                payload['response_format'] = {'type': self.response_format}
            if self.reasoning_effort != 'omit':
                payload['reasoning_effort'] = self.reasoning_effort
        if self.max_output_tokens is not None:
            payload['max_output_tokens' if self.api_format == 'responses' else 'max_tokens'] = self.max_output_tokens
        if self.reasoning_effort == 'omit':
            payload.pop('reasoning', None)
        started = time.perf_counter()
        record = {'schema_version': 'driving.model_call.v1', 'model_requested': self.model,
                  'api_format': self.api_format, 'reasoning_effort': self.reasoning_effort,
                  'observation_id': observation['observation_id'], 'time_s': observation['time_s'],
                  'image_views': list(images), 'status': 'pending', 'transport_attempts': []}
        try:
            # Re-send the exact frozen observation only on transient transport
            # failures. Invalid model actions are never retried or substituted.
            for attempt in range(self.transport_retries + 1):
                attempt_started = time.perf_counter()
                try:
                    response = _post_json(self.endpoint, payload, self.api_key, self.timeout_s,
                                          timeout_retries=0,
                                          idempotency_key=observation['observation_id'],
                                          connection_retries=0)
                except (DirectorAPIError, TimeoutError, ConnectionError, URLError) as exc:
                    # Some gateways return 409 while an idempotent
                    # operation is still in progress. Treat this as a
                    # transport-level transient, just like 429/5xx, and retry
                    # the exact frozen observation after backoff rather
                    # than aborting a closed-loop episode.
                    operation_in_progress = (isinstance(exc, DirectorAPIError)
                        and exc.status == 409
                        and 'operation_in_progress' in exc.detail)
                    transient = (not isinstance(exc, DirectorAPIError)
                        or exc.status in (408, 429, 500, 502, 503, 504)
                        or operation_in_progress)
                    entry = {'attempt': attempt + 1, 'status': 'error',
                             'latency_s': time.perf_counter() - attempt_started,
                             'error': str(exc).replace(self.api_key, '[REDACTED]') if self.api_key else str(exc)}
                    record['transport_attempts'].append(entry)
                    if not transient or attempt >= self.transport_retries:
                        raise
                    entry['retry_delay_s'] = min(2 ** (attempt + 1), 10)
                    time.sleep(entry['retry_delay_s'])
                else:
                    record['transport_attempts'].append({'attempt': attempt + 1, 'status': 'completed',
                        'latency_s': time.perf_counter() - attempt_started})
                    break
            record['response'] = response
            record['model_returned'] = response.get('model')
            decoded, parse_repair = _decode_action_response(
                _extract_chat_content(response, self.api_format))
            if parse_repair:
                record['response_parse_repair'] = parse_repair
            if 'action' not in decoded and decoded.get('schema_version') == ACTION_SCHEMA:
                # Provider may return the same contracted action as the root
                # object. Only explanation moves out; IDs, units and all
                # action fields still undergo the normal strict validation.
                decoded = {'action': {k:v for k,v in decoded.items() if k!='reason'},
                           'reason':decoded.get('reason','')}
                record['response_action_shape'] = 'root_action'
            else:
                record['response_action_shape'] = 'wrapped_action'
            raw_action = decoded.get('action')
            limits = self.interface['limits']
            normalize_agent_action(raw_action, expected_observation_id=observation['observation_id'],
                                   control_period_s=self.interface['control_period_s'], require_envelope=True,
                                   max_accel_mps2=limits['acceleration_mps2'][1],
                                   max_brake_mps2=-limits['acceleration_mps2'][0],
                                   max_lateral_speed_mps=limits['lateral_speed_mps'][1])
            record['decision'] = decoded
            record['status'] = 'valid_action'
            self.history.append({'time_s': observation['time_s'], 'ego': public['ego'],
                                 'action': raw_action, 'reason': decoded.get('reason', '')})
            return raw_action
        except Exception as exc:
            record['status'] = 'error'
            # Never persist the request headers/API key in a model log.
            record['error'] = str(exc).replace(self.api_key, '[REDACTED]') if self.api_key else str(exc)
            raise
        finally:
            record['latency_s'] = time.perf_counter() - started
            (self.log_dir / f'{self.call_index:06d}.json').write_text(
                json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
            self.call_index += 1


def create_agent():
    return VLMDrivingAgent()
