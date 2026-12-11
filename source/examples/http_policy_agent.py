"""Provider-neutral upstream model-service adapter.

Run --agent examples.http_policy_agent:create_agent with DRIVING_POLICY_URL
pointing to your own policy service (not a model provider's API directly).
The service implements POST /reset {interface: ...} and POST /act
{observation: ...}; /act returns a driving.action.v1 object. No API key
or provider SDK is part of the simulator protocol.
"""
import json
import os
from base64 import b64encode
from dataclasses import asdict
from pathlib import Path
from urllib.request import Request, urlopen


class HTTPPolicyAgent:
    def __init__(self, base_url, timeout_s=120):
        self.base_url = base_url.rstrip('/')
        self.timeout_s = timeout_s

    def _post(self, path, payload):
        body = json.dumps(payload, allow_nan=False).encode('utf-8')
        request = Request(self.base_url + path, data=body,
                          headers={'Content-Type': 'application/json'})
        with urlopen(request, timeout=self.timeout_s) as response:
            return json.load(response)

    def reset(self, metadata):
        self._post('/reset', {'interface': metadata})

    def act(self, observation):
        # Provider-specific prompts/image encoding/parsing live in the policy
        # service. The runner validates the returned ID, units and duration.
        return self._post('/act', {'observation': observation})

    def close(self):
        pass


class HTTPMultiViewPolicy(HTTPPolicyAgent):
    def reset(self, metadata):
        fields = ('schema_version', 'episode_id', 'camera_order', 'control_period_s',
                  'camera_period_s', 'physics_period_s', 'observation_contract', 'limits')
        super().reset({key: metadata[key] for key in fields if key in metadata})

    def act(self, observation):
        payload = asdict(observation)
        for frame in payload['views'].values():
            path = Path(frame.pop('image_path'))
            frame['image_base64'] = b64encode(path.read_bytes()).decode('ascii')
            frame['image_format'] = path.suffix.lower().lstrip('.')
        reply = super().act(payload)
        return reply.get('action', reply)


def create_multiview_policy(settings):
    return HTTPMultiViewPolicy(settings['url'], settings.get('timeout_s', 120))


def create_agent():
    return HTTPPolicyAgent(os.environ['DRIVING_POLICY_URL'])
