import copy
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

from closed_loop.harness_runtime.ws import Astra, C


class HarnessProtocolCorrectionTest(unittest.TestCase):
    def test_correction_keeps_observation_and_uses_model_action(self):
        for api in ('chat','responses'):
            for field,bad_value in [('seq',3),('target_speed',25)]:
                with self.subTest(api=api,field=field), tempfile.TemporaryDirectory() as temp:
                    a=Astra.__new__(Astra);a.dest=Path(temp);a.prompt='original prompt'
                    a.client=SimpleNamespace(api_format=api,model='test',reasoning_effort='omit',
                        response_format='omit',max_output_tokens=None,endpoint='unused',api_key=None,timeout_s=1)
                    obs={'seq':2,'ego':{'speed':7}};before=copy.deepcopy(obs)
                    good=dict(seq=2,target_speed=12,duration=1.,lateral_offset=0.,stop_at=None,guard='all',note='go')
                    bad=dict(good,**{field:bad_value});calls=[]
                    def post(endpoint,payload,*args,**kwargs):
                        calls.append(copy.deepcopy(payload));content=json.dumps(bad if len(calls)==1 else good)
                        return {'choices':[{'message':{'content':content}}]} if api=='chat' else {'output_text':content}
                    with patch('closed_loop.harness_runtime.ws._post_json',side_effect=post):
                        self.assertEqual(a.decide(obs),good)
                    self.assertEqual(obs,before);self.assertEqual(len(calls),2)
                    key='messages' if api=='chat' else 'input'
                    self.assertEqual(calls[0][key],calls[1][key][:-1])
                    saved=json.loads((a.dest/'002_result.json').read_text())
                    self.assertEqual(len(saved['attempts']),2)
                    self.assertIn('validation_error',saved['attempts'][0])

    def test_repeated_invalid_action_remains_error(self):
        with tempfile.TemporaryDirectory() as temp:
            a=Astra.__new__(Astra);a.dest=Path(temp);a.prompt='original prompt'
            a.client=SimpleNamespace(api_format='chat',model='test',reasoning_effort='omit',
                response_format='omit',max_output_tokens=None,endpoint='unused',api_key=None,timeout_s=1)
            bad=dict(seq=0,target_speed=50,duration=1.,lateral_offset=0.,stop_at=None,guard='all',note='go')
            with patch('closed_loop.harness_runtime.ws._post_json',return_value={'choices':[{'message':{'content':json.dumps(bad)}}]}) as send:
                with self.assertRaises(C.ActionError):a.decide({'seq':0})
            self.assertEqual(send.call_count,2)
            self.assertNotIn('action',json.loads((a.dest/'000_result.json').read_text()))
