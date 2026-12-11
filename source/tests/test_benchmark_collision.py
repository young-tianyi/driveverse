"""Formal benchmark collision scope and advancement to the next case."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock,patch

import numpy as np

from benchmark_interfaces import execute_prepared_run
from closed_loop.simulation.clipgt_runtime import ClipGTDrivingEnv
from closed_loop.simulation.composed_runtime import ComposedDrivingEnv
from closed_loop.simulation.interactive_env import InteractiveConfig
from closed_loop.runtime.artifacts import read,write


class FormalCollisionTests(unittest.TestCase):
    def test_peer_contacts_remain_logged_without_terminating_formal_evaluation(self):
        for cls in (ClipGTDrivingEnv,ComposedDrivingEnv):
            for formal in (False,True):
                with self.subTest(runtime=cls.__name__,formal=formal):
                    env=cls.__new__(cls)
                    env.config=InteractiveConfig(benchmark_ego_collision_only=formal)
                    env.terminated=False;env.collisions=[];env.time_s=.05
                    env.actor_plan=True;env.actor_index=0;env._vru_indices=[];env.multi_specs={0:{}}
                    env._roster=[dict(id=aid,appearance=dict(length_m=4.6,width_m=1.9)) for aid in ('actor','background')]
                    positions=np.array([[0.,0.],[1.,0.]])
                    headings=np.array([[1.,0.],[1.,0.]])
                    env._npc_poses=Mock(return_value=(positions,headings))
                    with patch('closed_loop.simulation.interactive_env.InteractiveEgoEnv._detect_contact'):
                        env._detect_contact(np.array([100.,0.]),headings[0],positions,headings,.05)
                    self.assertTrue(env.collisions)
                    self.assertEqual(env.terminated,not formal)

    def test_collision_failure_is_saved_and_batch_continues_to_next_case(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);cases=[]
            for cid in ('crash','safe'):
                manifest=root/cid/'case.json'
                write(manifest,dict(id=cid,active=True,evidence_signature=cid,actor_protocol={}))
                cases.append(dict(id=cid,manifest=str(manifest),evidence_signature=cid))
            write(root/'request.json',dict(status='prepared',policy=dict(factory='fixture:policy'),
                world_model=dict(factory='fixture:wm'),requested_views=['front'],cases=cases))
            # Use the shared loop path, as real act-only Policy adapters do.
            policy=Mock(spec=['reset','act','close']);wm=Mock(spec=['reset','generate','close'])
            seen=[]
            def evaluate(request,policy,world_model):
                self.assertTrue(request['stop_on_ego_collision'])
                self.assertEqual(request['actor_mode'],'online')
                cid=request['case']['id'];seen.append(cid)
                collision=cid=='crash'
                return dict(status='completed',collision=collision,completed=not collision,success=not collision)
            with patch('benchmark_interfaces.load_adapter',side_effect=[policy,wm]),\
                    patch('closed_loop.evaluation.multiview.evaluate_case',side_effect=evaluate):
                results=execute_prepared_run(root)
            self.assertEqual(seen,['crash','safe'])
            self.assertEqual([r['success'] for r in results],[False,True])
            self.assertEqual(read(root/'results.json')['results'],results)
            self.assertEqual(read(root/'request.json')['status'],'completed')
            policy.close.assert_called_once();wm.close.assert_called_once()


if __name__=='__main__':unittest.main()
