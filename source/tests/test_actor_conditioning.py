"""Actor admission, reference conflicts and visual consistency regression tests."""
import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from closed_loop.rendering.actor_conditioning import (annotate_roster, projection,
    validate_reference_seed, validate_synthetic_decisions,current_conditioning_state)
from closed_loop.rendering.nuscenes_hdmap import actor_colors, camera_points
from closed_loop.rendering.semantic_boxes import render_actor_boxes
from closed_loop.rendering.vehicle_visual_validation import (audit_frames, match_vehicles, validate_seed,
                                                  confirm_source_visibility, review_block_reason)


def actor(aid, x=15., y=0., origin='recorded'):
    return {'actor_id':aid, 'origin':origin, 'category':'automobile', 'source_category':'vehicle.car',
            'position_xyz_m':[x,y,1.], 'orientation_xyzw':[0.,0.,0.,1.],
            'dimensions_lwh_m':[4.,2.,2.], 'dimensions_m':[4.,2.,2.]}


def state(actors):
    optical = Rotation.from_matrix([[0.,0.,1.],[-1.,0.,0.],[0.,-1.,0.]])
    return {'time_s':0., 'ego':{'position_xyz_m':[0.,0.,0.], 'orientation_xyzw':[0.,0.,0.,1.]},
            'camera':{'width_px':320, 'height_px':192,
                      'intrinsics':{'fx_px':220.,'fy_px':220.,'cx_px':160.,'cy_px':96.},
                      'sensor_to_ego':{'translation_xyz_m':[0.,0.,1.5],
                                       'orientation_xyzw':optical.as_quat().tolist()}},
            'actors':actors}


class ActorConditioningTests(unittest.TestCase):
    def test_attached_initial_edit_seeds_the_added_actor_without_hiding_other_additions(self):
        s=annotate_roster(state([actor('edited',origin='synthetic')]),['edited'])
        s['initial_scene_edit']={'edited_actor_ids':['edited']}
        bundle={'initial_state_edit':{'image_status':'edited RGB attached','edited_rgb_sha256':'edited-hash'},
                'image':{'sha256':'edited-hash'}}
        validate_reference_seed(s,{},bundle=bundle)
        s['actors'].append(actor('later-addition',y=3.,origin='synthetic'))
        with self.assertRaisesRegex(ValueError,'later-addition'):
            validate_reference_seed(s,{},bundle=bundle)
        s['actors'].pop()
        bundle['image']['sha256']='different-image'
        with self.assertRaisesRegex(ValueError,'edited'):
            validate_reference_seed(s,{},bundle=bundle)

    def test_detector_miss_does_not_remove_a_recorded_body_from_live_model_input(self):
        from types import SimpleNamespace
        from closed_loop.simulation.environment import GeneratedDrivingEnv
        s=annotate_roster(state([actor('unconfirmed')]))
        confirm_source_visibility(s,np.zeros((192,320,3),np.uint8),detector=lambda rgb:[])
        original=copy.deepcopy(s)
        self.assertFalse(s['actors'][0]['conditioning_eligible'])
        env=GeneratedDrivingEnv.__new__(GeneratedDrivingEnv)
        env.core=SimpleNamespace(world_state=lambda camera:s)
        env.config=SimpleNamespace(initial_bundle_path='fixture')
        env._camera=lambda:s['camera']
        current=env._state()
        self.assertTrue(current['actors'][0]['conditioning_eligible'])
        self.assertFalse(current['actors'][0]['reference_conditioning_eligible'])
        self.assertEqual(current['actors'][0]['initial_visibility']['status'],'not_confirmed_in_rgb')
        self.assertEqual(current['actor_conditioning']['eligible_actor_ids'],['unconfirmed'])
        self.assertFalse(render_actor_boxes(s,camera_points,actor_colors).any())
        self.assertTrue(render_actor_boxes(current,camera_points,actor_colors).any())
        self.assertEqual(s,original)

    def test_live_source_enters_camera_after_starting_outside_first_frame(self):
        s=annotate_roster(state([actor('enters',x=-15.)]))
        self.assertFalse(render_actor_boxes(current_conditioning_state(s),camera_points,actor_colors).any())
        s['actors'][0]['position_xyz_m']=[8.,-3.,1.]
        current=current_conditioning_state(s)
        self.assertTrue(render_actor_boxes(current,camera_points,actor_colors).any())
        self.assertEqual(current['actors'][0]['initial_visibility']['status'],'outside_view')
        self.assertFalse(s['actors'][0]['conditioning_eligible'])

    def test_live_conditions_preserve_synthetic_admission_and_explicit_ws_only_mode(self):
        s=annotate_roster(state([actor('unselected',y=3.,origin='synthetic'),
            actor('authorized',x=15.,y=30.,origin='synthetic'),actor('ws_only',x=-15.)]),['authorized'])
        s['actors'][2].update(conditioning_eligible=False,conditioning_reason='world_state_only_participant')
        current=current_conditioning_state(s)
        self.assertEqual([a['conditioning_eligible'] for a in current['actors']],[False,True,False])
        with self.assertRaisesRegex(ValueError,'reference first frame conflicts'):
            visible=copy.deepcopy(current);visible['actors'][1]['position_xyz_m']=[15.,0.,1.]
            validate_reference_seed(visible,{})

    def test_hidden_source_stays_in_physics_but_not_conditions_and_selected_entry_is_kept(self):
        s=state([actor('visible'),actor('hidden',x=-15),actor('entry',x=15,y=30,origin='synthetic')])
        annotate_roster(s,['entry'])
        self.assertEqual(len(s['actors']),3)
        self.assertEqual(s['actor_conditioning']['eligible_actor_ids'],['visible','entry'])
        self.assertEqual(s['actors'][1]['initial_visibility']['status'],'outside_view')
        self.assertTrue(s['actors'][2]['entry_authorized'])
        # A hidden source actor entering the camera later remains excluded;
        # selection is frozen at initialization, not re-inferred every frame.
        s['actors'][1]['position_xyz_m']=[8.,-3.,1.]
        rendered=render_actor_boxes(s,camera_points,actor_colors)
        without=copy.deepcopy(s);without['actors'].pop(1)
        np.testing.assert_array_equal(rendered,render_actor_boxes(without,camera_points,actor_colors))

    def test_reference_rejects_visible_addition_but_accepts_continuous_offscreen_entry(self):
        visible=state([actor('added',origin='synthetic')])
        with self.assertRaisesRegex(ValueError,'reference first frame conflicts'):
            validate_reference_seed(visible,{})
        validate_reference_seed(visible,{'method':'factory'})
        visible['actors'][0]['position_xyz_m'][1]=40.
        validate_reference_seed(visible,{})
        self.assertIsNone(projection(visible['actors'][0],visible)['bbox_xyxy_px'])

    def test_only_a_source_occluder_can_hide_a_synthetic_actor_in_the_seed(self):
        s=state([actor('blocker',x=10.),actor('hidden',x=25.,origin='synthetic')])
        validate_reference_seed(s,{})
        for a in s['actors']:
            a.pop('dimensions_lwh_m')
        validate_reference_seed(s,{})
        s['actors'][0]['origin']='synthetic'
        with self.assertRaises(ValueError):validate_reference_seed(s,{})

    def test_injection_rationale_covers_existing_visible_alternatives(self):
        plan={'synthetic_actor_decisions':[{'actor_id':'new','reason':'mapped cross street path',
            'source_actor_assessments':[{'actor_id':'old','reason_not_reused':'opposite lane and no crossing path'}]}]}
        validate_synthetic_decisions(plan,[{'actor_id':'new'}],[{'actor_id':'old'}])
        plan['synthetic_actor_decisions'][0]['source_actor_assessments']=[]
        with self.assertRaisesRegex(ValueError,'every visible source'):validate_synthetic_decisions(
            plan,[{'actor_id':'new'}],[{'actor_id':'old'}])

    def test_matching_is_one_to_one_and_extra_vehicle_is_reported(self):
        expected=[{'actor_id':'a','bbox_xyxy_px':[10,10,50,40]}]
        detections=[{'bbox_xyxy_px':[10,10,50,40]}, {'bbox_xyxy_px':[10,10,50,40]}]
        matches,extra=match_vehicles(detections,expected)
        self.assertEqual(len(matches),1);self.assertEqual(len(extra),1)

    def test_late_visible_car_and_persistent_extra_car_fail_video_review(self):
        s=annotate_roster(state([actor('added',origin='synthetic')]),['added'])
        box=projection(s['actors'][0],s)['bbox_xyxy_px']
        frames=[{'rgb':np.zeros((192,320,3),np.uint8),'state':s,'time_s':i/30} for i in range(4)]
        calls=iter([[],[],[{'bbox_xyxy_px':box,'score':.99}],[{'bbox_xyxy_px':box,'score':.99}]])
        report=audit_frames(frames,detector=lambda rgb:next(calls))
        self.assertEqual(report['status'],'invalid_pending_review')
        self.assertIn('initial_vehicle_missing',{i['type'] for i in report['issues']})
        self.assertIn('late_or_sudden_appearance',{i['type'] for i in report['issues']})
        report=audit_frames(frames,detector=lambda rgb:[{'bbox_xyxy_px':[5,5,25,30],'score':.99}])
        self.assertIn('unexpected_vehicle',{i['type'] for i in report['issues']})

    def test_offscreen_to_onscreen_motion_does_not_count_as_pop_in(self):
        frames=[]
        for i,y in enumerate([40.,40.,0.,0.]):
            s=state([actor('entry',y=y,origin='synthetic')]);annotate_roster(s,['entry'])
            frames.append({'rgb':np.zeros((192,320,3),np.uint8),'state':s,'time_s':i/30})
        boxes=iter([[],[],[{'bbox_xyxy_px':projection(frames[2]['state']['actors'][0],frames[2]['state'])['bbox_xyxy_px']}],
                    [{'bbox_xyxy_px':projection(frames[3]['state']['actors'][0],frames[3]['state'])['bbox_xyxy_px']}]])
        self.assertEqual(audit_frames(frames,detector=lambda rgb:next(boxes))['status'],'passed')

    def test_factory_seed_requires_a_detected_car_at_the_projected_position(self):
        s=annotate_roster(state([actor('added',origin='synthetic')]),['added'])
        rgb=np.zeros((192,320,3),np.uint8)
        self.assertEqual(validate_seed(rgb,s,detector=lambda rgb:[])['status'],'invalid_pending_review')
        box=projection(s['actors'][0],s)['bbox_xyxy_px']
        self.assertEqual(validate_seed(rgb,s,detector=lambda rgb:[{'bbox_xyxy_px':box}])['status'],'passed')

    def test_source_vehicle_confirmation_survives_runtime_annotation(self):
        s=annotate_roster(state([actor('visible'),actor('unconfirmed',y=4.)]))
        box=projection(s['actors'][0],s)['bbox_xyxy_px']
        confirm_source_visibility(s,np.zeros((192,320,3),np.uint8),
                                  detector=lambda rgb:[{'bbox_xyxy_px':box}])
        self.assertTrue(s['actors'][0]['initial_visibility']['rgb_confirmed'])
        self.assertIsNone(s['actors'][1]['initial_visibility']['rgb_confirmed'])
        self.assertFalse(s['actors'][1]['conditioning_eligible'])
        annotate_roster(s)
        self.assertTrue(s['actors'][0]['conditioning_eligible'])
        self.assertFalse(s['actors'][1]['conditioning_eligible'])
        self.assertIn('source_vehicle_visibility',s['actor_conditioning'])

    def test_reference_residual_requires_exact_preserved_pixels(self):
        rgb=np.zeros((192,320,3),np.uint8)
        s=annotate_roster(state([]))
        detector=lambda image:[{'bbox_xyxy_px':[5,5,25,30]}]
        self.assertEqual(validate_seed(rgb,s,detector=detector)['status'],'invalid_pending_review')
        report=validate_seed(rgb,s,detector=detector,reference_rgb=rgb.copy())
        self.assertEqual(report['status'],'passed')
        self.assertEqual(report['unmatched_detection_indices'],[0])
        self.assertEqual(len(report['preserved_reference_detections']),1)
        edited=rgb.copy();edited[10,10]=255
        self.assertEqual(validate_seed(edited,s,detector=detector,reference_rgb=rgb)['status'],
                         'invalid_pending_review')

    def test_preserved_reference_residual_cannot_excuse_missing_required_car(self):
        rgb=np.zeros((192,320,3),np.uint8)
        s=annotate_roster(state([actor('added',origin='synthetic')]),['added'])
        report=validate_seed(rgb,s,detector=lambda image:[{'bbox_xyxy_px':[5,5,25,30]}],reference_rgb=rgb)
        self.assertEqual(report['status'],'invalid_pending_review')
        self.assertIn('added',report['missing_required_synthetic_actor_ids'])

    def test_generated_synthetic_vehicle_can_occlude_a_source_car(self):
        s=annotate_roster(state([actor('added',x=10.,origin='synthetic'),actor('behind',x=25.)]),['added'])
        box=projection(s['actors'][0],s)['bbox_xyxy_px']
        result=validate_seed(np.zeros((192,320,3),np.uint8),s,
                             detector=lambda rgb:[{'bbox_xyxy_px':box}])
        self.assertEqual(result['status'],'passed')
        self.assertEqual([a['actor_id'] for a in result['expected']],['added'])

    def test_empty_video_is_never_a_pass(self):
        with self.assertRaisesRegex(ValueError,'no frames'):audit_frames([],detector=lambda rgb:[])


    def test_disappearing_source_vehicle_is_a_failure_even_after_matching_earlier(self):
        s=annotate_roster(state([actor('car')]))
        box=projection(s['actors'][0],s)['bbox_xyxy_px']
        detections=iter([[{'bbox_xyxy_px':box}],[],[],[],[]])
        frames=[{'time_s':i/30,'rgb':np.zeros((192,320,3),np.uint8),'state':s} for i in range(5)]
        report=audit_frames(frames,detector=lambda rgb:next(detections))
        self.assertEqual(sum(i['type']=='missing_expected_vehicle' for i in report['issues']),1)

    def test_review_requires_passed_report_bound_to_video_and_initial_state(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'initial_scene').mkdir()
            (root/'binding_manifest.json').write_text(json.dumps({'visual_validation_required':True}))
            self.assertIsNotNone(review_block_reason(root))
            report={'status':'passed'}
            for name,key in [('config.json','config_sha256'),('initial_scene/state.json','initial_state_sha256'),
                             ('front.mp4','front_video_sha256'),('03_director_plan.json','director_plan_sha256')]:
                (root/name).write_bytes(name.encode());report[key]=hashlib.sha256(name.encode()).hexdigest()
            (root/'vehicle_visual_validation.json').write_text(json.dumps(report))
            self.assertIsNone(review_block_reason(root))
            (root/'front.mp4').write_bytes(b'different video')
            self.assertIsNotNone(review_block_reason(root))


if __name__=='__main__':unittest.main()
