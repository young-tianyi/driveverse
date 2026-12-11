"""Website adapter for original HarnessDrive candidates and exact native controls."""
import copy
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from closed_loop.simulation.environment import write_json
from closed_loop.compatibility.native_control import VARIANT, policy_spec
from closed_loop.director.director_opportunities import path_opportunities

VERSION='factor_mix_suitable20_v3'
TARGET=.2
FAMILIES={'crossing':'crossing','junction_merge':'junction-merge-01',
          'turn_across':'turn-across-01','cut_in':'cutin'}


def assignment_options(context):
    """Offer vehicle references for Director suitability judgement."""
    # The archived predictor only supports Ego/Actor speeds up to 15 m/s.
    # Keep faster scenes and their source speeds; use ordinary Astra there.
    if context.get('ego_speed_mps',0.)>15.:return []
    paths={a['actor_id']:a for a in path_opportunities(context)}
    options=[]
    for actor in context['nearby_vehicles']+context.get('optional_added_participants',[]):
        if not actor.get('selectable') or not actor['category'].startswith('vehicle.'):
            continue
        if actor.get('speed_mps',0.)>15.:continue
        if not -5.<actor.get('forward_m',0.)<70.:continue
        path=paths.get(actor['actor_id'],{})
        if actor.get('motion_mode')=='route_lateral':
            if not (actor.get('native_lane_reference_available') and
                    actor.get('heading_alignment',0.)>.9 and 1.5<abs(actor.get('left_m',0.))<4.5):continue
            family='cut_in'
        elif actor.get('motion_mode')=='path':
            family='junction_merge' if path.get('geometry_hint')=='joins_forward_direction' else 'crossing'
        else:continue
        options.append(dict(actor_id=actor['actor_id'],family=family,skill=FAMILIES[family],
            geometry_hint=path.get('geometry_hint','director_assess_current_road_and_reference'),
            earliest_entry_s=path.get('earliest_entry_s_kinematic_lower_bound',9999.)))
    return options


def choose_assignment(context, plan):
    """Use an explicit Director nomination, not an arbitrary background vehicle."""
    options={a['actor_id']:a for a in assignment_options(context)}
    eligible=[]
    preferred=plan.get('adversarial_actor_id')
    for instruction in plan['actor_instructions']:
        aid=instruction['actor_id'];option=options.get(aid)
        if option is None:continue
        # A selected background car does not make a pedestrian-led case suitable.
        if aid!=preferred and not instruction.get('adv_family'):continue
        if preferred and aid!=preferred:continue
        family=option['family']
        requested=instruction.get('adv_family')
        if requested in FAMILIES and family!='cut_in' and requested!='cut_in':
            family=requested
        eligible.append((aid!=preferred,option['earliest_entry_s'],aid,family,instruction))
    if not eligible:return None
    _,_,aid,family,instruction=min(eligible,key=lambda row:row[:2])
    return dict(actor_id=aid,family=family,skill=FAMILIES[family],
        native_scenario='cutin' if family=='cut_in' else 'crossing',mission=instruction['instruction'])


def configure(cfg, assignment, dest, *, requested=False):
    settings=cfg.setdefault('actor_agent',{}).setdefault('settings',{})
    settings['actor_policy']='native_adv_mix' if assignment else 'chunk'
    factor=dict(schema_version='scenario.interaction_factor.v1',version=VERSION,
        requested=requested,target_case_fraction=TARGET,enabled=bool(assignment),
        assignment='suitability_aware',deferred=bool(requested and not assignment),
        selection_reason=('director_nominated_compatible_vehicle' if assignment else
            'no_suitable_vehicle_nominated' if requested else 'batch_target_already_covered'),
        policy_variant=VARIANT if assignment else 'none',
        ordinary_actor='gpt-6-astra',ego_policy=('astra_harness' if
            cfg.get('ws_observation',{}).get('ego_policy')=='harness' else 'ordinary_astra_front'),
        applicability='vehicle junction crossing / turning across / junction merge / adjacent cut-in; not pedestrian attacks',
        actual_executed=False)
    if assignment:
        path=Path(cfg['scenario']['composed_actor_plan_path'])
        composition=json.loads(path.read_text())
        spec=next(a for a in composition['actors'] if a['actor_id']==assignment['actor_id'])
        spec['native_policy']=policy_spec(assignment['actor_id'],assignment['family'],assignment['skill'])
        write_json(path,composition)
        settings['native_adv_assignment']=assignment
        from closed_loop.simulation.timing import CONTROL_PERIOD_S,PHYSICS_PERIOD_S
        # NativeTickClock preserves the calibrated 20 Hz dynamics and samples
        # its intermediate poses on the configured scene clock.
        cfg['scenario'].update(dt_s=CONTROL_PERIOD_S,physics_dt_s=PHYSICS_PERIOD_S)
        cfg['scenario']['duration_s']=min(10.,float(np.ceil(cfg['scenario']['duration_s']/CONTROL_PERIOD_S)*CONTROL_PERIOD_S))
        cfg['output']['max_steps']=int(np.ceil(cfg['scenario']['duration_s']/CONTROL_PERIOD_S))
        # Native skills assume a compatible two-car road geometry. Test their
        # actual initial candidate support before assigning this optional
        # factor; an incompatible case continues with ordinary Astra Actors.
        # This never rejects a case or substitutes an invented native command.
        from closed_loop.simulation.world_scenario import WorldScenarioEnv
        from closed_loop.compatibility.native_actor import NativeActor
        directory=Path(dest)/'native_assignment_check'
        env=WorldScenarioEnv(cfg['scenario'],directory/'ws',ego_view='front_geometry')
        try:
            env.reset()
            native=NativeActor(env,assignment,directory,runtime_native=True)
            state=native.current()
            rows=[native.searcher.forecast(state,p,native.model) for p in
                native.searcher.proposals(state['scenario'],state['t'])]
            supported=any(r['status']=='available' for r in rows)
            write_json(directory/'candidate_support.json',dict(actor_id=assignment['actor_id'],
                supported=supported,candidates=rows))
        finally:env.close()
        if not supported:
            spec.pop('native_policy')
            write_json(path,composition)
            settings['actor_policy']='chunk';settings.pop('native_adv_assignment',None)
            factor.update(enabled=False,deferred=True,selection_reason='native_initial_candidates_do_not_support_this_geometry',
                policy_variant='none',candidate_support_report=str(directory/'candidate_support.json'))
            settings['interaction_factor']=factor
            write_json(Path(dest)/'interaction_factor.json',factor)
            return factor
        factor.update(actor_id=assignment['actor_id'],family=assignment['family'],skill=assignment['skill'],
            physics_period_s=.05,scene_sample_period_s=PHYSICS_PERIOD_S,decision_period_s=CONTROL_PERIOD_S,
            predictor_period_s=.05,
            dynamics_sha256=spec['native_policy']['dynamics_sha256'])
    settings['interaction_factor']=factor
    write_json(Path(dest)/'interaction_factor.json',factor)
    return factor


class NativeAdvActor:
    def __init__(self,settings,env,actor_id):
        self.settings=settings
        from closed_loop.compatibility.native_actor import NativeActor
        class OnlineActor(NativeActor):
            def image(self):
                from closed_loop.simulation.world_scenario import ws_frame
                front=env.front_renderer.render(env.core)
                source=cv2.imread(env.core.bundle['image']['path'])
                top=np.hstack([cv2.resize(source,(480,270)),cv2.resize(front,(480,270))])
                bev=cv2.resize(ws_frame(env.core,{actor_id:'ADV'}),(960,650))
                return np.vstack([top,bev])
        directory=Path(settings['log_dir']);directory.mkdir(parents=True,exist_ok=True)
        self.actor=OnlineActor(env,settings['native_adv_assignment'],directory,runtime_native=True,
                               actor_api=settings.get('native_actor_api'))
        self.ego_strategy=(getattr(env,'ego_input_description',None) or
            ('Astra Harness: current objects, navigation, CTRV forecasts and executor feedback'
            if getattr(env,'ego_policy','vlm')=='harness' else 'ordinary Astra: geometric FRONT history, ego proprioception and navigation'))
        self.actor.client.prompt+='\nWEBSITE EXECUTION OVERRIDE: Actual Ego uses '+self.ego_strategy+'''. Its future
decisions are unknown. The original reactive surrogate remains only a hypothesis.
Use current mission, peer intentions and measured feedback to time junction
crossing/turning/merging or an adjacent-lane cut-in. Do not chase or deliberately target a body; avoid non-Ego
traffic. Director may revise your mission, but cannot reset your physical state.
'''
        self.env=env;self.actor_id=actor_id;self.chunk={};self.cursor=0
        skill=self.actor.skill
        self.provenance=dict(actor_id=actor_id,policy_variant=VARIANT,
            skill_id=settings['native_adv_assignment']['skill'],skill_sha256=hashlib.sha256(skill.encode()).hexdigest(),
            model=self.actor.client.client.model,context_mode='privileged current/past WS, source RGB, current FRONT/BEV, original candidate predictions and measured feedback',
            physics_model='archived calibrated HarnessDrive dynamics',integration_period_s=.05,
            scene_sample_period_s=env.config.physics_dt_s,
            intermediate_sampling='linear poses between exact native 20 Hz endpoints',
            predictor_period_s=.05,
            decision_period_s=env.config.dt_s,call_log=str(directory/'model_calls'),
            executed_action_log=str(directory/'decisions.json'))
        write_json(directory/'deployment.json',self.provenance)
        policy=json.loads((directory/'policy.json').read_text());policy['system']=self.actor.client.prompt
        write_json(directory/'policy.json',policy)

    def reset(self,metadata):
        pass

    def act(self,observation):
        a=self.actor
        a.actuator.state=self.env.core.multi_states[a.i]['native']
        a.selection['mission']=observation['actor_control']['target']
        self.public=observation
        original=a.current
        def current():
            state=original()
            state.update(ego_strategy=self.ego_strategy+'; forecast uses approximate reactive surrogate',
                peer_coordination=copy.deepcopy(observation.get('actor_coordination',{})),
                traffic_execution=copy.deepcopy(observation['actor_control'].get('traffic_execution',{})))
            return state
        a.current=current
        try:control=a.decide()
        finally:a.current=original
        latest=a.decisions[-1]
        self.chunk={'reason':latest.get('note',latest.get('reason','native candidate selected'))}
        return dict(actor_id=self.actor_id,native_control=control)
