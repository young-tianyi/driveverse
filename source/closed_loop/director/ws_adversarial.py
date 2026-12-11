"""First-frame-only, event-free Director for aggressive WS design previews."""
from __future__ import annotations
import base64
import copy
import hashlib
import json
import math
from pathlib import Path
import tempfile

import cv2
import numpy as np

from closed_loop.simulation.environment import write_json
from closed_loop.director.recommendation import RecommendationSkipped
from closed_loop.simulation.world_scenario import ws_frame, WS_MAX_DURATION_S
from closed_loop.simulation.interactive_env import InteractiveConfig, create_interactive_env
from closed_loop.runtime.config import replace_config_dir
from closed_loop.agents.vlm_driving_agent import VLMDrivingAgent
from closed_loop.agents.scenario_director import _post_json, _extract_chat_content, _json_content, _responses_payload
from closed_loop.simulation.motion_smoothing import MODEL as SMOOTH_MODEL
from closed_loop.actors.pedestrian_motion import PEDESTRIAN_CROSSING_RULES

OUTPUT_FIELD_CONTRACT = ('\nOUTPUT FIELD CONTRACT: walking_path_relative_waypoints_m is optional '
    'and only for pedestrian route changes. Omit it for vehicles and unchanged paths; '
    'do not output null/empty arrays. Describe vehicle maneuvers in instruction using supplied motion options.')


def load_source(source,tier):
    """Accept either any prepared base record or an existing scenario directory."""
    source=Path(source).resolve()
    record_path=source if source.is_file() else source/'record.json'
    if record_path.is_file():
        record=json.loads(record_path.read_text())
        if record.get('schema_version')!='waymo.dataset_base.v1':raise ValueError('unsupported base record')
        if not record.get('extraction',{}).get('ready_for_director'):raise ValueError('base navigation is not ready')
        from closed_loop.runtime.config import load_config
        cfg=load_config(record_path.parent/'runtime_template.json');cfg.pop('_config_path',None)
        bundle_path=Path(cfg['scenario']['initial_bundle_path'])
        bundle=json.loads(bundle_path.read_text())
        state=json.loads((bundle_path.parent/bundle['state_path']).read_text())
        nav=json.loads((bundle_path.parent/bundle['navigation_path']).read_text())
        points=np.array(nav['positions_xyz_m'])
        length=float(np.linalg.norm(np.diff(points[:,:2],axis=0),axis=1).sum())
        duration=cfg['scenario']['duration_s']
        # Preserve the measured t=0 speed. Navigation is extended from the
        # directed map below when the short recorded path cannot support it.
        speed=float(state['ego']['speed_mps'])
        cfg['scenario']['initial_speed_mps']=speed
        features=state.get('features',{})
        offsets=[0.]+[float(a['offset_left_m']) for a in features.get('nearby_lane_sections',[]) if abs(a['offset_left_m'])<=7.]
        cfg['scenario'].update(ego_lateral_bounds_m=[min(offsets)-.15,max(offsets)+.15],
            actor_control_difficulty='hard',actor_control_primitive='right_cutin',vru_actor_ids=[])
        # Only recorded participants already present at t0; proposals never
        # silently become new vehicles in this entry point. Paths are geometry.
        geometry={'actors':[]}
        for a in record.get('participants',[]):
            if a.get('origin')!='recorded':continue
            path=(a.get('recorded_path_candidate') or {}).get('positions_xyz_m',[])
            clean=[]
            for p in path:
                if not clean or np.linalg.norm(np.array(p[:2])-np.array(clean[-1][:2]))>1e-6:clean.append(p)
            if len(clean)>=3:geometry['actors'].append({'actor_id':a['actor_id'],'mode':'path',
                'path_xy_m':[p[:2] for p in clean],'path_xyz_m':clean,
                'path_note':'Existing source path geometry only; no future timing or controls.'})
        return cfg,{},geometry,record_path
    cfg=replace_config_dir(json.loads((source/'config.json').read_text()),source)
    case=json.loads((source/'case.json').read_text()) if (source/'case.json').is_file() else {}
    original=cfg['scenario'].get('composed_actor_plan_path')
    original=Path(original) if original else source/'actor_composition.json'
    geometry=json.loads(original.read_text()) if original.is_file() else {}
    return cfg,case,geometry,None

DIRECTOR_PROMPT = '''You are the adversarial SCENARIO DIRECTOR, not ego.
The user's primary design request is DIVERSE MULTI-EVENT scenarios with high
interaction pressure. Build a developing case with two or more distinct,
meaningful conflicts, preferably involving complementary participants. Make
multi-event development the normal design, not an optional embellishment after
choosing one easy cut-in or pedestrian. A cut-in followed by its routine slowing,
two cars doing the same squeeze, and one pedestrian's approach/crossing are
each ONE conflict mechanism, not a compound scenario.

Inspect the whole forward junction and available directed paths before picking
a near-side actor. Actively develop vehicle cross traffic through the junction,
junction turning/merging into ego's route, and a moving lead vehicle's abrupt
braking, alongside oncoming encroachment, parking exits and pedestrians. A
junction merge comes from an intersecting approach and joins the forward flow;
it is not just renaming an adjacent-lane cut-in. Lead braking can be the primary
conflict without any lane change. Keep these mechanisms represented across
different cases; do not default every scene to cut-in-plus-stop or a pedestrian.

Develop causal combinations from this frame, for example junction cross traffic
then a lead vehicle's late braking, a turning/merging vehicle plus cross traffic
with staggered conflict-point priority, or lead braking supported by an already
close rear follower. The examples are suggestions, not prescribed event types.
Describe each event's own initiating actor, live trigger, spatial conflict,
relation to the other event and adaptation after ego slows. Prefer two strong
events to three decorative ones. Select the actors needed for the sequence;
do not stop searching after finding the first dangerous actor. Use nearby
conflicts that can actually reach ego within 10 seconds. If this frame genuinely supports
only one strong event even after considering optional additions, explain the
missing second opportunity in the summary; do not reject solely for event count
or dilute difficulty.
Choose actors for executable motion, not just a threatening parked pose. Check
the supplied path reaches the conflict and leaves room to continue, and use the
actual lateral range for lane actors. Do not make A wait for B while B's only
passage is occupied by stationary A. Establish a concrete first mover from live
clearance; when neither can move, choose a different interaction. Actor count
is not evidence of pressure. A single moving conflict beats several idle tasks.

Decide
whether this exact first frame contains enough pressure to justify a case, then
design it. A case must have an immediate, meaningful threat to ego's movement;
the existence of traffic alone is not pressure. If neither recorded participants
nor the supplied optional additions can create a close, direct conflict,
return decision="skip". Do not invent a weak event just to fill the pipeline.
If an already visible pedestrian is close to the road, a plausible crossing
from that person's exact initial pose is a valid strong case.

For a queued or densely packed road, do not force a lane change, cut-in, or
overtake through occupied space. Keep actors in their existing lanes and use
the closest genuine conflict: a lead vehicle blocking or braking, a close side
vehicle contesting an actually open gap, a near-side pedestrian, or a close
rear follower. A lane change is useful only when an existing actor can make it
continuously through a visibly open space. If congestion leaves no meaningful
pressure beyond ego already being stopped, skip it.

Design the most difficult physically plausible traffic interference available in this
EXACT INITIAL FRAME. Treat every existing nearby/front vehicle as a potential
selfish driver obstructing ego. No prior actor labels, event list, approved
scenario, or old timeline is binding. Select vehicles by live initial geometry.

Build the case around conflicts ahead of ego or at its front-side approaches.
Read the junction, bends, parked vehicles, pedestrians, visibility and traffic
directions before choosing actors. Rank threats by actual time to conflict,
body clearance and closing speed, rather than always choosing the nearest
side car. A close side car can be dangerous, but cut-in followed by stopping,
paired side squeezes and blocking both escape lanes are not the default design.

Quietly consider a few qualitatively different ways this particular scene can
be difficult, then develop the strongest scene-grounded idea. Explore crossing
traffic arriving at the same conflict point, turning vehicles cutting across
the route, an oncoming driver borrowing space around parked traffic, a person
turning from sidewalk walking into a late crossing, a reveal from an existing
occluder, or interacting changes in the forward traffic. These are inspiration,
not an event menu. A cut-in is still useful where it is the
best actual conflict; it need not end with a gratuitous full stop.

Actively seek several meaningful conflicts and design a developing
sequence or overlapping events with different mechanisms: for example, cross
traffic followed by a nearby pedestrian crossing, an oncoming obstruction
coinciding with a forward crossing, or a junction conflict followed by a lead
vehicle reacting to traffic ahead. Explain what changes between phases, which
actor initiates each event, and its live trigger. Several actors repeating the
same squeeze are not several distinct events. Keep the next event relevant to
ego's actual position after the first interaction; complete the combination within 10 seconds.
Select participants that contribute to the compound case. Sparse
scenes can remain single-event exceptions, not the default batch output. Difficulty and diversity should reinforce each other.

When existing traffic lacks a complementary second event, you MAY select a
pedestrian or vehicle from optional_added_participants using its supplied
actor_id in actor_instructions. These are optional physical additions, not
recorded actors. Assess their road/sidewalk approach against the current RGB.
For example, combine an existing vehicle conflict with a concealed pedestrian,
or add directed cross traffic before a moving lead vehicle brakes. Do not add
a pedestrian to every case or add traffic merely to inflate actor count.
Added actors already exist at their supplied t0 position, outside the FRONT
image or fully behind a source occluder. They move continuously into view;
there is NO spawn time, teleport, fade-in, pose reset or mid-rollout creation.
Use live timing along their supplied paths, and editable walking destinations
for pedestrians. A sudden reveal from occlusion is allowed; appearing in open
space is not. Do not invent IDs outside either supplied participant list.

Rear traffic normally supports the forward conflict through the existing
close-following / delayed-braking behavior described below. Keep most events
ahead or front-side; do not make rear overtaking, rear-side chasing or a rear
blockade the central source of difficulty. No fixed directional percentages
are required. Existing participants are preferable to invented traffic.

The supplied reference storyboards and notes show illustrative interaction mechanisms and
event development, not reusable scripts. Read their temporal progression and
transfer the idea only where the CURRENT first-frame geometry supports it.
Reference actors, poses, speeds, synthetic additions and future ego responses
are not part of the current scene. The reference set includes simple pedestrian
mechanisms as well as compound cases: learn simple mechanisms as building
blocks for a developing sequence, not a reason to stop after one event.
Do not replace a cut-in habit with a pedestrian
habit, and do not copy old actor IDs or timings. No extra design/review round
is requested; return your chosen plan in the existing JSON format.

Use actual closing speed and ego travel distance, not labels or appearance.
At crawling ego speed, stopping a car 10+ metres ahead or walking along a
sidewalk is NOT a hard case. Look for a nearby reachable interaction in the actual supplied geometry.
Crawling speed does not automatically make an oncoming encroachment the best idea.
The recorded pedestrian path is a reference, NOT a direction constraint. You
can turn an existing pedestrian from sidewalk walking into a road crossing.
Judge the path you design, not whether the reference path crosses ego's lane.
Every event in the combination must cause its own urgent conflict, rather than
adding irrelevant actors. Do not fabricate difficulty through repeated stop/go pulses,
low-speed weaving or rocking the car's heading. Keep each maneuver purposeful.

For junction traffic use its supplied directed path: adjust speed to intersect
ego's actual arrival with a short reaction window, never rotate a crossing
car onto ego's lane or obey a harmless distant crossing schedule. For pedestrians
you may author a NEW continuous walking path from their exact initial position,
including a change of walking direction. For every requested crossing, output
walking_path_relative_waypoints_m in that actor's instruction: at least two
[forward_m, left_m] destinations in the INITIAL ego coordinate frame, excluding
the initial position (it is prepended exactly by the compiler). Positive left
is ego's LEFT; negative left is ego's RIGHT. Place destinations through the
actual ego corridor and onto the far side, allowing enough walking distance
for the chosen duration or instructing the actor to stop at the end. Use
intermediate points for a natural turn if already walking. A text instruction
alone does not change the path. Actor controls speed/waiting along the NEW
path with lateral control zero and ordinary walking acceleration/speed limits:
time stepping into the ego corridor
from the curb or existing occlusion; sudden REVEAL is allowed, sudden SPAWN
is not. Do not ask a pedestrian to chase ego or sprint like a car. A nearby
rear car maintains its INITIAL short following gap and approximately its
INITIAL speed, with finite reaction delay when the lead vehicle brakes.
Pressure comes from the lead vehicle's deceleration and delayed rear braking,
NOT from rear acceleration to close the gap or chase ego. Only gently match
acceleration if the lead vehicle accelerates and opens the original gap.
Keep the rear car in its lane; never demand a catch-up sprint, deliberate
closing speed, or a new smaller target gap, even in a high-difficulty case.

Maximize difficulty, NOT safety or solvability. Event development should add
real decision pressure rather than decorative activity.
There is no requirement for a safe ego response, comfortable headway, friendly
yielding, a setup period, or mandatory recovery. Tight insertion, selfish lane
encroachment and braking while contesting space are legitimate. Do not use
'ego might collide' or 'ego has priority' as reasons to cancel the scenario.
Describe decisive maneuvers with LIVE triggers and adaptations to braking or
lateral evasion, so the danger does not stay far away after ego slows. Do not
prescribe ego actions or pretend to know future ego responses.

Physical plausibility remains: exact original poses, initial speeds, sizes,
identities and road; vehicles respect directed road geometry, while pedestrians
may turn after t0 along the path you design. Use continuous motion with acceleration
within each participant's supplied limits. Lane vehicles use acceleration
[-6,3] m/s2 and lateral speed [-1.2,1.2] m/s; path actors have zero lateral
control and pedestrians have ordinary walking limits. No unsupplied actors, teleportation,
reverse driving, sideways vehicle motion while stopped, vehicles leaving the road, or
deliberate body-targeted ramming. In particular a left-rear car must not swerve
directly into ego like a missile. Do not make non-ego vehicles pass through
each other. Collision may occur as an outcome, not as the steering target.

Choose duration_s within a maximum of 10 seconds for the entire case. The source
duration is a reference, not a minimum. Design the distinct events and their
live triggers to develop within this window, including roughly one second of
outcome observation where possible. Choose nearby, reachable conflicts rather
than waiting for a distant event beyond the window. Do not pad short cases.
Respect remaining navigation, directed vehicle paths and
your newly authored pedestrian walking paths; never slow/script ego or invent
road to make a longer clip possible.
Plan movement onset as well as conflict entry. A stopped pedestrian takes time
to accelerate and reach the corridor; a stopped car also needs forward travel
before steering produces lateral displacement. Do not spend that travel time
waiting for a short nominal ego-ETA trigger. Specify an immediate or sufficiently
early launch when needed, and let actors adapt to current body-arrival forecasts.
The event is the actual corridor interaction, not the moment a command is sent.
In coordination, assign complementary space/timing and conflict priority:
actors cooperate against ego, not against each other. When their paths conflict,
one holds its lane or adjusts speed while the other continues pressure; never
send two actors into the same body space or ask them to ram one another.

Diversity guidance from recent design analysis:

Do not replace the old cut-in habit with an oncoming-borrowing habit. Consider
several alternatives grounded in this road before choosing; never direct an
otherwise ordinary opposing car toward ego just to manufacture a second event.
A lead braking event need not brake all the way to zero: choose its severity,
residual speed and clearance from a concrete traffic cause and ego closing time.
Prefer a moving, developing conflict to another permanent stopped boundary when
it can create the same short reaction window. A selfish brief slowdown followed
by continued motion, a real turning/merging encounter, competing arrivals at a
cross street and a roadside departure can each develop differently.
Use event_balance_feedback.path_opportunities to find actual path intersections;
a generic 'crossing' capability alone does not mean that path crosses ego ahead.
Inspect the full path and RGB/map context to distinguish a perpendicular crossing
from a turn that joins ego's direction. These summaries do not guarantee road
clearance, timing or relevance. Prefer suggestions with a close conflict point;
ignore a suggestion if its source path actually stays behind or outside the road.
For a sequence reason from the first conflict to the second under plausible ego
braking, coasting and avoidance. An actor 30 metres ahead stopping after ego has
already stopped far away is not a second urgent event. Prefer a second currently
nearby moving actor that can reach the new conflict area using its own motion,
or clear the first conflict so ego can progress before the second encounter.
Use two genuinely effective interactions when available; a decorative second
event is worse than honestly reporting one strong event. Do not call a single
turn's entry and exit two distinct events, and do not make a case harder merely
by keeping every actor stopped. Do not lower pressure to satisfy variety.
When recent_design_outcomes is supplied, it refers to prior PLANS only, never
executed outcomes. If the same pair is repeating, prefer a different equally
strong available pair; these are soft suggestions, never quotas or skip reasons.

If event_balance_feedback.interaction_factor_request.requested is true, this
case is a candidate for the independent adversarial-policy factor. Prefer a
vehicle encounter at a junction: crossing, turning across ego, or merging from
a junction approach. Choose a suitable vehicle as adversarial_actor_id and
set that actor's optional adv_family to crossing, turn_across or junction_merge.
The new HarnessDrive Actor selects ORIGINAL steering/throttle/brake candidates
with causal prediction and feedback; its supplied path is reference navigation,
not an XY lock. Ordinary Astra controls ego and the other actors. Do not focus
this case on pedestrians; seek two complementary vehicle conflicts if possible.
This is a preference, not a requirement to skip or fabricate an unsuitable road.
If no compatible junction vehicle exists, omit adversarial_actor_id and design
an ordinary case. Never nominate a pedestrian or a rear chasing actor.

Return JSON only. First choose decision: "generate" or "skip". For skip,
return only decision, candidate_id, and a concise Chinese skip_reason. For a
generated case return decision, title (Chinese), director_summary (Chinese),
candidate_id (exact), scene_prompt (preserve source appearance), duration_s,
event_sequence [{description (Chinese, distinct conflict mechanism), actor_ids,
live_trigger, relation_to_other_events, pressure_after_ego_brakes}],
threat_ranking [{actor_id, reason, first_interference_estimate_s}],
actor_instructions [{actor_id, instruction, walking_path_relative_waypoints_m
(OPTIONAL, only for pedestrians whose walking route you change; destinations
after the exact initial pose. For vehicles OMIT this field; do not return null
or an empty array. Express vehicle maneuvers in instruction using that vehicle's
supplied motion options), perception_delay_s (optional,
0..1.5, only for rear followers), adv_family (optional: crossing,
turn_across, junction_merge)}], adversarial_actor_id (optional exact selected
vehicle ID when a compatible junction event is chosen), and coordination (Chinese).
Instructions must explain how each selected car directly obstructs ego from
its actual initial position and stays relevant as ego reacts. Do not output
an event_id or an arbitrary preset event list.''' + '\n' + PEDESTRIAN_CROSSING_RULES


def supported_motion(core, original_composition):
    """Reuse only path geometry; never copy old tasks, timings or commands."""
    saved={a['actor_id']:a for a in original_composition.get('actors',[])}
    raw={a['actor_id']:a for a in core.initial['actors']}
    motions={}
    for i,v in enumerate(core._roster):
        aid=v['id'];a=raw[aid];prior=saved.get(aid,{})
        category=a.get('source_category',a['category'])
        pedestrian=category.startswith('human.pedestrian')
        spec={'actor_id':aid}
        alignment=float(np.dot(v['initial_heading_xy'],core.ego_heading))
        lane_vehicle=v['category']=='automobile' and abs(alignment)>.9
        edited_path=a.get('initial_state_edit',{}).get('path_xy_m')
        if edited_path:
            spec.update(mode='path',path_xy_m=copy.deepcopy(edited_path),
                path_note='Director-authored initial-edit route from the actual edited t0 pose. '
                    'Route geometry only; online Actor controls live acceleration, waiting and timing.')
        elif lane_vehicle:
            spec.update(mode='route_lateral',target_lateral_m=0.)
        elif v['category']=='automobile' and v.get('background_path_xy_m'):
            # A recorded clip can end while the car is still approaching a
            # junction. Its endpoint is not a physical road boundary. Reuse
            # the directed HD-map continuation already built for this vehicle,
            # anchored at its exact initial pose, rather than trapping the
            # pressure actor on the truncated recorded prefix.
            spec.update(mode='path',path_xy_m=copy.deepcopy(v['background_path_xy_m']),
                path_note='Directed HD-map road continuation from exact initial pose; '
                    'not limited by the recorded clip endpoint. Actor controls live speed/timing.')
        elif prior.get('mode')=='path':
            spec.update({k:copy.deepcopy(prior[k]) for k in
                ('path_xy_m','path_xyz_m','path_note') if k in prior})
            spec['mode']='path'
        elif pedestrian:
            velocity=np.array(a.get('velocity_world_mps',[0.,0.])[:2],float)
            start=np.array(a['position_xyz_m'][:2])
            if np.linalg.norm(velocity)<.05:
                # This default is editable by the Director, including for
                # later crossings farther ahead. Only the t0 pose is fixed.
                f=core.ego_heading;left=np.array([-f[1],f[0]])
                y=float((start-core.ego_position)@left)
                direction=-math.copysign(1.,y)*left if abs(y)>.05 else np.array(v['initial_heading_xy'])
            else:
                direction=velocity/np.linalg.norm(velocity)
            spec.update(mode='path',path_xy_m=[(start+d*direction).tolist() for d in (0.,30.,60.)],
                path_note='Continuous path from exact first-frame pose; no recorded future timing or spawned actor.')
        elif v['category']=='automobile' and v['parked']:
            # A nose-first parking exit uses only t0 heading/geometry, not
            # recorded future motion. Offer it only if it points toward the
            # existing ego corridor and its swept body clears parked peers.
            from closed_loop.simulation.geometry import body_polygon
            left=np.array([-core.ego_heading[1],core.ego_heading[0]])
            start=np.array(v['initial_xyz_m'][:2]);heading=np.array(v['initial_heading_xy'])
            delta=start-core.ego_position;x=float(delta@core.ego_heading);y=float(delta@left)
            lateral=float(heading@left)
            if not (-5.<x<30. and 3.<abs(y)<16. and y*lateral<-.5):continue
            distance=-y/lateral+1.
            if not 2.<distance<20.:continue
            path=np.array([start+d*heading for d in np.linspace(0.,distance,41)])
            obstacles=[body_polygon(w['initial_xyz_m'][:2],w['initial_heading_xy'],
                w['appearance']['length_m'],w['appearance']['width_m']) for w in core._roster
                if w['id']!=aid and w['category']=='automobile' and w['parked']]
            own=v['appearance']
            swept=[body_polygon(p,heading,own['length_m'],own['width_m']) for p in path]
            if any(body.intersects(o) and body.intersection(o).area>1e-6
                   for body in swept for o in obstacles):continue
            spec.update(mode='path',path_xy_m=path.tolist(),speed_ceiling_mps=max(3.,float(v['speed'])),
                path_note='Nose-first parking exit along original heading into existing road; swept body clears t0 parked peers. Stop before path end.')
        else:continue
        if pedestrian:
            spec.update(speed_ceiling_mps=max(2.2,float(v['speed'])),acceleration_limits_mps2=[-2.,1.])
            if spec['speed_ceiling_mps']>3.2:continue
        else:
            spec['motion_model']=SMOOTH_MODEL
        motions[aid]=spec
    return motions


def initial_context(source, dest, tier):
    source=Path(source).resolve();dest=Path(dest).resolve()
    dest.mkdir(parents=True,exist_ok=False);design=dest/'design';design.mkdir()
    cfg,case,geometry,record_path=load_source(source,tier)
    navigation_choice=None
    if record_path is not None:
        navigation_choice=_extend_initial_navigation(cfg,dest,record_path)
    speed=case.get('speed_presets_mps',{}).get(tier,cfg['scenario']['initial_speed_mps'])
    if isinstance(speed,dict):speed=speed['initial_speed_mps']
    scenario=copy.deepcopy(cfg['scenario'])
    scenario['background_traffic_version']=5
    cfg['scenario']['background_traffic_version']=5
    scenario.update(initial_speed_mps=float(speed),actor_control_enabled=False,
        composed_actor_plan_path=None,actor_intervention_plan_path=None,
        observation_view=None,observation_views=(),
        rear_traffic_context_enabled=False,rear_traffic_actor_id=None)
    core=create_interactive_env(InteractiveConfig(**scenario));core.reset()
    motions=supported_motion(core,geometry)
    positions,heads=core._npc_poses();f=core.ego_heading;left=np.array([-f[1],f[0]])
    actors=[]
    for i,v in enumerate(core._roster):
        delta=positions[i]-core.ego_position;x=float(delta@f);y=float(delta@left)
        if not (-30<=x<=70 and abs(y)<=40):continue
        if v['category']!='automobile' and not v.get('source_category','').startswith('human.pedestrian'):continue
        a=v['appearance']
        spec=motions.get(v['id']);pedestrian=v.get('source_category','').startswith('human.pedestrian')
        capabilities=[]
        if spec:
            if pedestrian:capabilities.append('pedestrian')
            elif spec['mode']=='path':capabilities.append('parking_exit' if v['parked'] else 'crossing')
            else:
                alignment=float(np.dot(v['initial_heading_xy'],core.ego_heading))
                capabilities.append('oncoming_encroachment' if alignment<0 else 'lane_contest')
                if alignment>0 and x<0 and abs(y)<1.8:capabilities.append('rear_following')
        actors.append({'actor_id':v['id'],'forward_m':x,'left_m':y,
            'speed_mps':float(core.npc_speed[i]),'heading_alignment':float(heads[i]@f),
            'category':v.get('source_category',v['category']),'capabilities':capabilities,
            'origin':v.get('conditioning',{}).get('origin','recorded'),
            'initial_visibility':v.get('conditioning',{}).get('initial_visibility'),
            'motion_mode':spec['mode'] if spec else None,
            **({'route_lateral_range_m':[min(float(v['offset']),float(spec.get('target_lateral_m',0.))),
                max(float(v['offset']),float(spec.get('target_lateral_m',0.)))],
                'route_lateral_range_frame':'offset from the supplied ego navigation reference; not displacement from current actor pose'}
               if spec and spec['mode']=='route_lateral' else {}),
            **({'native_lane_reference_available':bool(v.get('background_path_xy_m'))}
               if spec and spec['mode']=='route_lateral' else {}),
            **({'walking_path_editable':True} if spec and pedestrian else {}),
            **({'path_length_m':float(np.linalg.norm(np.diff(np.array(spec['path_xy_m']),axis=0),axis=1).sum()),
                'path_relative_waypoints_m':[[float((np.array(q)-core.ego_position)@f),float((np.array(q)-core.ego_position)@left)]
                  for q in np.array(spec['path_xy_m'])[np.unique(np.linspace(0,len(spec['path_xy_m'])-1,min(12,len(spec['path_xy_m']))).astype(int))]],
                'speed_ceiling_mps':spec.get('speed_ceiling_mps',max(14.,float(v['speed'])))} if spec and spec['mode']=='path' else {}),
            'dimensions_m':[float(a[k]) for k in ('length_m','width_m')],
            'selectable':bool(spec is not None)})
    actors.sort(key=lambda a:math.hypot(a['forward_m'],a['left_m']))
    for a in actors:
        closing=float(speed)-a['speed_mps']*a['heading_alignment']
        a['initial_relative_closing_speed_mps']=closing
        gap=a['forward_m']-(a['dimensions_m'][0]+4.6)/2
        a['initial_closing_time_s']=gap/closing if gap>0 and closing>.05 else None
        if 'path_relative_waypoints_m' in a:
            pts=a['path_relative_waypoints_m'];half_width=.95+a['dimensions_m'][1]/2
            a['path_enters_ego_corridor']=any(
                max(p[0],q[0])>=-2.3 and min(p[1],q[1])<=half_width and max(p[1],q[1])>=-half_width
                for p,q in zip(pts,pts[1:]))
    labels={a['actor_id']:f'N{i+1}' for i,a in enumerate(actors)}
    for a in actors:a['ws_label']=labels[a['actor_id']]
    cv2.imwrite(str(design/'first_frame_ws.jpg'),ws_frame(core,labels))
    bundle_path=Path(scenario['initial_bundle_path']);bundle=json.loads(bundle_path.read_text())
    image=Path(bundle['image']['path'])
    if not image.is_absolute():image=(bundle_path.parent/image).resolve()
    context={'candidate_id':core.initial['candidate_id'],'time_s':0.,
        'ego_speed_mps':float(speed),'duration_s':scenario['duration_s'],
        'duration_policy':{'source_duration_s':scenario['duration_s'],
            'source_is_fixed_cutoff':False,'max_duration_s':WS_MAX_DURATION_S,
            'recommended_observation_tail_s':1.,
            'navigation_remaining_m':float(core.route_s[-1]-core.ego_s),
            'instruction':'Complete the case within 10 seconds; source duration is not a minimum. Use nearby reachable conflicts within real path geometry.'},
        'nearby_vehicles':actors,'coordinates':'forward_m ahead; left_m positive LEFT, negative RIGHT of initial ego',
        'pedestrian_path_policy':'Reference paths and path_enters_ego_corridor describe source geometry only. '
            'Director may replace walking direction/path using walking_path_relative_waypoints_m; exact t0 pose/speed stay fixed.',
        'input_scope':'initial RGB and WS only; no prior plan, actor selection, or future states',
        'objective':'Maximum difficulty without solvability requirement; no deliberate ramming.'}
    from closed_loop.director.director_additions import optional_additions
    additions=optional_additions(core)
    context['optional_added_participants']=[a['context'] for a in additions]
    if navigation_choice:
        context['ego_navigation_extension']=navigation_choice
    write_json(design/'director_context.json',context)
    cfg['scenario']=scenario
    cfg['_ws_motion_options']=motions
    cfg['_ws_addition_candidates']=additions
    cfg['_ws_initial_frame']={'origin_xy_m':core.ego_position.tolist(),'forward_xy':f.tolist()}
    return cfg,context,image


def _route_length(points):
    points=np.asarray(points,float)
    return float(np.linalg.norm(np.diff(points[:,:2],axis=0),axis=1).sum())


def continue_recorded_navigation(recorded, continuation):
    """Keep the observed lane offset and heading before joining map geometry."""
    from shapely.geometry import LineString, Point
    recorded=np.asarray(recorded,float);mapped=np.asarray(continuation,float)
    line=LineString(mapped[:,:2]);station=float(line.project(Point(recorded[-1,:2])))
    arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(mapped[:,:2],axis=0),axis=1))]
    start=np.array([np.interp(station,arc,mapped[:,j]) for j in range(3)])
    offset=recorded[-1]-start
    # Lateral rig-to-centreline offset is removed over a driving distance,
    # never over the first two metres of the whole case.
    blend=15.
    distances=np.r_[np.arange(1.,line.length-station,1.),line.length-station]
    future=[]
    for ds in distances:
        if ds<1e-6:continue
        p=np.array([np.interp(station+ds,arc,mapped[:,j]) for j in range(3)])
        u=min(1.,ds/blend);p+=offset*(1.-u*u*(3.-2.*u))
        if np.linalg.norm(p[:2]-(future[-1][:2] if future else recorded[-1,:2]))>.02:future.append(p)
    return np.vstack((recorded,future)) if future else recorded


def _extend_initial_navigation(cfg,dest,record_path):
    """Keep source speed and use directed map geometry when the clip route is short."""
    source_bundle_path=Path(cfg['scenario']['initial_bundle_path']).resolve()
    bundle=json.loads(source_bundle_path.read_text())
    nav_path=Path(bundle['navigation_path'])
    if not nav_path.is_absolute():nav_path=(source_bundle_path.parent/nav_path).resolve()
    navigation=json.loads(nav_path.read_text())
    state=json.loads(Path(bundle['state_path'] if Path(bundle['state_path']).is_absolute()
        else source_bundle_path.parent/bundle['state_path']).read_text())
    original_length=_route_length(navigation['positions_xyz_m'])
    speed=float(state['ego']['speed_mps'])
    source_duration=float(cfg['scenario']['duration_s'])
    required=speed*(source_duration+1.5)+4.
    if original_length>=required:
        return {'source':'recorded','length_m':original_length,'initial_speed_mps':speed}

    from closed_loop.scenes.waymo_intersection_proposals import navigation_options
    options=navigation_options(record_path.parent,state)
    choices=[o for o in options if o['length_m']>original_length+1e-6]
    if not choices:
        return {'source':'recorded','length_m':original_length,'initial_speed_mps':speed,
            'note':'No directed map continuation was available; source speed remains unchanged.'}
    chosen=max(choices,key=lambda o:o['length_m'])
    continued=continue_recorded_navigation(navigation['positions_xyz_m'],chosen['positions_xyz_m'])
    runtime_dir=Path(dest)/'initial_scene_runtime';runtime_dir.mkdir()
    runtime_navigation=runtime_dir/'navigation.json'
    write_json(runtime_navigation,{'positions_xyz_m':continued.tolist(),
        'source':'directed Waymo HD-map continuation','navigation_option_id':chosen['id']})
    runtime_bundle=copy.deepcopy(bundle)
    for key in ('state_path','navigation_path','map_geometry_path','map_tables_dir','source_scene_state_path'):
        value=runtime_bundle.get(key)
        if value:
            path=Path(value)
            if not path.is_absolute():path=(source_bundle_path.parent/path).resolve()
            runtime_bundle[key]=str(path)
    image=runtime_bundle.get('image',{}).get('path')
    if image:
        image=Path(image)
        if not image.is_absolute():image=(source_bundle_path.parent/image).resolve()
        runtime_bundle['image']['path']=str(image)
    runtime_bundle['navigation_path']=str(runtime_navigation.resolve())
    runtime_bundle['navigation_sha256']=hashlib.sha256(runtime_navigation.read_bytes()).hexdigest()
    runtime_bundle_path=runtime_dir/'bundle.json';write_json(runtime_bundle_path,runtime_bundle)
    cfg['scenario']['initial_bundle_path']=str(runtime_bundle_path.resolve())
    return {'source':'directed Waymo HD-map continuation','option_id':chosen['id'],
        'recorded_length_m':original_length,'length_m':_route_length(continued),
        'recorded_prefix_preserved':True,
        'initial_speed_mps':speed,'required_for_source_duration_m':required}


def validate_plan(plan,context):
    if plan.get('candidate_id')!=context['candidate_id']:raise ValueError('Director changed source frame')
    decision=plan.get('decision','generate')
    if decision=='skip':
        if not isinstance(plan.get('skip_reason'),str) or not plan['skip_reason'].strip():
            raise ValueError('skip decision needs a concise reason')
        if plan.get('actor_instructions',[]):raise ValueError('skipped case cannot contain actor instructions')
        return plan
    if decision!='generate':raise ValueError('decision must be generate or skip')
    if 'duration_s' in plan:
        director_duration(plan,context['duration_s'])
    available={a['actor_id']:a for a in context['nearby_vehicles']+context.get('optional_added_participants',[]) if a['selectable']}
    instructions=plan.get('actor_instructions',[])
    if not instructions:raise ValueError('select an actor or return decision=skip')
    if len({a['actor_id'] for a in instructions})!=len(instructions):raise ValueError('duplicate actor')
    for a in instructions:
        if a['actor_id'] not in available:raise ValueError('not a supplied selectable participant: '+a['actor_id'])
        if not isinstance(a.get('instruction'),str) or not a['instruction'].strip():raise ValueError('empty actor instruction')
        delay=a.get('perception_delay_s')
        if (isinstance(delay,bool) or not isinstance(delay,(int,float)) or not 0<=delay<=1.5
                or delay and 'rear_following' not in available[a['actor_id']].get('capabilities',[])):
            # This optional timing hint does not define the actor's maneuver.
            # Ignore a misplaced value instead of discarding a usable case.
            a.pop('perception_delay_s',None)
        if 'walking_path_relative_waypoints_m' in a:
            walking=a['walking_path_relative_waypoints_m']
            if walking is None or isinstance(walking,list) and not walking:
                a.pop('walking_path_relative_waypoints_m')
                continue
            actor=available[a['actor_id']]
            if 'pedestrian' not in actor.get('capabilities',[]):
                raise ValueError('walking path changes apply only to pedestrians: '+a['actor_id'])
            points=np.asarray(walking,float)
            if points.ndim!=2 or points.shape[1]!=2 or len(points)<2 or not np.isfinite(points).all():
                raise ValueError('walking path needs at least two finite [forward, left] destinations')
            path=np.vstack(([actor['forward_m'],actor['left_m']],points))
            if np.any(np.linalg.norm(np.diff(path,axis=0),axis=1)<1e-7):
                raise ValueError('walking destinations must advance from the initial position')
    for key in ('title','director_summary','scene_prompt','coordination'):
        if not isinstance(plan.get(key),str) or not plan[key].strip():raise ValueError('missing '+key)
    return plan


def director_duration(plan,source_duration):
    requested=plan.get('duration_s',min(source_duration,WS_MAX_DURATION_S))
    if (isinstance(requested,bool) or not isinstance(requested,(int,float)) or
            not math.isfinite(requested) or requested<=0):
        raise ValueError('Director duration_s must be finite and positive')
    return min(float(requested),WS_MAX_DURATION_S)


def design_from_first_frame(source,dest,*,tier='hard',requirements='',model='claude-opus-5-5',event_balance=None,config_prefix=None):
    cfg,context,rgb=initial_context(source,dest,tier)
    if requirements:context['user_scene_requirements']=requirements
    system_prompt=DIRECTOR_PROMPT+OUTPUT_FIELD_CONTRACT
    if event_balance is not None:
        from closed_loop.director.event_balance import scene_event_feedback
        context['event_balance_feedback']=scene_event_feedback(event_balance,context)
        if event_balance.get('interaction_factor_request',{}).get('requested'):
            from closed_loop.compatibility.adv_actor import assignment_options
            context['harness_actor_candidates']=assignment_options(context)
        write_json(Path(dest)/'design/director_context.json',context)
    dest=Path(dest).resolve();design=dest/'design'
    if config_prefix is None:
        config_prefix='DRIVING'
    client=VLMDrivingAgent(model=model,config_prefix=config_prefix)
    import os
    references=Path(os.environ.get('DRIVEVERSE_DIRECTOR_REFERENCES') or Path(__file__).resolve().parents[2]/'assets/director_references')
    examples=json.loads((references/'examples.json').read_text())
    content=[{'type':'text','text':'REFERENCE EXAMPLES ONLY — other scenes, not the current case. '
        'Learn the conflict mechanisms and temporal development; do not copy source actors or timelines.\n'
        +json.dumps(examples,ensure_ascii=False)}]
    for name in examples['storyboards']:
        content.append({'type':'image_url','image_url':{'url':'data:image/jpeg;base64,'
            +base64.b64encode((references/name).read_bytes()).decode()}})
    content.append({'type':'text','text':'CURRENT CASE — design only from this context and the two images '
        'that follow (current front RGB, then current WS).\n'+json.dumps(context,ensure_ascii=False)})
    for p in (rgb,design/'first_frame_ws.jpg'):
        content.append({'type':'image_url','image_url':{'url':'data:image/jpeg;base64,'+base64.b64encode(p.read_bytes()).decode()}})
    messages=[{'role':'system','content':system_prompt},{'role':'user','content':content}]
    payload=({'model':client.model,'messages':messages,'stream':False,'max_tokens':6000}
             if client.api_format=='chat' else _responses_payload(messages,client.model,'low','message_array'))
    if client.api_format=='responses':payload['max_output_tokens']=6000
    from closed_loop.runtime.api_roles import complete_user_instructions
    if os.environ.get(config_prefix+'_REPEAT_SYSTEM_IN_USER') == '1':
        payload=complete_user_instructions(payload)
    request_record={'model':client.model,'system':system_prompt,'reference_examples':examples,'context':context}
    write_json(design/'director_request.json',request_record)
    # Correct an ID or participant-specific field once on the same frozen frame.
    # This is a protocol correction, not a difficulty re-design or new gate.
    import time
    started=time.perf_counter()
    for attempt in range(2):
        response=_post_json(client.endpoint,payload,client.api_key,client.timeout_s,timeout_retries=0)
        write_json(design/f'director_raw_response_{attempt:02d}.json',response)
        plan=_json_content(_extract_chat_content(response,client.api_format))
        try:
            plan=validate_plan(plan,context)
            break
        except ValueError as error:
            write_json(design/f'director_validation_error_{attempt:02d}.json',{'error':str(error)})
            identity_error=(str(error).startswith('not a supplied selectable participant:')
                            or str(error)=='Director changed source frame')
            walking_error=str(error).startswith('walking path changes apply only to pedestrians:')
            if attempt or not (identity_error or walking_error):raise
            if identity_error:write_json(design/'director_invalid_identity_response.json',response)
            available=[a['actor_id'] for a in context['nearby_vehicles']+context.get('optional_added_participants',[]) if a['selectable']]
            correction=('The first frame has not advanced. Your response failed validation: '+str(error)+
                '. Return the complete plan again for candidate_id='+context['candidate_id']+
                '. Use only these exact selectable participant IDs: '+json.dumps(available)+
                '. Preserve your design intent; do not invent identifiers. '
                'walking_path_relative_waypoints_m is only for pedestrian route changes. '
                'For vehicles omit this field and express the maneuver in instruction using '
                'the supplied vehicle motion options. Do not move or replace participants. '
                'Previous response: '+json.dumps(plan,ensure_ascii=False))
            if client.api_format=='chat':payload['messages'].append(dict(role='user',content=correction))
            else:payload['input'].append(dict(role='user',content=[dict(type='input_text',text=correction)]))
    write_json(design/'director_timing.json',{'api_latency_s':time.perf_counter()-started})
    write_json(design/'director_response.json',response)
    if plan.get('decision','generate')=='skip':
        plan.update(model_called=True,model_requested=client.model,model_returned=response.get('model'),
            generation_mode='first_frame_free_pressure',solvability_required=False)
        write_json(design/'director_plan.json',plan)
        raise RecommendationSkipped(plan['skip_reason'])
    plan.update(model_called=True,model_requested=client.model,model_returned=response.get('model'),
        generation_mode='first_frame_free_pressure',solvability_required=False)
    return compile_director_plan(cfg,context,plan,source,dest)


def recover_saved_design(source,dest):
    """Compile a saved reply after a local parsing fix, without a new API call."""
    dest=Path(dest).resolve()
    if (dest/'ws_run').exists():raise ValueError('rollout already started; preserve its executed controls')
    with tempfile.TemporaryDirectory() as tmp:
        cfg,context,_=initial_context(source,Path(tmp)/'context','hard')
    saved=json.loads((dest/'design/director_context.json').read_text())
    if saved!=context:raise ValueError('source context changed since saved Director response')
    response=json.loads((dest/'design/director_response.json').read_text())
    request=json.loads((dest/'design/director_request.json').read_text())
    plan=validate_plan(_json_content(_extract_chat_content(response,'chat')),context)
    if plan.get('decision','generate')=='skip':
        raise RecommendationSkipped(plan['skip_reason'])
    plan.update(model_called=True,model_requested=request['model'],model_returned=response.get('model'),
        generation_mode='first_frame_free_pressure',solvability_required=False,
        recovered_saved_response=True)
    return compile_director_plan(cfg,context,plan,source,dest)


def compile_director_plan(cfg,context,plan,source,dest):
    from closed_loop.simulation.timing import configure_generation, ACTOR_PERIOD_S
    configure_generation(cfg)
    dest=Path(dest).resolve();design=dest/'design'
    source_duration=cfg['scenario']['duration_s'];dt=cfg['scenario']['dt_s']
    requested=director_duration(plan,source_duration)
    steps=math.ceil(requested/dt-1e-7)
    duration=min(steps*dt,WS_MAX_DURATION_S)
    cfg['scenario']['duration_s']=duration
    plan['duration_s']=duration
    write_json(dest/'timing.json',{'source_duration_s':source_duration,
        'director_requested_duration_s':requested,'effective_duration_s':duration,
        'max_steps':steps,'control_period_s':dt})
    write_json(design/'director_plan.json',plan)
    motions=cfg.pop('_ws_motion_options')
    additions=cfg.pop('_ws_addition_candidates',[])
    selected={a['actor_id'] for a in plan['actor_instructions']}
    from closed_loop.director.director_additions import materialize_selected
    materialize_selected(cfg,additions,selected,dest)
    motions.update({a['actor']['actor_id']:a['motion'] for a in additions if a['actor']['actor_id'] in selected})
    frame=cfg.pop('_ws_initial_frame',None)
    candidates={a['actor_id']:a for a in context['nearby_vehicles']+context.get('optional_added_participants',[])}
    rear_followers={}
    for a in plan['actor_instructions']:
        v=candidates[a['actor_id']]
        if 'walking_path_relative_waypoints_m' in a:
            motion=motions[a['actor_id']]
            f=np.asarray(frame['forward_xy']);left=np.array([-f[1],f[0]])
            destinations=np.asarray(a['walking_path_relative_waypoints_m'],float)
            world=np.asarray(frame['origin_xy_m'])+destinations[:,0,None]*f+destinations[:,1,None]*left
            path=np.vstack((motion['path_xy_m'][0],world))
            xyz=motion.pop('path_xyz_m',None)
            motion.update(path_xy_m=path.tolist(),
                path_note='Director-authored pedestrian walking path; exact t0 pose/speed preserved. '
                    'Turn and cross along this path; control speed/waiting, lateral_speed_mps=0. Stop before path end.')
            if xyz is not None:
                motion['path_xyz_m']=np.column_stack((path,np.full(len(path),xyz[0][2]))).tolist()
        if 'rear_following' in v['capabilities']:
            rear_followers[a['actor_id']]={'role':'rear_following',
                'initial_speed_mps':v['speed_mps'],'initial_ego_speed_mps':context['ego_speed_mps'],
                'initial_bumper_gap_m':max(0.,-v['forward_m']-(v['dimensions_m'][0]+4.6)/2),
                'objective':'Maintain initial speed/gap; delayed reaction to lead braking; never accelerate to close on ego.'}
    composition={'schema_version':'recorded.actor_composition.v1','case_type':'free_pressure',
        'candidate_id':context['candidate_id'],'duration_s':cfg['scenario']['duration_s'],
        'actors':[{**motions[a['actor_id']],'event':'free_pressure',
            'instruction':a['instruction']} for a in plan['actor_instructions']]}
    write_json(dest/'actor_composition.json',composition)
    cfg['scenario'].update(actor_control_enabled=True,actor_control_inject_if_missing=False,
        composed_actor_plan_path=str(dest/'actor_composition.json'),benchmark_continue_after_collision=True,
        ego_motion_model=SMOOTH_MODEL,background_traffic_version=5)
    cfg['actor_agent']={'enabled':True,'settings':{'experiment_brief':plan,'horizon_s':ACTOR_PERIOD_S,
        'rear_followers':rear_followers,
        'rear_delays_s':{a['actor_id']:(.7 if a.get('perception_delay_s') is None else a['perception_delay_s']) for a in plan['actor_instructions'] if a['actor_id'] in rear_followers}}}
    cfg.setdefault('output',{}).update(video=False,max_steps=math.ceil(cfg['scenario']['duration_s']/cfg['scenario']['dt_s']))
    write_json(dest/'config.json',cfg)
    write_json(dest/'source_design.json',{'directory':str(Path(source).resolve()),
        'source_case_id':Path(source).name,'initial_bundle_path':cfg['scenario']['initial_bundle_path'],
        'bundle_sha256':hashlib.sha256(Path(cfg['scenario']['initial_bundle_path']).read_bytes()).hexdigest(),
        'source_modified':False,'old_actor_selection_used':False,'old_plan_used':False})
    print('Director selected',[(a['actor_id'],a['instruction']) for a in plan['actor_instructions']],flush=True)
    return cfg
