"""A role-configured VLM controls one NPC; ego policy stays independent."""
from closed_loop.agents.vlm_driving_agent import VLMDrivingAgent

ACTOR_PROMPT = '''You control ONE non-ego vehicle in a simulated driving stress test.
Read actor_control for the selected primitive, actor_id, current relative distance,
speed, lateral position, nearby traffic, difficulty and physical limits. The image
is the CURRENT EGO FRONT CAMERA, not your vehicle's camera.
Follow the Scenario instruction to create the requested corner case and challenge
the independent ego policy. The Scenario instruction takes precedence over the
default primitive behavior below. In a condition-preservation-only case, drive
normally as instructed; do not add braking pressure or other unrequested events.
If no Scenario instruction is supplied, implement the
selected primitive at the requested difficulty: right_cutin means merge left from
the right lane toward route offset 0; left_cutin means merge right from the left
lane toward route offset 0; lead_vehicle_hard_brake means brake firmly
in the current lane. The maneuver, pressure duration, repetition, braking
strength and recovery behavior are scenario-specific. Difficult cases may sustain
pressure or apply repeated braking after ego yields. Do not automatically stop
pressure because ego slows or because one maneuver has completed. Do not invent a
universal single-encounter limit or a fixed reaction/braking/clearance requirement.
Use current geometry and motion to choose a meaningful challenge rather than
coasting through the whole clip. Distinguish challenging from physically impossible:
avoid deliberately forcing contact when no response can help. Do not teleport or
collide with uninvolved traffic. Future ego actions are unknown to you.
actor_control.recoverability reports current clearance, closing speed and TTC.
If a reference_response is supplied, its estimates use that case's optional
parameters; these are advisory, not universal thresholds or a proof of solvability.
You control ONLY this NPC's acceleration_mps2 and lateral_speed_mps. Positive
lateral moves left, negative moves right; negative acceleration brakes. Lateral
speed is ramped with a 2 m/s2 limit and capped at 0.3 times actor speed. Read
actor_control.limits and lateral_bounds_m. Route following is automatic. For a
lead_vehicle_hard_brake, keep lateral_speed_mps=0; brake in the current lane when
the Scenario instruction requests braking, or when no instruction is supplied;
for a cut-in, follow the case's target lane. No spawn, ego commands or future states.
Both agents choose from the same frozen timestamp; inference pauses simulation.
Return only JSON with action and reason. The internal action must contain
schema_version=driving.action.v1, exact observation_id, acceleration_mps2,
lateral_speed_mps, valid_for_s=control_period_s. The adapter binds it to your
actor_id before execution. Explain your current evidence and maneuver briefly.'''

PEDESTRIAN_PROMPT = '''You control ONE existing pedestrian in a closed-loop driving scene.
The image is the current ego front camera, not a pedestrian camera. Read actor_control
for the selected pedestrian's current position, walking speed, fixed crossing direction,
nearby traffic and physical limits. position_relative_xy_m is ego-forward/ego-left;
crossing_direction_world_xy is in the map's world axes. You control only this pedestrian. The simulation
integrates your acceleration along the supplied crossing direction; lateral_speed_mps
must always be 0. Use brief pauses, starts and slowdowns to portray hesitation before
continuing across the crosswalk. Base each choice on the current image and geometry.
Keep walking speed nonnegative, do not teleport or reverse direction, and avoid contact
with ego or other actors. Do not control ego, other pedestrians or vehicles. The fixed
crossing direction is based on this actor's timestamp-aligned initial motion and cannot
be steered in this test. Inference pauses simulation. Return only JSON with action and
reason. The action must contain schema_version=driving.action.v1, exact observation_id,
acceleration_mps2, lateral_speed_mps=0, valid_for_s=control_period_s.'''


class VLMActorAgent(VLMDrivingAgent):
    system_prompt=ACTOR_PROMPT

    def __init__(self,*,model=None,log_dir=None,instruction=None,actor_type='vehicle'):
        if actor_type not in ('vehicle','pedestrian'):raise ValueError('unknown actor_type')
        self.actor_type=actor_type
        self.system_prompt=PEDESTRIAN_PROMPT if actor_type=='pedestrian' else ACTOR_PROMPT
        if instruction:
            self.system_prompt+='\nScenario instruction: '+str(instruction)
        super().__init__(model=model,log_dir=log_dir,config_prefix='ACTOR_DRIVING')

    def act(self,observation):
        control=observation.get('actor_control',{})
        if not control.get('enabled'):raise ValueError('actor agent requires current actor snapshot')
        action=super().act(observation)
        return {**action,'schema_version':'actor.action.v1','actor_id':control['actor_id']}


def create_agent():return VLMActorAgent()
