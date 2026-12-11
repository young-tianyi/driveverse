"""Front-camera boundary for a development driving policy (for example SimWAM).

The model lives behind a local factory or POST /reset, /act service. Model-native
waypoints/steering must be converted by that service; they are not lateral speed.
"""
import copy
from benchmark_interfaces import load_adapter
from closed_loop.agents.driving_contract import ACTION_SCHEMA

INTERFACE_FIELDS=('schema_version','episode_id','observation_schema','action_schema',
    'control_period_s','physics_period_s','clock','action_semantics','limits',
    'route_tracking','coordinate_frames','cameras','observation_backend','navigation_static')
OBSERVATION_FIELDS=('schema_version','observation_id','episode_id','time_s',
    'control_period_s','coordinate_frames','navigation','camera','image_view',
    'image_jpeg_base64','observation_backend')


class DevelopmentPolicy:
    def __init__(self,policy,*,name='simwam',revision='unspecified'):
        self.policy=policy
        self.policy_metadata=dict(name=name,revision=revision,
            input='current front RGB + speed + navigation + calibration; no privileged objects or plans')

    def reset(self,metadata):
        self.interface={k:copy.deepcopy(metadata[k]) for k in INTERFACE_FIELDS if k in metadata}
        self.policy.reset(self.interface)

    def act(self,observation):
        public={k:copy.deepcopy(observation[k]) for k in OBSERVATION_FIELDS if k in observation}
        if not public.get('image_jpeg_base64'):
            raise ValueError('development policy requires a current front frame')
        public['ego']={'speed_mps':float(observation['ego']['speed_mps'])}
        if getattr(self.policy,'requires_ego_pose',False) is True:
            from closed_loop.model_adapters.simwam_development import OWN_FIELDS
            public['ego']={k:copy.deepcopy(observation['ego'][k]) for k in OWN_FIELDS}
            public['executed_motion_history']=copy.deepcopy(observation.get('executed_motion_history',[]))
        response=self.policy.act(public)
        action=copy.deepcopy(response.get('action',response))
        # The existing AgentRunner validates IDs, timing, finite values and units.
        if action.get('schema_version')!=ACTION_SCHEMA:
            raise ValueError('policy service must adapt its output to driving.action.v1')
        return action

    def record_execution(self,observation,info):
        callback=getattr(self.policy,'record_execution',None)
        if callback:
            fields=('requested_action','applied_action','clipped','control_period_s',
                'executed_duration_s','observed_lateral_speed_mps','lateral_boundary_hit')
            receipt=info['execution_receipt']
            return callback(observation,{'execution_receipt':{k:copy.deepcopy(receipt[k]) for k in fields if k in receipt}})

    def close(self):
        callback=getattr(self.policy,'close',None)
        if callback:callback()


def create_policy(settings):
    if settings.get('url'):
        from examples.http_policy_agent import HTTPPolicyAgent
        policy=HTTPPolicyAgent(settings['url'],settings.get('timeout_s',120))
    else:
        policy=load_adapter(settings)
    # Never forward bind_environment: SimWAM receives the public camera boundary.
    default_name='http-policy' if settings.get('url') else settings['factory']
    return DevelopmentPolicy(policy,name=settings.get('name',default_name),
        revision=settings.get('revision','unspecified'))


def generated_environment(scenario,wm_config,directory):
    """Use a saved case's runtime unchanged, including single-NPC legacy cases."""
    from closed_loop.simulation.environment import GeneratedDrivingEnv

    class CameraEnvironment(GeneratedDrivingEnv):
        def interface_metadata(self):
            value=super().interface_metadata()
            value['navigation_static']={'xy_m':self.core.route[:,:2].tolist(),'s_m':self.core.route_s.tolist()}
            return value

        def ego_observation(self,observation):
            value=copy.deepcopy(observation)
            value['executed_motion_history']=[{'time_s':r['time_s'],'ego':copy.deepcopy(r['state']['ego'])}
                for r in self.history[-12:]]
            return value

        def step(self,action,*,actor_action=None):
            observation,reward,terminated,truncated,info=super().step(action,actor_action)
            return self.ego_observation(observation),reward,terminated,truncated,info

    return CameraEnvironment(scenario,wm_config,directory)


def camera_environment(scenario,directory,*,ego_view='front_geometry',wm_config=None):
    """Share one causal core with WS actors and an optional generated RGB camera."""
    from closed_loop.simulation.world_scenario import WorldScenarioEnv
    from closed_loop.simulation.environment import GeneratedDrivingEnv

    class DevelopmentCameraEnv(WorldScenarioEnv):
        def __init__(self):
            super().__init__(scenario,directory,ego_view='front_geometry')
            self.camera_env=None
            self.ego_input_description='development policy: current geometric FRONT only; no objects/plans'
            if wm_config is not None:
                camera=GeneratedDrivingEnv(scenario,wm_config,directory)
                camera.core=self.core;camera.config=self.config
                self.camera_env=camera
                self.ego_input_description='development policy: current generated FRONT RGB only; no objects/plans'

        def reset(self):
            if self.camera_env is None:return super().reset()
            self.camera_env.reset()
            self._capture(self.core)
            return self.observe(),self.info()

        def ego_interface_metadata(self):
            value=self.camera_env.interface_metadata() if self.camera_env else super().ego_interface_metadata()
            if not self.camera_env:value['cameras']={'front_wide':copy.deepcopy(self.front_renderer.camera)}
            value['navigation_static']={'xy_m':self.core.route[:,:2].tolist(),'s_m':self.core.route_s.tolist()}
            return value

        def ego_observation(self,observation):
            if self.camera_env:
                value=self.camera_env.observe()
                value['executed_motion_history']=[{'time_s':r['time_s'],'ego':copy.deepcopy(r['ego'])}
                    for r in self.samples[-12:]]
                return value
            # A driving model consumes a single calibrated current frame, not
            # the three-panel, time-labelled montage used in the VLM prompt.
            value={k:copy.deepcopy(observation[k]) for k in (
                'schema_version','observation_id','episode_id','time_s','control_period_s',
                'ego','coordinate_frames','navigation')}
            value.update(image=self.front_renderer.render(self.core),image_view='front_wide',
                camera=copy.deepcopy(self.front_renderer.camera),
                observation_backend={'name':'cpu_ws_front_geometry','generated':False})
            return value

        def step(self,action,*,actor_action=None):
            if self.camera_env is None:return super().step(action,actor_action=actor_action)
            def capture(core):
                self._capture(core);self.camera_env._capture()
            self.core.step(action,actor_action=actor_action,on_physics_step=capture)
            self._capture(self.core);self.cache=None;self.camera_env.cache=None
            # Generate the post-action image even on the terminal step. Without
            # this the last executed interval has no RGB feedback or video.
            self.camera_env.observe()
            observation=self.observe()
            observation['executed_motion_history']=[{'time_s':r['time_s'],'ego':copy.deepcopy(r['ego'])}
                for r in self.samples[-12:]]
            return observation,0.,self.core.terminated,self.core.truncated,self.info()

        def close(self):
            try:
                if self.camera_env:self.camera_env.close()
            finally:super().close()

    return DevelopmentCameraEnv()
