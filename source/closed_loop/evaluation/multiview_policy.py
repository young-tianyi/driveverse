"""Real Astra driving from synchronized RGB cameras; no Actor state input."""
import base64
import copy
from io import BytesIO
from pathlib import Path

from PIL import Image

from closed_loop.agents.vlm_driving_agent import VLMDrivingAgent,SYSTEM_PROMPT


class AstraMultiViewPolicy:
    diagnostic=False
    def __init__(self,settings=None):self.settings=settings or {}

    def reset(self,metadata):
        self.agent=VLMDrivingAgent(model=self.settings.get('model','gpt-6-astra'),
            log_dir=Path(metadata['output_dir'])/'policy_calls',config_prefix=self.settings.get('config_prefix','DRIVING'))
        # Clear-road target follows this episode's initial speed instead of the
        # legacy single-camera client's low-speed 7 m/s default.
        self.agent.system_prompt=SYSTEM_PROMPT.replace('Aim for roughly 7 m/s when the visible road is clear.',
            'Use navigation.target_speed_mps when present; otherwise maintain the initial Ego speed when the visible road is clear.')
        public=copy.deepcopy(metadata);public['schema_version']='driving.interface.v1'
        public.pop('output_dir',None)
        for camera in public['cameras'].values():camera.pop('source_image_path',None)
        self.agent.reset(public)
        self.initial_speed=None

    def act(self,observation):
        if self.initial_speed is None:self.initial_speed=observation.ego['speed_mps']
        images={};calibration={}
        for name,view in observation.views.items():
            output=BytesIO()
            with Image.open(view['image_path']) as image:image.convert('RGB').save(output,format='JPEG',quality=95)
            images[name]=dict(encoding='jpeg_base64',data=base64.b64encode(output.getvalue()).decode('ascii'))
            calibration[name]={key:copy.deepcopy(view[key]) for key in ('time_s','intrinsics','sensor_to_ego')}
        navigation=copy.deepcopy(observation.navigation)
        navigation.setdefault('target_speed_mps',self.initial_speed)
        self.agent.interface['control_period_s']=observation.control_period_s
        return self.agent.act(dict(schema_version='driving.observation.v1',
            observation_id=observation.observation_id,time_s=observation.time_s,
            control_period_s=observation.control_period_s,ego=copy.deepcopy(observation.ego),
            navigation=navigation,cameras=calibration,images=images))

    def close(self):pass


def create_policy(settings):return AstraMultiViewPolicy(settings)
