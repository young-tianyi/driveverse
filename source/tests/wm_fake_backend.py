"""Fault-injecting worker fixture; not a learned model or production plugin."""
import time
import os
from pathlib import Path
import cv2
import numpy as np
from closed_loop.model_adapters.backends import frame_result


class FakeBackend:
    def __init__(self,settings):
        self.settings=settings
        print('model load diagnostic on redirected stdout')
        os.write(1,b'native model diagnostic on fd 1\n')
    def reset(self,context):
        self.episode=context['episode_id'];self.calls=0
        return {'schema_version':'world_model.ready.v1','backend_name':'fake-test-model','views':['front_wide'],'generated':True}
    def generate(self,request):
        self.calls+=1
        mode=self.settings.get('mode')
        if mode=='timeout':time.sleep(2)
        if mode=='fail_after_initial' and self.calls>1:raise ValueError('injected generation failure')
        image=cv2.imread(request['conditions'][-1]['rgb_path'])
        image=255-image
        if mode=='wrong_shape':image=image[:100]
        path=Path(request['output_dir'])/'fake.png';cv2.imwrite(str(path),image)
        result=frame_result(request,path,backend_name='fake-test-model',generated=True)
        if mode=='stale':result['observation_id']='wrong-id'
        if mode=='future':result['time_s']+=.1
        if mode=='outside':result['image_path']=request['conditions'][-1]['rgb_path']
        if mode=='wrong_view':result['view']='rear_left'
        return result
    def close(self):pass


def create_backend(settings):return FakeBackend(settings)


class FakeModelSession:
    def reset(self,context):self.episode=context['episode_id']
    def render_current(self,request):
        image=cv2.imread(request['conditions'][-1]['rgb_path'])
        return cv2.cvtColor(255-image,cv2.COLOR_BGR2RGB)
    def close(self):pass


def load_model(settings):return FakeModelSession()
