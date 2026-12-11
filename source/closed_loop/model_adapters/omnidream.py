"""Bridge a colleague's model session into the stable file-based WM contract.

No Omnidream repository-specific model class/checkpoint layout is assumed.
The supplied model_factory(settings) loads it once and returns a session with
reset(context), render_current(request)->RGB uint8 ndarray, and close().
"""
from __future__ import annotations
import importlib
from pathlib import Path
import cv2
import numpy as np
from closed_loop.model_adapters.backends import frame_result


class OmnidreamBackend:
    def __init__(self,settings):
        factory_spec=settings.get('model_factory')
        if not factory_spec or ':' not in factory_spec:
            raise ValueError('set settings.model_factory to the real Omnidream integration module:factory')
        module,factory=factory_spec.split(':',1)
        self.model=getattr(importlib.import_module(module),factory)(settings)
        for method in ('reset','render_current','close'):
            if not callable(getattr(self.model,method,None)):
                raise ValueError(f'Omnidream session must implement {method}()')
        self.name=settings.get('backend_name','omnidream-single-stream')
    def reset(self,context):
        self.episode_id=context['episode_id'];self.model.reset(context)
        return {'schema_version':'world_model.ready.v1','backend_name':self.name,
                'generated':True,'views':['front_wide']}
    def generate(self,request):
        if request['episode_id']!=self.episode_id:raise ValueError('wrong Omnidream model session')
        image=self.model.render_current(request)
        shape=(*request['output_shape_hw'],3)
        if not isinstance(image,np.ndarray) or image.dtype!=np.uint8 or image.shape!=shape:
            raise ValueError(f'render_current must return RGB uint8 {shape}; no implicit resizing or frame selection')
        path=Path(request['output_dir'])/'omnidream_front.png'
        if not cv2.imwrite(str(path),cv2.cvtColor(image,cv2.COLOR_RGB2BGR)):
            raise RuntimeError('could not write model frame')
        return frame_result(request,path,backend_name=self.name,generated=True)
    def close(self):self.model.close()


def create_backend(settings):return OmnidreamBackend(settings)
