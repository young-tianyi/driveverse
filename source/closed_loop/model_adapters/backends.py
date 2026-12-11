"""CPU-only contract backend; it deliberately is not a learned world model."""
from __future__ import annotations
from pathlib import Path
import shutil

REQUEST_SCHEMA='world_model.request.v1'
FRAME_SCHEMA='world_model.frame.v1'


def frame_result(request, image_path, *, backend_name, generated=True):
    return {'schema_version':FRAME_SCHEMA,'episode_id':request['episode_id'],
            'observation_id':request['observation_id'],'time_s':request['time_s'],
            'view':request['view'],'image_path':str(Path(image_path).resolve()),
            'backend_name':backend_name,'generated':generated}


class IdentityBackend:
    def reset(self, context):
        self.episode_id=context['episode_id']
        return {'schema_version':'world_model.ready.v1','backend_name':'identity-contract-test',
                'views':['front_wide'],'generated':False}
    def generate(self, request):
        if request['schema_version'] != REQUEST_SCHEMA or request['episode_id'] != self.episode_id:
            raise ValueError('request does not belong to the active episode')
        path=Path(request['output_dir'])/'frame.png'
        shutil.copyfile(request['conditions'][-1]['rgb_path'],path)
        return frame_result(request,path,backend_name='identity-contract-test',generated=False)
    def close(self):pass


def create_identity_backend(settings):return IdentityBackend()
