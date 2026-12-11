"""Official Ludus FTheta map/box conditioning using only executed online states."""
from __future__ import annotations
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation


class ClipGTHDMap:
    def __init__(self,scene,device,width,height):
        import torch
        from ludus_renderer import load_scene,LudusCudaTimestampedContext,MutableObjectSceneBuffer
        self.torch=torch;self.device=torch.device(device);self.width=width;self.height=height
        self.loaded=load_scene(scene['initial_bundle']['archive_path'],device=self.device,
            target_resolution=(width,height),include_ego_trajectory=False,include_ego_obstacle=False,
            include_dynamic_obstacles=False,simplify_dual_lane_lines=False)
        self.context=LudusCudaTimestampedContext(device=self.device)
        self.context.set_depth_scaling(True);self.context.set_msaa_samples(4)
        self.context.set_max_tessellation_levels(cube=0)
        self.camera_name=next(name for name in self.loaded.camera_name_to_id
                             if name.replace(':','_')=='camera_front_wide_120fov')
        self.camera_id=self.loaded.camera_name_to_id[self.camera_name]
        self.context.upload_cameras(self.loaded.cameras)
        sid=self.context.upload_scene(self.loaded.timestamped_scene)
        self.objects=MutableObjectSceneBuffer(self.context,sid,self.loaded.timestamped_scene,device=self.device)
        self.sensor_to_rig=self.loaded.sensor_to_rig[self.camera_name].cpu().numpy()

    def render(self,conditions):
        torch=self.torch
        # Initialization padding repeats a timestamp; object tracks must be unique.
        states={c['state']['source_timestamp_us']:c['state'] for c in conditions}
        tracks={}
        for timestamp,state in sorted(states.items()):
            for a in state['actors']:
                item=tracks.setdefault(a['actor_id'],{'timestamps':[],'xyz':[],'quat':[],'actor':a})
                item['timestamps'].append(timestamp);item['xyz'].append(a['position_xyz_m'])
                item['quat'].append(a['orientation_xyzw'])
        actors=[SimpleNamespace(entity_id=k,object_type=v['actor'].get('category','automobile'),
            timestamps_us=np.array(v['timestamps'],np.int64),translations_world=np.array(v['xyz'],np.float32),
            orientations_xyzw=np.array(v['quat'],np.float32),dimensions_lwh=v['actor']['dimensions_m'],
            is_simulated=True) for k,v in tracks.items()]
        self.objects.update(actors)
        transforms=[];timestamps=[]
        for c in conditions:
            s=c['state'];ego=s['ego'];rig=np.eye(4,dtype=np.float32)
            rig[:3,:3]=Rotation.from_quat(ego['orientation_xyzw']).as_matrix()
            rig[:3,3]=ego['position_xyz_m']
            transforms.append(np.linalg.inv(rig@self.sensor_to_rig))
            timestamps.append(s['source_timestamp_us'])
        n=len(conditions)
        images=self.context.render(torch.full((n,),self.objects.scene_id,dtype=torch.int32,device=self.device),
            torch.full((n,),self.camera_id,dtype=torch.int32,device=self.device),
            torch.tensor(timestamps,dtype=torch.int64,device=self.device),
            torch.zeros(n,dtype=torch.int32,device=self.device),
            torch.tensor(np.array(transforms),dtype=torch.float32,device=self.device),
            resolution=(self.height,self.width))
        if self.context.needs_vflip:images=images.flip(1)
        return images[...,:3].to(torch.uint8).cpu().numpy()
