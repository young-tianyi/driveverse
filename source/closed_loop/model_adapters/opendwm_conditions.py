"""Rasterize executed states into the camera conditions consumed by OpenDWM."""
import copy
import json
import math

import numpy as np
from PIL import Image, ImageDraw
from transforms3d.quaternions import quat2mat

from closed_loop.runtime.artifacts import read, write


BOX_COLORS = {'PEDESTRIAN': (255, 0, 0), 'CYCLIST': (0, 255, 0), 'VEHICLE': (0, 0, 255)}


MAP_COLORS = {'crosswalk': (255, 0, 0), 'road_edge': (0, 0, 255), 'road_line': (0, 255, 0)}


BOX_CORNERS = [
    [-.5, -.5, -.5, 1], [-.5, -.5, .5, 1],
    [-.5, .5, -.5, 1], [-.5, .5, .5, 1],
    [.5, -.5, -.5, 1], [.5, -.5, .5, 1],
    [.5, .5, -.5, 1], [.5, .5, .5, 1],
]


BOX_EDGES = [(0, 1), (0, 2), (1, 3), (2, 3), (0, 4), (1, 5),
    (2, 6), (3, 7), (4, 5), (4, 6), (5, 7), (6, 7), (6, 3), (6, 5)]


def transform(body):
    value=np.eye(4)
    value[:3,:3]=quat2mat(np.roll(body['orientation_xyzw'],1))
    value[:3,3]=body['position_xyz_m']
    return value


def category(actor):
    c=actor.get('source_category',actor.get('category','')).lower()
    return 'PEDESTRIAN' if 'pedestrian' in c else 'CYCLIST' if 'bicycle' in c or 'cyclist' in c else 'VEHICLE' if 'vehicle' in c or c=='automobile' else 'OTHER'


def actor_direction_caption(state, camera, projection, actor_ids):
    """Describe the calibrated nose end in image coordinates for edited actors.

    Keep the trained Waymo box edges unchanged. Supplement them with ordinary
    image-space language rather than asking a text encoder to infer ego axes.
    """
    lines=[]
    for actor in state['actors']:
        if actor['actor_id'] not in actor_ids or category(actor)!='VEHICLE':continue
        length=actor['dimensions_m'][0]
        p=projection@transform(actor)@np.array([[length/2,0,0,1],[-length/2,0,0,1]]).T
        if np.any(p[2]<.2):continue
        uv=p[:2]/p[2:3]
        if uv[0].max()<-50 or uv[0].min()>498:continue
        delta=uv[0,0]-uv[0,1]
        if abs(delta)<3:continue
        nose,tail=('left','right') if delta<0 else ('right','left')
        lines.append(f'The entering car has its nose, front bumper and headlights at the image-{nose} end, '
            f'and its rear bumper and taillights at the image-{tail} end. '
            f'It drives forward toward image-{nose}, with its nose leading and rear following.')
    return ' '.join(lines)


def prepare(data,out,root,*,config_path=None):
    import dwm.common
    from dwm.datasets.common import project_line,draw_3dbox_image
    profile=data['camera_profile'];cameras=profile['camera_order'];states=data['states']
    fps=data.get('fps',10)
    requested=max(2,math.ceil(states[-1]['time_s']*fps-1e-8))
    total=19+16*max(0,math.ceil((requested-19)/16))
    conditions=out/'conditions';conditions.mkdir(parents=True,exist_ok=True)
    rows={};calibration=profile['calibration']
    for i in range(total):
        state=states[min(i,len(states)-1)];ego=transform(state['ego']);infos={}
        for camera in cameras:
            c=calibration[camera];native_k=np.array(c['intrin'],dtype=float)
            k=native_k.copy()
            k[0]*=448/c['native_size'][0];k[1]*=256/c['native_size'][1]
            projection=np.eye(4);projection[:3,:3]=k
            projection=projection@np.linalg.inv(ego@np.array(c['extrin']))
            boxes=Image.new('RGB',(448,256))
            draw_3dbox_image(ImageDraw.Draw(boxes),projection,lambda:iter(state['actors']),
                lambda a:transform(a)@np.diag([*a['dimensions_m'],1.]),category,2,
                BOX_COLORS,BOX_CORNERS,BOX_EDGES)
            hdmap=Image.new('RGB',(448,256));draw=ImageDraw.Draw(hdmap)
            for feature in data['geometry']:
                color={'road_divider':MAP_COLORS['road_edge'],
                    'lane_divider':MAP_COLORS['road_line'],
                    'ped_crossing':MAP_COLORS['crosswalk']}.get(feature['role'])
                if color is None:continue
                points=np.array(feature['xyz_m'])
                # Map projection only needs the local neighborhood of this camera.
                if np.min(np.linalg.norm(points[:,:2]-np.array(state['ego']['position_xy_m']),axis=1))>100:continue
                projected=(projection@np.c_[points,np.ones(len(points))].T).T
                segments=list(zip(projected[:-1],projected[1:]))
                if feature['role']=='ped_crossing':segments.append((projected[-1],projected[0]))
                for a,b in segments:
                    line=project_line(a,b,far_z=65.)
                    if line is not None:draw.line(line,fill=color,width=2)
            paths={}
            for kind,image in [('3dbox',boxes),('hdmap',hdmap)]:
                relative=f'{camera}/{kind}/{i:04d}.png';path=conditions/relative;path.parent.mkdir(parents=True,exist_ok=True);image.save(path);paths[kind]=relative
            directions=actor_direction_caption(state,camera,projection,data.get('actor_direction_captions',[]))
            # PreviewDataset reads image_size from the native RGB, then OpenDWM
            # normalizes these intrinsics by that size for its camera embedding.
            # Only box/map rasterization uses the resized K above.
            infos[camera]=dict(intrin=native_k.tolist(),extrin=c['extrin'],rgb=c['rgb'],
                image_description=data['description']+(' '+directions if directions else ''),**paths)
        rows[str(i)]=dict(timestamp=i/fps,ego_pose=ego.tolist(),camera_infos=infos)
    rows[str(total)]=copy.deepcopy(rows[str(total-1)]);rows[str(total)]['timestamp']=total/fps
    write(conditions/'data.json',rows)
    from closed_loop.runtime.config import ROOT, read_runtime_json
    cfg = read_runtime_json(config_path or ROOT/'configs/opendwm_scene.example.json',
                            environment={'DRIVEVERSE_OPENDWM_ROOT': str(root)})
    base=cfg['validation_dataset']['dataset']['base_dataset']
    base.update(json_file=str(conditions/'data.json'),sequence_length=total,
        fps_stride_tuples=[[fps,60]],sensor_channels=cameras)
    base['stub_key_data_dict']['crossview_mask'][1]['data']['s']=json.dumps(profile['crossview_mask'])
    cfg['preview_dataloader']['num_workers']=0
    cfg['pipeline']['common_config']['memory_efficient_batch']=5
    write(out/'config.json',cfg)
    info=dict(status='conditions_ready',case_id=data['case_id'],candidate_id=data['candidate_id'],
        camera_order=cameras,output_frames=requested,conditioning_frames=total,
        padding_frames=max(0,total-len(states)),fps=fps,width=448,height=256,
        source_episode=data['source_episode'],source_sha256=data['source_sha256'],
        initialization='one real rectified RGB frame per camera, VAE encoded; subsequent windows carry generated latent history',
        protocol='offline WS replay, all physical actors; native Waymo box/map colors and 5x5 chain mask',
        source_rgb_timing_note='Source camera exposure poses may differ; WS conditions use the synchronized FRONT anchor.',
        camera_intrinsics_space='native RGB pixels; condition rasters use resized intrinsics',
        windows=[],policy_closed_loop=False)
    write(out/'render_status.json',info)
    return cfg,info
