"""Real single-view OmniDreams session, with executed 30 Hz semantic conditions."""
from __future__ import annotations
import json
import hashlib
import math
from pathlib import Path
import time

import cv2
import numpy as np

from closed_loop.rendering.omnidream_hdmap import render_hdmap
from closed_loop.model_adapters.omnidream_initial_frame import preparation_blocks,prepare_factory_seed

FORWARD_DRIVING_PROMPT=(
    'A realistic forward-facing dashcam moving continuously forward along an urban road in daylight. '
    'The vehicle never reverses. Braking only reduces its forward speed; it does not move the camera backward. '
    'Keep static roadside structures fixed in the world: as the camera advances, nearby objects on the left '
    'move toward and out through the left edge, and nearby objects on the right move toward and out through '
    'the right edge. Preserve the reference appearance, traffic and lane geometry.'
)


def aligned_conditions(request,last_time,frames,fps):
    conditions=request['conditions']
    current=float(request['time_s'])
    if last_time is None:
        if current!=0 or len(conditions)!=1:raise ValueError('first block must be t=0 with one executed condition')
        return [conditions[0]]*frames,'stationary_initialization'
    available=[c for c in conditions if c['time_s']>last_time+1e-8]
    if not available or len(available)>frames:raise ValueError('expected 1..8 new executed conditions per block')
    for i,condition in enumerate(available,1):
        expected=min(last_time+i/fps,current)
        if not math.isclose(condition['time_s'],expected,abs_tol=1e-7):
            raise ValueError('OmniDreams requires actual conditions at 30 Hz; do not relabel simulation time')
    if not math.isclose(available[-1]['time_s'],current,abs_tol=1e-8):raise ValueError('current condition is missing')
    return available+[available[-1]]*(frames-len(available)), 'terminal_hold' if len(available)<frames else None


class FlashDreamsSession:
    def __init__(self,settings):
        import torch
        from huggingface_hub import hf_hub_download,snapshot_download
        from omnidreams.config import OMNIDREAMS_PIPELINE_CONFIG
        from flashdreams.infra.config import derive_config
        self.torch=torch;self.settings=settings;self.device=settings.get('device','cuda:0')
        self.initial_frame_settings=settings.get('initial_frame',{})
        preparation_blocks(self.initial_frame_settings)
        if self.initial_frame_settings.get('method','reference')!='reference' and not settings.get('reference_image_path'):
            raise ValueError('initial-frame preparation requires reference_image_path')
        checkpoint=Path(settings['checkpoint_path'])
        if not checkpoint.is_file():raise FileNotFoundError(checkpoint)
        vae=hf_hub_download('lightx2v/Autoencoders','lightvaew2_1.pth',local_files_only=True)
        decoder=hf_hub_download('lightx2v/Autoencoders','lighttaew2_1.pth',local_files_only=True)
        text=OMNIDREAMS_PIPELINE_CONFIG.text_encoder
        text_path=snapshot_download(text.model_name,revision=text.revision,local_files_only=True)
        config=derive_config(OMNIDREAMS_PIPELINE_CONFIG,
            text_encoder=dict(model_name=text_path,embedding_cache_size=1),
            image_encoder=dict(checkpoint_path=vae),encoder=dict(checkpoint_path=vae),
            decoder=dict(checkpoint_path=decoder),
            diffusion_model=dict(transformer=dict(checkpoint_path=str(checkpoint))))
        self.pipeline=config.setup().to(self.device).eval()
        self.cache=None
        print('OmniDreams weights loaded once',flush=True)

    def reset(self,context):
        torch=self.torch
        self.cache=None
        torch.cuda.empty_cache()
        self.scene=json.loads(Path(context['scene_path']).read_text())
        self.clipgt_renderer=None
        if self.scene.get('initial_bundle'):
            if self.scene['initial_bundle'].get('dataset')=='waymo':
                from closed_loop.rendering.waymo_hdmap import WaymoHDMap
                self.clipgt_renderer=WaymoHDMap(self.scene)
            elif self.scene['initial_bundle'].get('dataset')=='nuscenes':
                from closed_loop.rendering.nuscenes_hdmap import NuScenesHDMap
                self.clipgt_renderer=NuScenesHDMap(self.scene)
            else:
                from closed_loop.rendering.clipgt_hdmap import ClipGTHDMap
                self.clipgt_renderer=ClipGTHDMap(self.scene,self.device,context['camera']['width_px'],context['camera']['height_px'])
        self.episode_id=context['episode_id'];self.index=0;self.last_time=None
        self.seed=context['seed'];self.initial_frame=None;self.driving_seed=None
        self.fps=float(self.settings.get('fps',30))
        self.pipeline.diffusion_model.rng.manual_seed(context['seed'])
        if self.pipeline.get_num_output_frames(1)!=8 or self.fps!=30:
            raise ValueError('this adapter is for the installed 8-frame/30-FPS single-view checkpoint')
        timing=self.scene['runtime']
        legacy=math.isclose(timing['control_period_s'],8/30,abs_tol=1e-9) and math.isclose(timing['physics_dt_s'],1/30,abs_tol=1e-9)
        quarter=math.isclose(timing['control_period_s'],.25,abs_tol=1e-9) and math.isclose(timing['physics_dt_s'],1/60,abs_tol=1e-9)
        if not (legacy or quarter) or not math.isclose(timing['condition_period_s'],1/30,abs_tol=1e-9):
            raise ValueError('use 4 Hz control / 60 Hz physics / 30 Hz conditions, or recorded 8/30 s legacy timing')
        self.control_period_s=timing['control_period_s']

    def tensor(self,image):
        torch=self.torch
        return torch.from_numpy(np.ascontiguousarray(image)).permute(2,0,1).to(self.device,torch.bfloat16)/127.5-1

    def to_rgb(self,video):
        return ((video[0,0].float().clamp(-1,1)+1)*127.5).to(self.torch.uint8).permute(0,2,3,1).cpu().numpy()

    def render_current(self,request):
        torch=self.torch
        if request['episode_id']!=self.episode_id:raise ValueError('wrong model episode')
        frames=self.pipeline.get_num_output_frames(self.index)
        conditions,padding=aligned_conditions(request,self.last_time,frames,self.fps)
        folder=Path(request['output_dir']);started=time.perf_counter()
        controls=self.clipgt_renderer.render(conditions) if self.clipgt_renderer else [render_hdmap(self.scene,c['state']) for c in conditions]
        with torch.inference_mode():
            if self.cache is None:
                reference=self.settings.get('reference_image_path')
                # Registration quality is supplied as provenance, not inferred
                # merely from the presence of a reference-image path.
                path=reference or request['conditions'][0]['rgb_path']
                image=cv2.imread(str(path))
                if image is None:raise ValueError('could not read initial RGB')
                if not reference:
                    # Erase the renderer's text strips without cropping or
                    # changing its camera calibration. This is still synthetic.
                    # rgb_path is already scaled from 960x540 to the model
                    # resolution, so its label bands scale too.
                    top=round(image.shape[0]*.17);bottom=round(image.shape[0]*.09)
                    image[:top]=image[top];image[-bottom:]=image[-bottom-1]
                image=cv2.resize(cv2.cvtColor(image,cv2.COLOR_BGR2RGB),
                                 (request['camera']['width_px'],request['camera']['height_px']))
                prompt=self.settings.get('prompt',FORWARD_DRIVING_PROMPT)
                method=self.initial_frame_settings.get('method','reference')
                from closed_loop.rendering.actor_conditioning import validate_reference_seed
                validate_reference_seed(conditions[0]['state'], self.initial_frame_settings,
                                        bundle=self.scene.get('initial_bundle'))
                if method=='factory':
                    image,self.initial_frame=prepare_factory_seed(image,controls[0],request=request,
                        settings=self.initial_frame_settings,prompt=prompt,seed=self.seed,folder=folder/'initial_frame')
                if self.initial_frame:
                    self.initial_frame['artifact_directory']=str(folder/'initial_frame')
                    self.pipeline.diffusion_model.rng.manual_seed(self.seed)
                seed_path=folder/'driving_seed.png'
                if not cv2.imwrite(str(seed_path),cv2.cvtColor(image,cv2.COLOR_RGB2BGR)):
                    raise RuntimeError('could not save driving seed image')
                self.driving_seed={'image_path':str(seed_path),
                    'image_sha256':hashlib.sha256(seed_path.read_bytes()).hexdigest()}
                self.cache=self.pipeline.initialize_cache(text=[[prompt]],
                    image=self.tensor(image)[None,None,None])
            condition=torch.stack([self.tensor(image) for image in controls])[None,None]
            video=self.pipeline.generate(self.index,input=condition,cache=self.cache)
            if tuple(video.shape)!=tuple(condition.shape) or not torch.isfinite(video).all():
                raise ValueError('model returned invalid shape or nonfinite pixels')
            rgb=self.to_rgb(video)
            self.pipeline.finalize(self.index,cache=self.cache)
        block_frames=[]
        for i,(image,control,condition_item) in enumerate(zip(rgb,controls,conditions)):
            image_path=folder/f'model_{i:02d}.png';control_path=folder/f'hdmap_{i:02d}.png'
            if not cv2.imwrite(str(image_path),cv2.cvtColor(image,cv2.COLOR_RGB2BGR)) or not cv2.imwrite(str(control_path),cv2.cvtColor(control,cv2.COLOR_RGB2BGR)):
                raise RuntimeError('could not save model block')
            block_frames.append({'time_s':condition_item['time_s'],'condition_id':condition_item['condition_id'],
                'image_path':image_path.name,'hdmap_path':control_path.name,'state_path':condition_item['state_path'],
                'image_sha256':hashlib.sha256(image_path.read_bytes()).hexdigest()})
        metadata={'schema_version':'omnidreams.block.v1','episode_id':self.episode_id,
            'observation_id':request['observation_id'],'block_index':self.index,'fps':self.fps,
            'selected_frame':frames-1,'padding':padding,'time_s':request['time_s'],
            'frames':block_frames,'model_latency_s':time.perf_counter()-started,
            'control_period_s':self.control_period_s,
            'condition_time_semantics':'Executed conditions every 1/30 s inside each control interval, plus the exact current endpoint; the last gap may be shorter. Export by actual timestamps, not model frame count.',
            'conditioning':('Waymo rectified FRONT calibration + source 3D map + online actor boxes; CPU raster'
                if self.scene.get('initial_bundle',{}).get('dataset')=='waymo' else
                'nuScenes calibrated pinhole metric map ribbons + synchronized actor boxes; official v3 semantic palette; CPU raster'
                if self.scene.get('initial_bundle',{}).get('dataset')=='nuscenes' else
                'official Ludus FTheta ClipGT map + online actor boxes' if self.clipgt_renderer else 'approximate runtime lane/box HDMap v3 with pinhole calibration'),
            'initial_rgb_source':'generated_initial_frame' if self.initial_frame else ('provided_reference' if self.settings.get('reference_image_path') else 'synthetic_runtime_rgb'),
            'driving_seed':self.driving_seed,
            'actor_conditioning':conditions[0]['state'].get('actor_conditioning'),
            'semantic_renderer_version':('calibrated_cpu_v3_current_recorded_bodies_front_back_gradient_zbuffer'
                if self.scene.get('initial_bundle',{}).get('dataset') in ('waymo','nuscenes')
                else 'clipgt_ludus' if self.clipgt_renderer else 'approximate_runtime_v1'),
            'visual_state_consistency':'unverified; matching timestamps do not certify rendered geometry',
            'reference_image_path':self.settings.get('reference_image_path'),
            'initial_frame_preparation':self.initial_frame,
            'reference_alignment':self.settings.get('reference_alignment','unspecified') if self.settings.get('reference_image_path') else None,
            'reference_image_sha256':hashlib.sha256(Path(self.settings['reference_image_path']).read_bytes()).hexdigest() if self.settings.get('reference_image_path') else None}
        (folder/'omnidream_block.json').write_text(json.dumps(metadata,indent=2,allow_nan=False))
        print(f'OmniDreams block {self.index}: t={request["time_s"]:.6f}, {frames} frames, {metadata["model_latency_s"]:.3f}s',flush=True)
        self.index+=1;self.last_time=request['time_s']
        return rgb[-1].copy()

    def close(self):
        self.cache=None;self.pipeline=None
        self.torch.cuda.empty_cache()


def load_model(settings):return FlashDreamsSession(settings)
