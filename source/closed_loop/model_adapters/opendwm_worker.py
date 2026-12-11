"""Persistent GPU worker for causal OpenDWM blocks (private JSON-lines IPC)."""
import argparse
import contextlib
import copy
import fcntl
import json
from pathlib import Path
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))


class Worker:
    def __init__(self,args):self.args=args;self.pipe=None;self.history=None

    def render(self,command):
        import numpy as np
        from PIL import Image
        import torch
        import dwm.common,dwm.functional
        from closed_loop.model_adapters.opendwm_conditions import prepare,read,write
        tick=time.monotonic();folder=Path(command['out']);data=read(command['input'])
        actual=copy.deepcopy(data['states']);valid=len(actual);ref=data['reference_frames'];views=len(data['camera_profile']['camera_order'])
        # PreviewDataset uses local equally spaced coordinates. Use exactly
        # the executed samples: 6 frames first, then 8 at 4 Hz, or full19.
        for i,state in enumerate(data['states']):state['time_s']=i/20
        cfg,info=prepare(data,folder,self.args.root,config_path=self.args.config)
        cfg['validation_dataset']['dataset']['base_dataset']['sequence_length']=valid
        write(folder/'config.json',cfg)
        info.update(policy_closed_loop=True,protocol='online executed WS, generated latent history',
            executed_times_s=[state['time_s'] for state in actual],reference_frames=ref,
            conditioning_frames=valid,output_frames=valid-ref,padding_frames=0,
            policy_feedback_time_s=actual[-1]['time_s'])
        dataset=dwm.common.create_instance_from_config(cfg['validation_dataset'])
        batch=next(iter(torch.utils.data.DataLoader(dataset,**dwm.common.instantiate_config(cfg['preview_dataloader']))))
        assert tuple(batch['3dbox_images'].shape)==(1,valid,views,3,256,448)
        if self.pipe is None:
            info['status']='loading_model';write(folder/'render_status.json',info)
            for k,v in cfg.get('global_state',{}).items():dwm.common.global_state[k]=dwm.common.create_instance_from_config(v)
            self.pipe=dwm.common.create_instance_from_config(cfg['pipeline'],output_path=str(self.args.out/'model'),
                config=cfg,device=torch.device('cuda'))
            self.pipe.model.eval();self.pipe.model.requires_grad_(False)
            self.pipe.generator.manual_seed(self.args.seed)
            first=batch['vae_images'][:,:1]
            tensor=self.pipe.image_processor.preprocess(first.flatten(0,2).to(self.pipe.device)).to(self.pipe.vae.dtype)
            shift=self.pipe.vae.config.shift_factor or 0
            with torch.no_grad():
                self.history=dwm.functional.memory_efficient_split_call(self.pipe.vae,tensor,
                    lambda vae,x:(vae.encode(x).latent_dist.mode()-shift)*vae.config.scaling_factor,5).unflatten(0,(1,1,views)).detach()
            torch.save(self.history.cpu(),self.args.out/'source_first_latents.pt')
        info.update(status='rendering',setup_wall_s=time.monotonic()-tick)
        write(folder/'render_status.json',info);checks={'steps':0}
        def inspect(module,args,kwargs):
            checks['steps']+=1
            if checks['steps']==1:
                condition=kwargs['condition_image_tensor']
                assert tuple(condition.shape)==(2,valid,views,6,256,448)
                assert torch.equal(condition[1:].cpu(),torch.cat([batch['3dbox_images'],batch['hdmap_images']],-3).to(condition.dtype))
                assert torch.equal(args[0][:,:ref],torch.cat([self.history,self.history]).to(args[0].dtype))
            if checks['steps']%10==0:print('BLOCK',data['window'],'STEP',checks['steps'],flush=True)
        hook=self.pipe.model_wrapper.register_forward_pre_hook(inspect,with_kwargs=True)
        inference_tick=time.monotonic()
        try:
            with torch.no_grad():
                result=self.pipe.inference_pipeline((1,valid,views,16,32,56),batch,'pt',
                    image_latents=self.history,reference_frame_count=ref)
            torch.cuda.synchronize()
        finally:hook.remove()
        assert torch.equal(result['latents'][:,:ref],self.history)
        rgb=(result['images'].detach().cpu().reshape(valid,views,3,256,448).clamp(0,1)*255).round().byte().permute(0,1,3,4,2).numpy()
        self.history=result['latents'][:,max(0,valid-3):valid].detach().clone()
        torch.save(self.history.cpu(),folder/'tail_latents.pt')
        frames=[]
        for index in range(ref,valid):
            paths={}
            for j,channel in enumerate(data['camera_profile']['camera_order']):
                name=channel.removeprefix('CAM_').lower();path=folder/'rgb'/name/f'{index:03d}.png'
                path.parent.mkdir(parents=True,exist_ok=True);Image.fromarray(rgb[index,j]).save(path);paths[name]=str(path.resolve())
            frames.append(paths)
        info.update(status='completed',steps=checks['steps'],condition_network_verified=True,
            reference_latents_preserved=True,generated_frames=len(frames),
            inference_s=time.monotonic()-inference_tick,wall_s=time.monotonic()-tick)
        write(folder/'render_status.json',info)
        print('BLOCK_DONE',data['window'],info['wall_s'],flush=True)
        del result
        return dict(status='completed',frames=frames)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True);parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--config',type=Path,help='OpenDWM pipeline and checkpoint configuration')
    parser.add_argument('--gpu',type=int,required=True);parser.add_argument('--seed',type=int,default=0)
    args=parser.parse_args();sys.path.insert(0,str(args.root/'repos/OpenDWM/src'))
    import torch
    torch.set_num_threads(4)
    path=ROOT/'output/runtime_gpu_locks'/f'gpu_{args.gpu}.lock';path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        worker=Worker(args)
        for line in sys.stdin:
            try:
                with contextlib.redirect_stdout(sys.stderr):response=worker.render(json.loads(line))
            except Exception as error:
                traceback.print_exc(file=sys.stderr);response=dict(status='error',error_type=type(error).__name__)
            print('@@OPENDWM@@'+json.dumps(response),flush=True)


if __name__=='__main__':main()
