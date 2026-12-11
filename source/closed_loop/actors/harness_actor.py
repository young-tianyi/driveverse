"""General WS Actor port of the supplied r0b1 high-level action/executor loop."""
import math
import time
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np

from closed_loop.simulation.environment import write_json
from closed_loop.simulation.motion_smoothing import SmoothPath
from closed_loop.agents.vlm_driving_agent import VLMDrivingAgent


PROMPT = '''You control ONE adversarial vehicle ACTOR, not the tested EGO.
Use the supplied mission, current actor-centric observation, shared peer intentions,
high-level action -> executor feedback -> replan loop. EGO drives online with an
independent policy. Create short reaction windows in front/side-front of EGO, adapting
entry/merge/braking timing to its ACTUAL response. Counterfactual overlap if EGO
holds current velocity signals pressure, not an instruction to wait until it passes.
Commit and clear cross traffic; do not endlessly yield or stop sideways to trap EGO.
No chasing, reversing or deliberate ramming. Avoid other actors/background bodies.
Follow the supplied route. Path actors have lateral_offset=0; route_lateral actors
may choose offsets within self.lateral_offset_limits_m (positive LEFT). Offsets are
relative to the navigation route, not a displacement from the present position.
Use self.target_speed_limits_mps and acceleration_limits_mps2. stop_at is null or
distance from YOUR FRONT BUMPER to a stop location. Executor uses the original
harness smooth lateral reference, lead/crossing/CTRV guards and speed reference;
WS continuous steering executes it. Guards all/lead consider NON-EGO bodies;
tested EGO conflict is shown for adversarial timing, not automatic yielding.
Structured input is privileged current/past WS, not sensor-only perception.
No future Ego action, source future motion, traffic light phase or timer is known.
Use .5..1s actions near interaction, longer when clear; mission/path changes require
a new decision. Inference pauses simulation. Return exactly JSON fields:
seq (observation seq), target_speed (m/s), duration (.5..4, multiple of .05),
lateral_offset (m), stop_at (null or 0..120m), guard (all/lead/none), note (<=400 chars).
In note name the observed timing, expected EGO response and next release/replan cue.
'''


class ActorBridge:
    def __init__(self, env, actor_id):
        # Reuse the vendor classes already exercised by the earlier harness port.
        from closed_loop.harness_runtime.ws import Body, C, O
        self.Body,self.C,self.O=Body,C,O
        self.env=env;self.core=env.core;self.actor_id=actor_id
        self.i=next(i for i,v in enumerate(self.core._roster) if v['id']==actor_id)
        self.previous={};self.rates={};self.last_t=None;self.route_key=None
        self.refresh()

    def refresh(self):
        c=self.core;i=self.i;spec=c.multi_specs[i];state=c.multi_states[i]
        key=(spec['mode'],id(spec.get('_smooth_path')),tuple(spec.get('path_xy_m',[[0,0]])[0]))
        if key!=self.route_key:
            if spec['mode']=='path':
                self.path=spec.get('_smooth_path') or SmoothPath(spec['_path'],c._roster[i]['initial_heading_xy'])
                arc=np.r_[np.arange(0.,self.path.length,.4),self.path.length]
                xy=np.array([self.path.pose(s)[0][:2] for s in arc])
                h=self.path.pose(0)[1];self.prefix=20.
                xy=np.vstack((xy[0]-np.arange(20.,0.,-.4)[:,None]*h,xy))
            else:
                self.prefix=0.;xy=c.route.copy()
                h=(xy[1]-xy[0]);h/=np.linalg.norm(h)
                # Rear actors already occupy negative navigation stations.
                xy=np.vstack((xy[0]-np.arange(40.,0.,-2.)[:,None]*h,xy))
            r=self.O.Route.__new__(self.O.Route);r.xy=xy*[1.,-1.]
            seg=np.diff(r.xy,axis=0);r.seg_len=np.maximum(1e-9,np.linalg.norm(seg,axis=1))
            r.seg_dir=seg/r.seg_len[:,None];r.s=np.r_[0.,np.cumsum(r.seg_len)]
            r.length=r.ext_length=float(r.s[-1]);r.idx=0;self.route=r;self.route_key=key
        positions,heads=c._npc_poses();self.bodies=[];now=c.time_s
        from closed_loop.simulation.world_scenario import physical
        rows=[(0,c.ego_position,c.ego_heading,c.ego_speed,4.6,1.9,'vehicle.ws')]
        for j,v in enumerate(c._roster):
            if not physical(v):continue
            a=v['appearance'];rows.append((j+1,positions[j],heads[j],c.npc_speed[j],
                a['length_m'],a['width_m'],'walker.ws' if v.get('source_category','').startswith('human.') else 'vehicle.ws'))
        for aid,p,h,speed,l,w,kind in rows:
            yaw=-math.atan2(h[1],h[0]);rate=self.rates.get(aid,0.)
            if self.last_t is not None and now>self.last_t+1e-8 and aid in self.previous:
                dy=yaw-self.previous[aid];rate=math.degrees(math.atan2(math.sin(dy),math.cos(dy))/(now-self.last_t))
                self.rates[aid]=rate
            self.previous[aid]=yaw
            body=self.Body(aid,p,h,speed,(l/2,w/2),kind,rate);self.bodies.append(body)
            if aid==i+1:self.body=body
        self.last_t=now;self.frame=self.O.EgoFrame(self.body.tf)
        self.s,self.offset=self.route.locate(self.frame.x,self.frame.y)
        self.speed=float(c.npc_speed[i]);a=c._roster[i]['appearance']
        self.params=NS(ex=a['length_m']/2,ey=a['width_m']/2,wheelbase=.6*a['length_m'],max_steer=math.radians(70))
        self.scan=self.C.GuardScan(NS(get_actors=lambda:[b for b in self.bodies if b.id!=0]),self.body,self.route,[])

    def observation(self, seq, public, last, notes):
        control=public['actor_control'];objects=[]
        for b in self.bodies:
            if b.id==self.body.id:continue
            f,l=self.frame.point(b.tf.location.x,b.tf.location.y)
            if math.hypot(f,l)>70:continue
            vf,vl=self.frame.vec(b.velocity.x,b.velocity.y)
            objects.append(dict(id='EGO' if b.id==0 else self.core._roster[b.id-1]['id'],
                kind=b.type_id,front_distance_m=f-self.params.ex,left_m=l,
                velocity_forward_left_mps=[vf,vl],dimensions_lw_m=[2*b.bounding_box.extent.x,2*b.bounding_box.extent.y]))
        limits=control['limits'];path=control['path_mode']=='path'
        low,high=([0.,0.] if path else control['lateral_bounds_m'])
        return dict(seq=seq,time_s=self.core.time_s,remaining_s=self.core.config.duration_s-self.core.time_s,
            mission=control['target'],path_mode=control['path_mode'],
            self=dict(actor_id=self.actor_id,speed_mps=self.speed,lateral_offset_m=self.offset,
                remaining_path_m=self.route.length-self.s,target_speed_limits_mps=limits['speed_mps'],
                lateral_offset_limits_m=[low,high],acceleration_limits_mps2=limits['acceleration_mps2']),
            objects=objects,ego_constant_motion_predictions=self.forecasts(limits['speed_mps'][1]),
            coordination=public.get('actor_coordination',{}),traffic_execution=control.get('traffic_execution',{}),
            last_action_result=last,memory=notes[-5:])

    def forecasts(self, ceiling):
        from closed_loop.simulation.traffic_occupancy import body_separation,travel
        ts=np.arange(0.,3.01,.1);c=self.core;ego=c.ego_position+ts[:,None]*c.ego_speed*c.ego_heading
        result=[]
        for target in sorted(set([0.,min(3.,ceiling),min(6.,ceiling),float(ceiling)])):
            acceleration=3. if target>=self.speed else -6.
            reach=abs(target-self.speed)/abs(acceleration);u=np.minimum(ts,reach)
            ds=travel(self.speed,acceleration,u)+target*np.maximum(0.,ts-reach)
            points=np.array([self.route.point_at(self.s+d,self.offset) for d in ds])
            p=points[:,:2]*[1.,-1.];yaw=-np.deg2rad(points[:,2]);h=np.column_stack((np.cos(yaw),np.sin(yaw)))
            gap=body_separation(p,h,[2*self.params.ex,2*self.params.ey],ego,
                np.tile(c.ego_heading,(len(ts),1)),[4.6,1.9]);k=int(np.argmin(gap))
            result.append(dict(target_speed_mps=target,min_gap_m=float(gap[k]),at_s=float(ts[k]),
                ego_holds_current_motion_overlap=bool((gap<0).any())))
        return result

    def control(self, executor, period):
        scan=pred=side=None
        if executor.a['guard']!='none':
            scan=self.scan.scan(self.frame.x,self.frame.y,self.s,executor.offset_ref,self.speed,
                                self.params,executor.a['guard']=='all')
            if executor.a['guard']=='all':
                pred=self.scan.predictive(self.frame,self.s,self.speed,executor.a['target_speed'],executor.offset_ref,self.params)
            if self.core.multi_specs[self.i]['mode']=='route_lateral':
                side=self.scan.side_clearance_hold(self.frame,self.s,self.speed,self.offset,executor.offset_ref,self.params)
        _,debug=executor.step(self.frame,self.speed,self.s,self.offset,scan,period,self.core.time_s,pred=pred,side_hold=side)
        limits=self.core.multi_specs[self.i].get('acceleration_limits_mps2',[-6.,3.])
        ref=min(debug['v_ref'],math.sqrt(4.*max(0.,self.route.length-self.s-.5)))
        lateral=0.
        if self.core.multi_specs[self.i]['mode']=='route_lateral':
            look=max(2.,self.speed*.7)
            target=side[2] if side is not None else executor.offset_ref(self.s+look)
            lateral=float(np.clip(1.5*(target-self.offset),-1.2,1.2))
        action=dict(actor_id=self.actor_id,acceleration_mps2=float(np.clip(2.*(ref-self.speed),*limits)),
                    lateral_speed_mps=lateral)
        return action,dict(time_s=self.core.time_s,**debug,executed_v_ref=ref,applied=action)


class HarnessActor:
    def __init__(self, settings, env, actor_id):
        self.settings=settings;self.env=env;self.actor_id=actor_id
        # Keep the tested harness transport/schema/logging, use this job's model.
        self.client=VLMDrivingAgent(model=settings.get('model','gpt-6-astra'),
            config_prefix=settings.get('config_prefix','DRIVING'),log_dir=settings['log_dir'])
        self.directory=Path(settings['log_dir']);self.directory.mkdir(parents=True,exist_ok=True)

    def decide(self,obs):
        from closed_loop.agents.scenario_director import _post_json,_responses_payload,_extract_chat_content,_json_content
        import json
        c=self.client
        messages=[{'role':'system','content':PROMPT},{'role':'user','content':json.dumps(obs,ensure_ascii=False)}]
        if c.api_format=='responses':
            payload=_responses_payload(messages,c.model,c.reasoning_effort,'message_array')
            payload['text']['format']={'type':'json_object'}
        else:
            payload={'model':c.model,'messages':messages,'stream':False}
            if c.response_format!='omit':payload['response_format']={'type':'json_object'}
            if c.reasoning_effort!='omit':payload['reasoning_effort']=c.reasoning_effort
        if c.reasoning_effort=='omit':payload.pop('reasoning',None)
        if c.max_output_tokens:payload['max_output_tokens' if c.api_format=='responses' else 'max_tokens']=c.max_output_tokens
        started=time.monotonic();record={'observation':obs,'model_requested':c.model}
        write_json(self.directory/f'{obs["seq"]:03d}_input.json',record)
        try:
            response=_post_json(c.endpoint,payload,c.api_key,c.timeout_s,timeout_retries=0)
            record.update(response=response,latency_s=time.monotonic()-started)
            action=_json_content(_extract_chat_content(response,c.api_format))
            # Retain the harness schema/duration/stop contract; substitute only
            # its single-case speed/offset constants with this Actor's limits.
            schema=dict(action,target_speed=0.,lateral_offset=0.)
            self.bridge.C.validate_action(schema,obs['seq'])
            for name,bounds in [('target_speed',obs['self']['target_speed_limits_mps']),
                                ('lateral_offset',obs['self']['lateral_offset_limits_m'])]:
                value=action[name]
                if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or not bounds[0]-1e-6<=value<=bounds[1]+1e-6:
                    raise ValueError(f'harness {name} exceeds actor motion limits')
            record['action']=action;return action
        except Exception as exc:
            record['error']=str(exc).replace(c.api_key or 'NO_SECRET','[REDACTED]');raise
        finally:write_json(self.directory/f'{obs["seq"]:03d}_result.json',record)

    def reset(self, metadata):
        self.control_period = float(metadata['control_period_s'])
        self.legacy_clock=math.isclose(self.control_period,8/30,abs_tol=1e-9)
        self.bridge=ActorBridge(self.env,self.actor_id);self.executor=None;self.next_time=0.
        self.decisions=[];self.ticks=[];self.mission=None;self.route_key=None;self.chunk={};self.cursor=0

    def act(self, public):
        b=self.bridge;b.refresh();mission=public['actor_control']['target']
        if self.executor is None or self.next_time is None or public['time_s']>=self.next_time-1e-8 or mission!=self.mission or b.route_key!=self.route_key:
            last=None if self.executor is None else self.executor.report(b.s-self.executor.s0,b.speed)
            obs=b.observation(len(self.decisions),public,last,[a['note'] for a in self.decisions])
            if not self.legacy_clock:
                obs['control_period_s']=self.control_period
                obs['execution_note']='Keep the original Harness action duration and feedback loop; duration is aligned upward to complete control ticks.'
            action=self.decide(obs)
            from closed_loop.simulation.timing import aligned_horizon
            if not self.legacy_clock:
                action=dict(action,duration=aligned_horizon(action['duration'],self.control_period))
            lo,hi=obs['self']['lateral_offset_limits_m'];ceiling=obs['self']['target_speed_limits_mps'][1]
            if not 0<=action['target_speed']<=ceiling or not lo-1e-6<=action['lateral_offset']<=hi+1e-6:
                raise ValueError('harness action outside this actor motion limits')
            self.executor=b.C.Executor(action,b.route,b.params,b.s,b.offset,b.speed)
            self.next_time=public['time_s']+action['duration'];self.decisions.append(action)
            self.mission=mission;self.route_key=b.route_key;self.chunk={'reason':action['note']}
            write_json(self.directory/'decisions.json',self.decisions)
        action,debug=b.control(self.executor,public['control_period_s']);self.ticks.append(debug)
        write_json(self.directory/'executor_ticks.json',self.ticks)
        return action
