"""WS bridge and decision client for the r0b1 Harness."""
from __future__ import annotations
import copy, json, math, time
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np

from . import controller as C, oracle as O, predict as P
from closed_loop.simulation.world_scenario import physical
from closed_loop.agents.vlm_driving_agent import VLMDrivingAgent
from closed_loop.agents.scenario_director import _post_json, _responses_payload, _extract_chat_content, _json_content

VENDOR = Path(__file__).resolve().parent

def write(path,value):
 path.parent.mkdir(parents=True,exist_ok=True)
 path.write_text(json.dumps(value,ensure_ascii=False,indent=2))

def mirrored_tf(p,h):
 return NS(location=NS(x=float(p[0]),y=-float(p[1]),z=0.),
           rotation=NS(yaw=-math.degrees(math.atan2(h[1],h[0]))))

class Body:
 def __init__(self,aid,p,h,speed,extent,kind='vehicle.ws',yaw_rate=0.):
  self.id=aid; self.type_id=kind; self.attributes={}
  self.tf=mirrored_tf(p,h); self.velocity=NS(x=float(speed*h[0]),y=-float(speed*h[1]),z=0.)
  self.bounding_box=NS(extent=NS(x=float(extent[0]),y=float(extent[1])))
  self.yaw_rate=yaw_rate
 def get_transform(self):return self.tf
 def get_velocity(self):return self.velocity
 def get_angular_velocity(self):return NS(z=self.yaw_rate)
 def get_location(self):return self.tf.location

class Bridge:
 def __init__(self,env):
  self.env=env; self.core=env.core; self.previous={}; self.rates={}; self.last_t=None
  r=O.Route.__new__(O.Route)
  xy=self.core.route[:,:2]*[1.,-1.]
  d=xy[-1]-xy[-2];d/=np.linalg.norm(d)
  r.xy=np.vstack([xy,xy[-1]+np.arange(2.,42.,2.)[:,None]*d])
  seg=np.diff(r.xy,axis=0);r.seg_len=np.linalg.norm(seg,axis=1);r.seg_dir=seg/r.seg_len[:,None]
  r.s=np.r_[0.,np.cumsum(r.seg_len)];r.length=float(self.core.route_s[-1]);r.ext_length=float(r.s[-1]);r.idx=0
  self.route=r;self.params=NS(ex=2.3,ey=.95,wheelbase=2.76,max_steer=math.radians(70))
  self.refresh()
  self.scan=C.GuardScan(NS(get_actors=lambda:self.bodies),self.ego,r,[])
 def refresh(self):
  c=self.core; self.ego=Body(0,c.ego_position,c.ego_heading,c.ego_speed,(2.3,.95))
  self.frame=O.EgoFrame(self.ego.tf); self.s,self.offset=self.route.locate(self.frame.x,self.frame.y)
  positions,heads=c._npc_poses();self.bodies=[self.ego];self.ids={};now=c.time_s
  for i,v in enumerate(c._roster):
   if not physical(v):continue
   h=heads[i];yaw=-math.atan2(h[1],h[0]);rate=self.rates.get(i,0.)
   if self.last_t is not None and now>self.last_t+1e-8 and i in self.previous:
    diff=math.atan2(math.sin(yaw-self.previous[i]),math.cos(yaw-self.previous[i]))
    rate=math.degrees(diff/(now-self.last_t));self.rates[i]=rate
   self.previous[i]=yaw
   a=v['appearance'];kind='walker.ws' if v.get('source_category','').startswith('human.') else 'vehicle.ws'
   b=Body(i+1,positions[i],h,c.npc_speed[i],(a['length_m']/2,a['width_m']/2),kind,rate)
   self.bodies.append(b);self.ids['v'+str(i+1)]=v['id'];self.ids['w'+str(i+1)]=v['id']
  self.last_t=now
  if hasattr(self,'scan'):self.scan.ego=self.ego
 def lane_hold(self,ex):
  # Port of the original gap rule, using route-relative corridors; CARLA's
  # lane-topology/ambulance special handling is unavailable in this WS port.
  target,ld=ex.target_point(self.s,self.core.ego_speed)
  if abs(ex.offset_ref(self.s+ld)-self.offset)<1.5:return None
  target_off=ex.offset_ref(self.s+ld);worst=None
  for b in self.bodies[1:]:
   if not b.type_id.startswith('vehicle.'):continue
   p=b.tf.location;f,l=self.frame.point(p.x,p.y)
   if abs(f)>60:continue
   along,_=self.frame.vec(b.velocity.x,b.velocity.y)
   heading_delta=abs((b.tf.rotation.yaw-self.frame.yaw+180)%360-180)
   pr=self.route.project(p.x,p.y,self.s-65,self.s+65)
   if heading_delta>35 or abs(pr[1]-target_off)>1.5:continue
   gap,unsafe=C.lane_gap_unsafe(f,2.3,b.bounding_box.extent.x,self.core.ego_speed,along)
   if unsafe and (worst is None or gap<worst[1]):worst=('v'+str(b.id),round(gap,1))
  return None if worst is None else worst+(self.route.point_at(self.s+ld,self.offset)[:2],)
 def controls(self,ex):
  c=self.core;scan=pred=side=hold=None
  if ex.a['guard']!='none':
   scan=self.scan.scan(self.frame.x,self.frame.y,self.s,ex.offset_ref,c.ego_speed,self.params,ex.a['guard']=='all')
   side=self.scan.side_clearance_hold(self.frame,self.s,c.ego_speed,self.offset,ex.offset_ref,self.params)
   if ex.a['guard']=='all':
    pred=self.scan.predictive(self.frame,self.s,c.ego_speed,ex.a['target_speed'],ex.offset_ref,self.params)
    hold=self.lane_hold(ex)
  native,debug=ex.step(self.frame,c.ego_speed,self.s,self.offset,scan,c.config.dt_s,c.time_s,hold,pred,side)
  # The simulator accepts acceleration / lateral velocity intent, not throttle.
  accel=float(np.clip((debug['v_ref']-c.ego_speed)*2.,-c.config.max_brake_mps2,c.config.max_accel_mps2))
  target=ex.offset_ref(self.s+max(.5,c.ego_speed*.5))
  if hold is not None:target=self.offset
  if side is not None:target=side[2]
  low,high=c.config.ego_lateral_bounds_m or (-4.5,4.5)
  target=float(np.clip(target,low,high))
  reference=c._ego_motion['target_lateral'] if c._ego_motion else c.ego_lateral
  lateral=float(np.clip((target-reference)/.5,-c.config.max_lateral_speed_mps,c.config.max_lateral_speed_mps))
  action={'schema_version':'driving.action.v1','observation_id':c.observation_id,
          'acceleration_mps2':accel,'lateral_speed_mps':lateral,'valid_for_s':c.config.dt_s}
  return action,{'time_s':c.time_s,**debug,'target_offset_m':target,'native_control_diagnostic_only':native}
 def go_check(self,speed):
  ts=np.arange(0.,4.01,.2); v=self.core.ego_speed; output=[]
  for wait in [0.,1.,2.]:
   u=np.maximum(0.,ts-wait);acc=4. if speed>=v else -4.5
   reach=abs(speed-v)/abs(acc);r=np.minimum(u,reach)
   ds=v*r+.5*acc*r*r+speed*np.maximum(0.,u-reach)
   # Delayed launches only make physical sense near rest. Do not model an
   # instantaneous stop during a wait while the ego is already moving.
   if wait and v>.5:continue
   pts=np.array([self.route.point_at(self.s+d,self.offset) for d in ds])
   ego,er=P.circles(pts[:,0],pts[:,1],np.radians(pts[:,2]),2.3,.95)
   best=(float('inf'),None,None)
   for b in self.bodies[1:]:
    tf=b.tf; m=dict(x=tf.location.x,y=tf.location.y,vx=b.velocity.x,vy=b.velocity.y,
      yaw=tf.rotation.yaw,yaw_rate_dps=b.yaw_rate,walker=b.type_id.startswith('walker'))
    x,y,h=P.mover_path(m,ts);cir,rad=P.circles(x,y,h,b.bounding_box.extent.x,b.bounding_box.extent.y)
    gaps=P.clearance(ego,er,cir,rad);j=int(np.argmin(gaps))
    if gaps[j]<best[0]:best=(float(gaps[j]),'v'+str(b.id),float(ts[j]))
   output.append(dict(target_speed=speed,wait_s=wait,min_predicted_gap_m=round(best[0],2),actor=best[1],at_s=best[2],clear=best[0]>=0))
  return output
 def observation(self,seq,last,memory):
  c=self.core;objects=[]
  event_indices=set(getattr(c,'multi_specs',{}))
  if c.actor_index is not None:event_indices.add(c.actor_index)
  for b in self.bodies[1:]:
   p=b.tf.location;f,l=self.frame.point(p.x,p.y)
   if not -35<f<80 or abs(l)>60:continue
   pr=self.route.project(p.x,p.y);v,vl=self.frame.vec(b.velocity.x,b.velocity.y)
   prefix='w' if b.type_id.startswith('walker') else 'v';i=b.id-1
   gap=pr[0]-self.s-self.params.ex-b.bounding_box.extent.x
   objects.append(dict(id=prefix+str(b.id),source_actor_id=c._roster[i]['id'],
    kind=b.type_id,event_actor=i in event_indices,
    fwd_from_front_m=round(f-2.3,2),left_m=round(l,2),route_ahead_from_front_m=round(pr[0]-self.s-2.3,2),
    route_left_m=round(pr[1],2),route_bumper_gap_m=round(gap,2),
    velocity_fwd_left_mps=[round(v,2),round(vl,2)],yaw_rate_dps=round(b.yaw_rate,2),
    dimensions_lw_m=[2*b.bounding_box.extent.x,2*b.bounding_box.extent.y]))
  objects.sort(key=lambda a:abs(a['fwd_from_front_m'])+abs(a['left_m']))
  preview=[]
  for ds in (5,10,20,35):
   x,y,h=self.route.point_at(self.s+ds);f,l=self.frame.point(x,y)
   preview.append(dict(fwd_from_front_m=round(f-2.3,2),left_m=round(l,2),heading_delta_deg=round((h-self.frame.yaw+180)%360-180,2)))
  return dict(seq=seq,time_s=c.time_s,remaining_s=c.config.duration_s-c.time_s,
   ego=dict(speed_mps=c.ego_speed,route_progress_m=self.s,offset_m=self.offset,
            cruise_mps=c.config.initial_speed_mps,lateral_bounds_m=c.config.ego_lateral_bounds_m),
   route_preview=preview,objects=objects,go_check=self.go_check(max(1.,c.config.initial_speed_mps)),
   lights='unavailable in this WS source; do not invent state or timers',
   last_action_result=last,memory=memory[-6:])

class Astra:
 def __init__(self,dest,*,model='gpt-6-astra',config_prefix='DRIVING'):
  self.client=VLMDrivingAgent(model=model,log_dir=dest,config_prefix=config_prefix)
  self.dest=dest;dest.mkdir(parents=True,exist_ok=True)
  skill=(VENDOR/'oracle-driving.md').read_text()
  self.prompt=skill+'\n\n'+(VENDOR/'playbook.md').read_text()+'\n'+(VENDOR/'lessons.md').read_text()+'''\nWS PORT OVERRIDES (these take precedence over CARLA details above):
You are the EGO driving policy. No terminal/tools are available: return exactly one JSON action object.
Fields: seq (current integer), target_speed (0..20 m/s), duration (0.5..4 seconds, multiple of 0.05),
lateral_offset (-4.5..4.5 metres, additionally within ego.lateral_bounds_m), stop_at (null or 0..120 metres),
guard (all/lead/none), note (<=400 chars; concise current evidence and release condition).
No reverse in this WS port. Use ego.cruise_mps on clear road; it is a desired cruise, not a known legal speed limit.
The route bends automatically. Execution uses WS smooth bicycle steering at 30 Hz and acceleration limits +4/-8.
Lead/crossing/CTRV/side guards use the source harness code. Lane hold uses a route-corridor gap approximation,
not CARLA lane topology. No hidden lights, sirens, flow-source metadata or future actor plans are supplied.
Object fwd/route_ahead are from the front bumper, left from centreline, route_bumper_gap includes both body lengths.
GO-CHECK uses current velocity/turn rate only and preserves current offset. It is advisory; no future ground truth.
All traffic evolves online and may brake, start or turn. Reassess actual current state and executor feedback; no future missions or controls are supplied.
Do not copy the archive's CARLA scenario labels or constants into this scene. React to current evidence.
One action runs for your chosen duration then you receive updated state and guard feedback. Stop when horizon ends.
Only output the seven fields above, no wrapper or markdown.'''
 def decide(self,obs):
  c=self.client
  saved=self.dest/f'{obs["seq"]:03d}_result.json'
  if saved.exists():
   cached=json.loads(saved.read_text())
   if cached.get('observation')==obs and 'action' in cached:
    print('  reusing identical completed decision (no API call)',flush=True)
    return cached['action']
  messages=[{'role':'system','content':self.prompt},{'role':'user','content':json.dumps(obs,ensure_ascii=False)}]
  if c.api_format=='responses':
   payload=_responses_payload(messages,c.model,c.reasoning_effort,'message_array')
   payload['text']['format']={'type':'json_object'}
  else:
   payload={'model':c.model,'messages':messages,'stream':False}
   if c.response_format!='omit':payload['response_format']={'type':'json_object'}
   if c.reasoning_effort!='omit':payload['reasoning_effort']=c.reasoning_effort
  if c.reasoning_effort=='omit':payload.pop('reasoning',None)
  if c.max_output_tokens:payload['max_output_tokens' if c.api_format=='responses' else 'max_tokens']=c.max_output_tokens
  start=time.monotonic();rec={'observation':obs,'model_requested':c.model,'reasoning_effort':c.reasoning_effort}
  write(self.dest/f'{obs["seq"]:03d}_input.json',rec)
  try:
   rec['attempts']=[]
   for attempt in range(2):
    response=_post_json(c.endpoint,payload,c.api_key,c.timeout_s,timeout_retries=0)
    rec.update(latency_s=time.monotonic()-start,response=response)
    record={'response':response};rec['attempts'].append(record)
    content=_extract_chat_content(response,c.api_format)
    try:
     action=_json_content(content);C.validate_action(action,obs['seq'])
     if action['target_speed']<0:raise C.ActionError('WS port requires target_speed in [0, 20]; reverse unsupported')
    except (ValueError,TypeError) as error:
     record['validation_error']=str(error)
     if attempt:raise
     correction=('The simulator has not advanced. Correct only the action protocol using the SAME observation. '
       f'Current seq must be exactly {obs["seq"]}. Validation error: {error}. '
       'Return one complete action object with seq, target_speed (0..20 m/s), duration '
       '(0.5..4 seconds, multiple of 0.05), lateral_offset (-4.5..4.5 metres), '
       'stop_at (null or 0..120 metres), guard (all/lead/none), note (at most 400 characters). '
       'Preserve your intended maneuver within these supported action limits. Previous output: '+str(content))
     if c.api_format=='chat':payload['messages'].append({'role':'user','content':correction})
     else:payload['input'].append({'role':'user','content':[{'type':'input_text','text':correction}]})
     continue
    rec['action']=action;return action
  except Exception as exc:
   rec['error']=str(exc).replace(c.api_key or 'NO_SECRET','[REDACTED]');raise
  finally:write(self.dest/f'{obs["seq"]:03d}_result.json',rec)

