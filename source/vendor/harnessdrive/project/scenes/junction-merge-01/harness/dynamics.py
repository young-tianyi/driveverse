"""Independent monotone braking repair; only uses current/causal state."""
import math
KNOTS=(0.,5.,10.,15.,20.)
def speed(n):return math.hypot(n['vx'],n['vy'])
def wrap(x):return math.atan2(math.sin(x),math.cos(x))
def basis(v):
 b=[0.]*5
 if v>=20:b[-1]=1.;return b
 i=max(0,min(3,int(v//5)));z=max(0.,min(1.,(v-KNOTS[i])/5));b[i]=1-z;b[i+1]=z;return b
def old_acc(v,u,model):
 t,b,s=u['throttle'],u['brake'],u['steer']
 f=[1,v,v*v,t,t*v,t*t,b,b*v,b*b,abs(s)*v]
 a=max(-12.,min(12.,sum(x*y for x,y in zip(f,model['speed_coefficients']))))
 return min(0.,a) if t<.01 else a
def acceleration(n,u,model):
 v=speed(n)
 if 'brake_repair' not in model or u['brake']<=0 or u['throttle']>=.01:return old_acc(v,u,model)
 cfg=model['brake_repair'];gain=sum(x*y for x,y in zip(cfg['gain_by_speed'],basis(v)))
 coast=old_acc(v,dict(u,brake=0.),model)
 command=coast-u['brake']*gain
 previous=n.get('speed_acceleration',command)
 if not math.isfinite(previous):raise ValueError('Nonfinite causal acceleration')
 return max(-60.,min(coast,cfg['rho']*max(-60.,min(12.,previous))+(1-cfg['rho'])*command))
def advance(n,u,model,dt=.05):
 if abs(dt-.05)>1e-9:raise ValueError('Only physical .05s ticks supported')
 n=dict(n);v=speed(n);r=n.get('yaw_rate',0.);beta=wrap(math.atan2(n['vy'],n['vx'])-n['yaw']) if v>.1 else 0.
 c=model['yaw_lag_coefficients'];rate=max(-3.,min(3.,c[0]*r+u['steer']*v*sum(a*b for a,b in zip(c[1:],basis(v)))))
 a=acceleration(n,u,model);v2=max(0.,v+a*dt);bc=model['slip_coefficients']
 beta2=max(-.6,min(.6,sum(a*b for a,b in zip(bc,[beta,u['steer'],u['steer']*v,r])))) if v2>.1 else 0.
 mid=n['yaw']+.5*rate*dt+.5*(beta+beta2)
 # Integrate the exact stop time instead of moving for the entire tick after stopping.
 travel=(v+v2)*.5*dt if a>=0 or v2>0 else v*v/(-2*a) if v>0 else 0.
 n['x']+=travel*math.cos(mid);n['y']+=travel*math.sin(mid);n['yaw']+=rate*dt
 n['vx']=v2*math.cos(n['yaw']+beta2);n['vy']=v2*math.sin(n['yaw']+beta2);n['yaw_rate']=rate
 n['speed_acceleration']=(v2-v)/dt
 return n

# Compatibility for original offline diagnostic features.
def features(v,u):
    t=u['throttle'];b=u['brake'];s=u['steer']
    return [1,v,v*v,t,t*v,t*t,b,b*v,b*b,abs(s)*v]
