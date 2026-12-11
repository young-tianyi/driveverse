"""Camera-time samples of executed WS poses, without rerunning its dynamics."""
import copy
import math

import numpy as np
from scipy.spatial.transform import Rotation, Slerp


def _body(a,b,alpha):
    value=copy.deepcopy(a)
    for key in ('position_xyz_m','position_xy_m','speed_mps','route_s_m'):
        if key in a and key in b:
            result=np.asarray(a[key])*(1-alpha)+np.asarray(b[key])*alpha
            value[key]=result.tolist()
    if 'orientation_xyzw' in a:
        value['orientation_xyzw']=Slerp([0.,1.],Rotation.from_quat(
            [a['orientation_xyzw'],b['orientation_xyzw']]))([alpha]).as_quat()[0].tolist()
    if 'heading_xy' in a and 'heading_xy' in b:
        heading=np.asarray(a['heading_xy'])*(1-alpha)+np.asarray(b['heading_xy'])*alpha
        if np.linalg.norm(heading)>1e-8:value['heading_xy']=(heading/np.linalg.norm(heading)).tolist()
    return value


def sample_executed_states(states,fps):
    """Linearly sample positions and slerp attitudes on the camera clock.

    These are executed physics poses. RGB is never duplicated/interpolated,
    and the physics timestep and original decision boundaries stay untouched.
    """
    times=np.array([s['time_s'] for s in states])
    count=math.floor(times[-1]*fps+1e-7)+1
    result=[]
    for i in range(count):
        time_s=i/fps;index=int(np.searchsorted(times,time_s))
        if index==len(times) and abs(times[-1]-time_s)<1e-7:
            state=copy.deepcopy(states[-1])
        elif index<len(times) and abs(times[index]-time_s)<1e-7:
            state=copy.deepcopy(states[index])
        else:
            if not 0<index<len(times):raise ValueError('camera time outside executed states')
            a,b=states[index-1:index+1];alpha=(time_s-a['time_s'])/(b['time_s']-a['time_s'])
            def key(body):return body.get('id',body.get('actor_id'))
            other={key(body):body for body in b['actors']}
            state=dict(ego=_body(a['ego'],b['ego'],alpha),actors=[
                _body(body,other[key(body)],alpha) if key(body) in other else copy.deepcopy(body)
                for body in a['actors']])
        state['time_s']=time_s;result.append(state)
    return result
