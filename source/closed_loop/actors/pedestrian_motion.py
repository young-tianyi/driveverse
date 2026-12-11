"""Walking routes around parked vehicle footprints, not through their centres."""
import heapq

import numpy as np
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

from closed_loop.simulation.motion_smoothing import SmoothPath


PEDESTRIAN_CROSSING_RULES = '''PEDESTRIAN BODY/TIMING RULES (override pressure/clearance requests):
Pedestrians should create demanding late crossings. Use actual walking speed,
acceleration and FULL footprints to arrive in the forward conflict region before
the approaching vehicle occupies it. This MAY force ego to brake; do not require
a collision-free constant-speed ego forecast or a comfortable headway. If walking
can clear before ego arrives, cross decisively even with a small positive gap.
Judge arrival order from executed ego motion, not an assumed future ego decision.
An existing vehicle body, including moving, braking or stopped EGO, is an obstacle.
If the vehicle arrives first and walking now enters its side/nose/tail, brake
and wait OUTSIDE the body, or replan a continuous route around it. Do not walk into
the car because ego slowed, to force contact, or under an instruction to clear.
If ego has already reached the crossing, let its full body pass before walking
across that occupied space. If already crossing with a clear exit, continue clearing
rather than stopping in its path. Check both the remainder of the crossing and
the destination/refuge; do not end a path inside a vehicle or ego's corridor.
Only Director can change walking waypoints. Actor controls speed on the supplied
path; if it cannot clear without entering a body, hold outside and request a path
revision in its reason. No teleport, chasing ego, sudden sprint or pose reset.
pedestrian_interaction forecasts use CURRENT vehicle speed/curvature and walking
limits, not future ground truth. pedestrian_first permits pressure even when
ego_may_need_brake is true. Reassess as traffic moves; pressure never authorizes
walking into a vehicle that has already occupied the crossing.
'''


def vehicle_obstacles(env, own_index, *, initial=False):
    positions,heads=([np.asarray(v['initial_xyz_m'][:2]) for v in env._roster],
                     [np.asarray(v['initial_heading_xy']) for v in env._roster]) if initial else env._npc_poses()
    result=[]
    for j,v in enumerate(env._roster):
        if j==own_index or v['category']!='automobile' or (v['speed'] if initial else env.npc_speed[j])>.5:
            continue
        a=v['appearance'];h=heads[j];left=np.array([-h[1],h[0]])
        result.append(Polygon([positions[j]+sx*a['length_m']/2*h+sy*a['width_m']/2*left
            for sx,sy in ((-1,-1),(-1,1),(1,1),(1,-1))]))
    return result


def _shortest(start, end, obstacles):
    """Visibility route around the union of nearby inflated parked bodies."""
    line=LineString([start,end])
    relevant=[p for p in obstacles if not p.covers(Point(start))]
    if not any(p.distance(line)<.01 for p in relevant):return np.asarray([start,end])
    union=unary_union(relevant)
    polygons=list(union.geoms) if union.geom_type=='MultiPolygon' else [union]
    # A goal hidden inside a parked body is unreachable until that body moves.
    # Leave it to the walking speed controller; do not replace the target.
    if union.contains(Point(end)):return np.asarray([start,end])
    nodes=[np.asarray(start),np.asarray(end)]
    for polygon in polygons:nodes.extend(np.array(polygon.exterior.coords)[:-1])
    interior=union.buffer(-1e-5);links=[[] for _ in nodes]
    for i,p in enumerate(nodes):
        for j in range(i):
            q=nodes[j]
            if LineString([p,q]).intersects(interior):continue
            d=float(np.linalg.norm(p-q));links[i].append((j,d));links[j].append((i,d))
    queue=[(0.,0)];cost={0:0.};prior={}
    while queue:
        distance,i=heapq.heappop(queue)
        if distance>cost[i]:continue
        if i==1:
            indices=[1]
            while indices[-1]!=0:indices.append(prior[indices[-1]])
            return np.array([nodes[k] for k in indices[::-1]])
        for j,d in links[i]:
            if distance+d<cost.get(j,float('inf')):
                cost[j]=distance+d;prior[j]=i;heapq.heappush(queue,(distance+d,j))
    return np.asarray([start,end])


def walking_path(points, heading, dimensions, obstacles):
    """Keep start/goal and walking intent; round detours outside parked bodies."""
    points=np.asarray(points,float);radius=.5*np.hypot(*dimensions[:2])+.2
    corridor=LineString(points[:,:2]).buffer(radius+2.)
    obstacles=[p for p in obstacles if p.intersects(corridor) and not p.covers(Point(points[0,:2]))]
    if not obstacles:return points
    original_arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(points[:,:2],axis=0),axis=1))]
    # Extra turning room keeps the continuous spline outside the actual body,
    # including the pedestrian's extent rather than only the walking centre.
    result=points.copy()
    for margin in (.6,1.2,2.):
        inflated=[p.buffer(radius+margin,join_style=2) for p in obstacles]
        keep=[points[0]]+[p for p in points[1:-1] if not any(o.contains(Point(p[:2])) for o in inflated)]+[points[-1]]
        xy=[points[0,:2]]
        for end in keep[1:]:xy.extend(_shortest(xy[-1],end[:2],inflated)[1:])
        # Midpoints on each visibility edge stabilise the cubic around corners.
        dense=[xy[0]]
        for a,b in zip(xy,xy[1:]):
            n=max(2,int(np.ceil(np.linalg.norm(b-a)/.7)))
            dense.extend(a+(b-a)*u for u in np.linspace(0.,1.,n+1)[1:])
        result=np.asarray(dense)
        if points.shape[1]==3:
            # Height is evaluated from the map during execution; retain XYZ
            # metadata for source paths with actual vertical structure.
            line=LineString(points[:,:2])
            result=np.column_stack((result,[np.interp(line.project(Point(p)),original_arc,points[:,2]) for p in result]))
        curve=SmoothPath(result,heading)
        samples=curve.curve(curve.parameter)[...,:2]
        swept=LineString(samples).buffer(radius)
        if not any(swept.intersects(o) for o in obstacles):break
    return result


def prepare_walking_spec(env, i, spec, *, initial=False, heading=None):
    v=env._roster[i]
    if not v.get('source_category','').startswith('human.pedestrian') or spec['mode']!='path':return
    if heading is None:
        heading=v['initial_heading_xy'] if initial else env._npc_poses()[1][i]
    points=spec.get('_path_xyz',spec['_path'])
    a=v['appearance']
    planned=walking_path(points,heading,[a['length_m'],a['width_m']],vehicle_obstacles(env,i,initial=initial))
    spec.update(_path=planned[:,:2],path_xy_m=planned[:,:2].tolist(),
        _arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(planned[:,:2],axis=0),axis=1))],
        _smooth_path=SmoothPath(planned,heading))
    if planned.shape[1]==3:spec.update(_path_xyz=planned,path_xyz_m=planned.tolist())
