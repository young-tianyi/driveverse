"""Causal background traffic: directed map lanes, queues and local right of way.

Only current/past source states and static map topology are used. Director actors
keep their independent controls; these rules govern the surrounding traffic.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from shapely.geometry import LineString, Point

from closed_loop.simulation.motion_smoothing import SmoothPath


class LaneNetwork:
    def __init__(self, lanes, metadata=None, polygons=None, recently_moving=()):
        self.lanes = {lane[0]: lane for lane in lanes}
        self.metadata = metadata or {}
        self.polygons = polygons or {}
        self.recently_moving = set(recently_moving)

    @classmethod
    def from_bundle(cls, bundle):
        from closed_loop.scenes.waymo_intersection_proposals import _map_features
        source = bundle.get('source_scene_state_path')
        if not source or not Path(source).is_file():
            return cls([])
        scene = json.loads(Path(source).read_text())
        map_path = Path(source).parent / scene.get('map_path', '')
        if not map_path.is_file():
            return cls([])
        lanes = _map_features(str(map_path), tuple(np.asarray(scene['world_to_local']).reshape(-1)))
        raw = json.loads(map_path.read_text())
        geometry = json.loads(Path(bundle['map_geometry_path']).read_text())
        anchor = bundle['source_timestamp_us']
        recent = {a['actor_id'] for state in scene.get('states',[])
                  if 0 <= anchor-state['source_timestamp_us'] <= 5_000_000
                  for a in state.get('actors',[]) if a.get('speed_mps',0.) > .7}
        return cls(lanes, {str(f['id']): f['lane'] for f in raw['map_features'] if 'lane' in f},
                   geometry.get('lane_polygons', {}),recent)

    def match(self, position, heading):
        candidates = []
        point = Point(position)
        for lid, points, line, *_ in self.lanes.values():
            distance = line.distance(point)
            if distance > 4.:
                continue
            station = line.project(point)
            a, b = line.interpolate(max(0., station-.5)), line.interpolate(min(line.length, station+.5))
            tangent = np.array([b.x-a.x, b.y-a.y]); tangent /= max(1e-9, np.linalg.norm(tangent))
            alignment = float(tangent@heading)
            if alignment < .5:
                continue
            candidates.append((distance+3.*(1.-alignment), distance, lid, station))
        return min(candidates) if candidates else None

    def continuation(self, lane_id, length=230.):
        lane = self.lanes[lane_id]
        points = lane[1][:, :2].copy(); visited = {lane_id}
        while LineString(points).length < length:
            tangent = points[-1]-points[-2]; tangent /= np.linalg.norm(tangent)
            exits = [self.lanes[k] for k in lane[4] if k in self.lanes and k not in visited]
            if not exits:
                # Some source maps omit exit IDs. Join only touching, directed
                # endpoints, rather than extrapolating through a junction.
                exits = [v for k,v in self.lanes.items() if k not in visited
                         and np.linalg.norm(v[1][0,:2]-points[-1]) < 1.5]
            choices = []
            for other in exits:
                xy = other[1][:,:2]
                if np.linalg.norm(xy[0]-points[-1]) > 2.:
                    continue
                h = xy[min(5,len(xy)-1)]-xy[0]; h /= max(1e-9,np.linalg.norm(h))
                choices.append((float(tangent@h), other[0]))
            if not choices:
                break
            _, lid = max(choices); lane = self.lanes[lid]; visited.add(lid)
            points = np.vstack([points,lane[1][1:,:2]])
        return points

    def plan(self, vehicle):
        position = np.array(vehicle['initial_xyz_m'][:2]); heading = np.array(vehicle['initial_heading_xy'])
        match = self.match(position, heading)
        speed = vehicle['speed']
        if match is None:
            return {'parked':speed < .05, 'role':'off_lane_stopped' if speed < .05 else 'unmapped_moving',
                    'lane_id':None, 'path':None, 'desired_speed':speed}
        _, distance, lid, station = match
        # A zero-speed car centred in a driving lane is a queue member. A
        # stationary kerbside/parking-row car outside its lane centre stays put.
        # The broad ego-road corridor cannot distinguish these two cases.
        in_lane = distance <= 1.15
        if lid in self.polygons:
            from shapely.geometry import Polygon
            in_lane = in_lane and Polygon(self.polygons[lid]).covers(Point(position))
        # A car that just stopped near the lane edge is not a parked row.
        # Future source frames are deliberately excluded from this evidence.
        in_lane = in_lane or (vehicle['id'] in self.recently_moving and distance <= 1.75)
        parked = speed < .05 and not in_lane
        if parked:
            return {'parked':True,'role':'kerbside_parked','lane_id':lid,'path':None,'desired_speed':speed}
        full = LineString(self.continuation(lid))
        station = full.project(Point(position))
        remaining = full.length-station
        if remaining < .5:
            return {'parked':False,'role':'lane_end','lane_id':lid,'path':None,'desired_speed':speed}
        arc = np.arange(1.5, remaining, 2.)
        arc = np.r_[arc, remaining]
        points = [position]
        start = np.array(full.interpolate(station).coords[0]); offset = position-start
        for ds in arc:
            point = np.array(full.interpolate(station+ds).coords[0])
            blend = min(1., ds/max(10.,speed*1.5)); blend = blend*blend*(3.-2.*blend)
            point = point+offset*(1.-blend)
            if np.linalg.norm(point-points[-1]) > .1:
                points.append(point)
        path = SmoothPath(points,heading)
        mph = float(self.metadata.get(lid,{}).get('speed_limit_mph',25.))
        cruise = max(3.8,speed)
        cruise = max(speed,min(cruise,mph*.44704))
        return {'parked':False,'role':'queued' if speed < .05 else 'lane_traffic',
                'lane_id':lid,'path':path,'path_points':np.asarray(points).tolist(),
                'desired_speed':cruise}


class BackgroundTraffic:
    def __init__(self, roster, network):
        self.plans = {}
        for i,vehicle in enumerate(roster):
            if vehicle['category'] != 'automobile':
                continue
            plan = network.plan(vehicle); self.plans[i] = plan
            vehicle.update(parked=plan['parked'],desired_speed=plan['desired_speed'],
                           background_role=plan['role'],background_lane_id=plan['lane_id'])
            vehicle['appearance']['parked'] = plan['parked']
            if plan.get('path_points') is not None:
                vehicle['background_path_xy_m'] = plan['path_points']

    def distance(self, env, i):
        v = env._roster[i]
        return max(0.,float(v['direction']*(env.npc_s[i]-v['s0'])))

    def poses(self, env, positions, headings):
        controlled = set(getattr(env,'multi_specs',{}))
        if env.actor_index is not None:
            controlled.add(env.actor_index)
        for i,plan in self.plans.items():
            if i in controlled:
                continue
            if plan['parked']:
                positions[i] = env._roster[i]['initial_xyz_m'][:2]
                continue
            if plan['path'] is None:
                continue
            distance = self.distance(env,i)
            if distance > 1e-9:
                point,head = plan['path'].pose(distance)
                positions[i],headings[i] = point[:2],head
        return positions,headings

    def accelerations(self, env):
        body_aware = getattr(getattr(env,'config',None),'background_traffic_version',4) >= 5
        positions,headings = env._npc_poses()
        sizes = np.array([[v['appearance']['length_m'],v['appearance']['width_m']] for v in env._roster])
        positions = np.vstack([positions,env.ego_position]); headings = np.vstack([headings,env.ego_heading])
        sizes = np.vstack([sizes,[4.6,1.9]]); speeds = np.r_[env.npc_speed,env.ego_speed]
        controlled = set(getattr(env,'multi_specs',{}))
        if env.actor_index is not None:
            controlled.add(env.actor_index)
        result = np.zeros(len(env._roster))
        for i,plan in self.plans.items():
            if i in controlled or plan['parked']:
                continue
            path = plan['path']; v = float(speeds[i]); length,width = sizes[i]
            if path is None:
                # With no supported lane continuation, brake to a stop instead
                # of driving indefinitely along the initial heading.
                result[i] = -2. if v > 0 else 0.
                continue
            station = self.distance(env,i); horizon = min(path.length-station,max(12.,v*4.+8.))
            if horizon <= 0.:
                # No lane remains to project onto. Finish braking at the map
                # endpoint rather than constructing a one-point LineString.
                result[i] = -6. if v > 0. else 0.
                continue
            samples = np.arange(0.,max(0.,horizon),1.)
            samples = np.unique(np.r_[samples,max(.01,horizon)])
            points = np.array([path.pose(min(path.length,station+ds))[0][:2] for ds in samples])
            local = LineString(points)
            delta = positions-positions[i]; nearby = np.where(np.linalg.norm(delta,axis=1)<horizon+12.)[0]
            target = plan['desired_speed']
            # Slow naturally on bends and at real map ends, without changing
            # initial speeds or projecting a vehicle onto a new position.
            _,h0 = path.pose(station); _,h1 = path.pose(min(path.length,station+max(2.,v)))
            angle = abs(math.atan2(h0[0]*h1[1]-h0[1]*h1[0],h0@h1))
            curvature = angle/max(2.,v)
            if curvature > .001:
                target = min(target,math.sqrt(2.5/curvature))
            target = min(target,math.sqrt(4.*max(0.,path.length-station-1.)))
            for j in nearby:
                if i == j:
                    continue
                point = Point(positions[j]); ahead = local.project(point)
                lateral = local.distance(point)
                _,tangent = path.pose(min(path.length,station+ahead))
                along = float(headings[j]@tangent)
                across = abs(float(headings[j,0]*tangent[1]-headings[j,1]*tangent[0]))
                other_width = sizes[j,1] if not body_aware else abs(along)*sizes[j,1]+across*sizes[j,0]
                other_length = sizes[j,0] if not body_aware else abs(along)*sizes[j,0]+across*sizes[j,1]
                if ahead < .05 or lateral > (width+other_width)/2+.15:
                    continue
                # Crossing actors are handled by the conflict check below.
                if speeds[j] > .5 and abs(along) < .7:
                    continue
                gap = ahead-(length+other_length)/2
                lead_speed = max(0.,float(speeds[j]*along))
                follow = lead_speed+.8*(gap-(2.+1.2*v))
                stop = math.sqrt(lead_speed**2+6.*max(0.,gap-1.5))
                target = min(target,max(0.,follow),stop)
            # Right-of-way for background traffic crossing another vehicle's
            # path. Selected adversarial actors are only observed, never held.
            for j in nearby:
                if body_aware:
                    # v5 evaluates full oriented bodies along their actual
                    # paths below, rather than intersecting centre lines.
                    break
                if i == j or speeds[j] < .3 or float(headings[i]@headings[j]) > .7:
                    continue
                if j in self.plans and j not in controlled and self.plans[j]['path'] is not None:
                    other = self.plans[j]['path']; s = self.distance(env,j)
                    ps = [other.pose(min(other.length,s+ds))[0][:2]
                          for ds in np.arange(0.,max(8.,float(speeds[j])*4.),2.)]
                else:
                    ps = [positions[j],positions[j]+headings[j]*max(8.,float(speeds[j])*4.)]
                cross = local.intersection(LineString(ps))
                if cross.is_empty:
                    continue
                points_cross = [cross] if cross.geom_type=='Point' else [g for g in getattr(cross,'geoms',[]) if g.geom_type=='Point']
                for point in points_cross:
                    own_d = local.project(point); other_d = LineString(ps).project(point)
                    if own_d < .1 or other_d < .1:
                        continue
                    own_t = own_d/max(2.,v); other_t = other_d/max(.5,float(speeds[j]))
                    if other_t > 4. or abs(own_t-other_t) > 1.7+(length+sizes[j,0])/max(4.,v+speeds[j]):
                        continue
                    side = headings[i,0]*delta[j,1]-headings[i,1]*delta[j,0]
                    yields = other_t < own_t-.6 or (abs(own_t-other_t)<=.6 and (side<0 or (abs(side)<.1 and j<i)))
                    if yields:
                        gap = own_d-length/2-sizes[j,1]/2-1.5
                        target = min(target,math.sqrt(5.*max(0.,gap)))
            result[i] = float(np.clip((target-v)*1.5,-6.,env._roster[i]['accel_limit_mps2']))
        return result
