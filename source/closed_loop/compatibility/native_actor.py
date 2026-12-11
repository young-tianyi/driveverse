"""Bridge to the optional native HarnessDrive Actor."""
from __future__ import annotations

import ast
import base64
import copy
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import sys
import time
import types

import cv2
import numpy as np
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union, polygonize
from shapely.prepared import prep

from closed_loop.runtime.config import ROOT
from closed_loop.compatibility.native_control import PROJECT
from closed_loop.harness_runtime.ws import write
from closed_loop.simulation.background_traffic import LaneNetwork
from closed_loop.simulation.motion_smoothing import SmoothPath
from closed_loop.simulation.world_scenario import physical, ws_frame
from closed_loop.agents.scenario_director import _post_json, _responses_payload, _extract_chat_content, _json_content
from closed_loop.agents.vlm_driving_agent import VLMDrivingAgent


SKILLS = Path(os.environ.get('DRIVEVERSE_NATIVE_ACTOR_SKILLS') or
              ROOT/'vendor/harnessdrive/skills').expanduser().resolve()


def check_online_assets(skill):
    scene = PROJECT/'scenes/junction-merge-01'
    files = [scene/'case.json', scene/'reference-initial.json', scene/'model.json', scene/'route_precision.py',
             *(scene/'harness'/f'{name}.py' for name in ('control', 'coordinates', 'dynamics', 'metrics',
                                                         'policies', 'predictor', 'route_coverage', 'tools')),
             SKILLS/skill/'task-skill.txt']
    if not (PROJECT/'prompt.txt').is_file():
        files.append(PROJECT/'campaign.py')
    modules = ('adversarial_search', 'decision_protocol')
    missing = [str(p) for p in files if not p.is_file()]
    missing += [m for m in modules if not any(
        (d/f'{m}.py').is_file() or (d/m/'__init__.py').is_file() for d in (PROJECT, scene))]
    if missing:
        raise ValueError('native online Actor assets are missing; set DRIVEVERSE_NATIVE_ACTOR_PROJECT and '
                         'DRIVEVERSE_NATIVE_ACTOR_SKILLS. First missing: ' + missing[0])


def native_prompt():
    path = PROJECT/'prompt.txt'
    if path.is_file():
        return path.read_text(encoding='utf-8')
    tree = ast.parse((PROJECT/'campaign.py').read_text(encoding='utf-8'))
    return next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id == 'PROMPT' for t in n.targets))


def digest(value):
    return hashlib.sha256(json.dumps(value,ensure_ascii=False,allow_nan=False).encode()).hexdigest()


class Actor:
    def __init__(self, directory, prompt, *, protocol=None, model='gpt-6-astra', config_prefix='DRIVING'):
        self.directory=directory;directory.mkdir(parents=True,exist_ok=True)
        self.client=VLMDrivingAgent(model=model,log_dir=directory,config_prefix=config_prefix)
        self.prompt=prompt
        self.protocol=protocol
    def decide(self,current,image):
        c=self.client;seq=current['decision'];saved=self.directory/f'{seq:03d}_result.json'
        if saved.exists():
            record=json.loads(saved.read_text())
            if record.get('input_hash')==digest(current) and record.get('answer'):
                if self.protocol is None:return record['answer']
                try:
                    self.protocol.validate(record['answer'],current)
                    return record['answer']
                except AssertionError:
                    pass
        ok,buf=cv2.imencode('.jpg',image,[cv2.IMWRITE_JPEG_QUALITY,82]);assert ok
        messages=[dict(role='system',content=self.prompt),dict(role='user',content=[
            dict(type='text',text=json.dumps(current,ensure_ascii=False,separators=(',',':'))),
            dict(type='image_url',image_url=dict(url='data:image/jpeg;base64,'+base64.b64encode(buf).decode()))])]
        schema=self.protocol.schema(current) if self.protocol is not None else None
        if schema:
            # The archived campaign constrains these exact fields. Keep the
            # contract in the message too: some compatible gateways omit the
            # requested structured-output format on their fallback path.
            messages[-1]['content'].append(dict(type='text',text='Exact response schema: '+json.dumps(schema)))
        if c.api_format=='responses':
            payload=_responses_payload(messages,c.model,c.reasoning_effort,'message_array');payload['text']['format']={'type':'json_object'}
            if schema:payload['text']['format']=dict(type='json_schema',name='actor_decision',strict=True,schema=schema)
        else:
            payload=dict(model=c.model,messages=messages,stream=False)
            if c.response_format!='omit':
                payload['response_format']=({'type':'json_schema','json_schema':dict(name='actor_decision',strict=True,schema=schema)}
                    if schema else {'type':'json_object'})
            if c.reasoning_effort!='omit':payload['reasoning_effort']=c.reasoning_effort
        if c.reasoning_effort=='omit':payload.pop('reasoning',None)
        if c.max_output_tokens:payload['max_output_tokens' if c.api_format=='responses' else 'max_tokens']=c.max_output_tokens
        write(self.directory/f'{seq:03d}_input.json',current)
        rec=dict(input_hash=digest(current),model_requested=c.model,reasoning_effort=c.reasoning_effort,attempts=[])
        start=time.monotonic()
        try:
            for attempt in range(2 if schema else 1):
                response=_post_json(c.endpoint,payload,c.api_key,c.timeout_s,timeout_retries=0)
                item=dict(response=response);rec['attempts'].append(item)
                rec.update(response=response,latency_s=time.monotonic()-start)
                answer=_json_content(_extract_chat_content(response,c.api_format));item['answer']=answer
                if schema:
                    try:self.protocol.validate(answer,current)
                    except AssertionError as exc:
                        item['validation_error']=str(exc)
                        if attempt:raise
                        # Ask again against the SAME frozen observation. Never
                        # rewrite its hash/decision or accept a stale candidate.
                        messages.extend([dict(role='assistant',content=json.dumps(answer)),dict(role='user',content=
                            f'Validation failed: {exc}. The simulator has not advanced. Return a valid answer to the same exact response schema above.')])
                        if c.api_format=='responses':
                            payload['input'].append(dict(role='user',content=[dict(type='input_text',text=
                                'Previous invalid answer: '+json.dumps(answer)+'\n'+messages[-1]['content'])]))
                        continue
                rec['answer']=answer
                return answer
        except Exception as exc:
            rec['error']=str(exc).replace(c.api_key or 'NO_SECRET','[REDACTED]');raise
        finally:write(saved,rec)


def setup(scene):
    folder=PROJECT/'scenes'/scene;sys.path.insert(0,str(PROJECT));sys.path.insert(0,str(folder))
    case=json.loads((folder/'case.json').read_text());state=json.loads((folder/'reference-initial.json').read_text())
    # Native CARLA map API is absent. Only this map-membership hook is replaced;
    # candidate generation / ranking / control / dynamics stay archived code.
    roads=unary_union([LineString([(p['x'],p['y']) for p in route]).buffer(min(p.get('width',3.5) for p in route)/2)
                     for k,route in case.items() if k.endswith('_route') and route])
    def supported(n):
        co,si=math.cos(n['yaw']),math.sin(n['yaw'])
        return all(roads.covers(Point(n['x']+dx*co-dy*si,n['y']+dx*si+dy*co))
                   for dx in (-n['half_length'],0,n['half_length']) for dy in (-n['half_width'],0,n['half_width']))
    shim=types.ModuleType('road_support');shim.footprint_supported=supported;sys.modules['road_support']=shim
    search=importlib.import_module('adversarial_search')
    dynamics=importlib.import_module('harness.dynamics')
    tools=importlib.import_module('harness.tools')
    coverage=importlib.import_module('harness.route_coverage')
    protocol=importlib.import_module('decision_protocol')
    prompt=native_prompt()
    prompt=prompt.replace('closed CARLA research simulator','isolated geometric research simulator')
    prompt=prompt.replace('actual attached image with FOUR camera views','attached current WS geometric projection with FOUR views')
    prompt+='\nDeployment: both vehicles execute the archived approximate calibrated dynamics, not CARLA. Map support is supplied-route union, not native map. Actual Ego is online Astra r0b1 Harness, not the forecast reactive surrogate. No dynamic director or other traffic. All attacks remain within available exact candidates.\n'
    return folder,case,state,search,dynamics,tools,coverage,protocol,prompt


def native_body(p, h, speed, size):
    return dict(x=float(p[0]), y=-float(p[1]), yaw=-math.atan2(h[1], h[0]),
                vx=float(speed*h[0]), vy=-float(speed*h[1]),
                half_length=float(size[0]/2), half_width=float(size[1]/2))


class NativeActuator:
    """Experiment-only boundary: execute original control without route projection."""
    def __init__(self, env, actor_id, dynamics, model):
        self.core = c = env.core
        self.i = next(i for i, v in enumerate(c._roster) if v['id'] == actor_id)
        self.actor_id, self.dynamics, self.model = actor_id, dynamics, model
        p, h = c._npc_poses()
        v = c._roster[self.i]; a = v['appearance']
        self.state = native_body(p[self.i], h[self.i], c.npc_speed[self.i],
                                 [a['length_m'], a['width_m']])
        self.state.update(yaw_rate=0., speed_acceleration=0.)
        self.initial = copy.deepcopy(self.state)
        self.command = dict(steer=0., throttle=0., brake=0.)
        self.ticks = []
        # The ordinary composition still identifies this as a controlled vehicle.
        # Its old finite-path pose is replaced by physical XY/yaw, never snapped.
        spec = c.multi_specs[self.i]
        spec.update(mode='route_lateral', motion_model='continuous_v2')
        c.multi_states[self.i].update(position_xy=p[self.i].tolist(),
                                     heading_xy=h[self.i].tolist(), steering_rad=0.)
        original_advance, original_record = c._advance_npcs, c._record

        def normalize(core, envelope):
            from harness.control import validate_control
            if envelope['observation_id'] != core.observation_id:
                raise ValueError('Native Actor observation mismatch')
            self.command = validate_control(envelope['control'])
            core.multi_envelope = copy.deepcopy(envelope)
            # Used only by background bookkeeping; not the Actor integrator.
            core.multi_commands[self.i] = dict(acceleration_mps2=0., lateral_speed_mps=0.)
            return None

        def advance(core, accelerations, dt):
            before = copy.deepcopy(self.state)
            # Keep all existing background movement and responses.
            original_advance(accelerations, dt)
            self.state = self.dynamics.advance(before, self.command, self.model, dt=dt)
            s = self.state; v2 = math.hypot(s['vx'], s['vy'])
            p2 = np.array([s['x'], -s['y']]); h2 = np.array([math.cos(s['yaw']), -math.sin(s['yaw'])])
            travelled = math.hypot(s['x']-before['x'], s['y']-before['y'])
            state = core.multi_states[self.i]
            state.update(position_xy=p2.tolist(), heading_xy=h2.tolist(),
                         distance=state['distance']-core._roster[self.i]['direction'] *
                                  (core.npc_s[self.i]-self._before_station) + travelled,
                         lateral_speed=0.)
            # Restore station bookkeeping after the discarded placeholder step.
            core.npc_s[self.i] = self._before_station + core._roster[self.i]['direction']*travelled
            core.npc_speed[self.i] = v2
            self.ticks.append(dict(time_s=core.time_s+dt, control=copy.deepcopy(self.command),
                                   before=before, after=copy.deepcopy(s)))

        def advance_with_station(core, accelerations, dt):
            self._before_station = float(core.npc_s[self.i])
            advance(core, accelerations, dt)

        def record(core, action):
            original_record(action)
            core.records[-1]['native_actor_state'] = copy.deepcopy(self.state)

        c.normalize_actor_action = types.MethodType(normalize, c)
        c._advance_npcs = types.MethodType(advance_with_station, c)
        c._record = types.MethodType(record, c)
        c.records[-1]['native_actor_state'] = copy.deepcopy(self.state)


def mapped_reference_join(end, heading, network, road, clearance_m):
    """Join a short approach to a directed lane across existing pavement.

    A driveway/junction approach can meet a lane sideways, so a same-heading
    lane matcher cannot complete it. This supplies navigation, never a forced
    trajectory or extrapolated straight road beyond the extracted map.
    """
    choices=[]
    for lid,_,lane,*_ in network.lanes.values():
        station=lane.project(Point(end))
        if lane.distance(Point(end))>12.:continue
        continuation=LineString(network.continuation(lid))
        station=continuation.project(Point(end))
        for ahead in (8.,12.,18.):
            target_s=station+ahead
            if target_s+10.>=continuation.length:continue
            target=np.asarray(continuation.interpolate(target_s).coords[0])
            # Finish the crossing before joining; never double back toward its
            # original approach just to obtain a longer reference.
            if (target-end)@heading<.5:continue
            tangent=np.asarray(continuation.interpolate(target_s+.5).coords[0])-np.asarray(
                continuation.interpolate(target_s-.5).coords[0])
            tangent/=np.linalg.norm(tangent)
            if tangent@heading<-.5:continue
            span=np.linalg.norm(target-end)
            control=np.array([end,end+heading*span*.45,target-tangent*span*.45,target])
            u=np.linspace(0.,1.,max(24,math.ceil(span/.4)))[:,None]
            xy=(1-u)**3*control[0]+3*(1-u)**2*u*control[1]+3*(1-u)*u**2*control[2]+u**3*control[3]
            if not road.covers(LineString(xy).buffer(clearance_m,cap_style=2)):continue
            turn=np.diff(xy,axis=0);turn/=np.maximum(1e-9,np.linalg.norm(turn,axis=1))[:,None]
            bend=np.sum(np.arccos(np.clip(np.sum(turn[:-1]*turn[1:],axis=1),-1.,1.)))
            choices.append((span+4.*bend,lid,xy,continuation,target_s))
    if not choices:return None
    _,lid,xy,line,station=min(choices,key=lambda row:row[0])
    tail=[np.asarray(line.interpolate(s).coords[0]) for s in np.arange(station+1.25,min(line.length,station+160.),1.25)]
    return lid,np.vstack([xy,*tail])


def reference_route(path, network, *, road=None, clearance_m=.95):
    """Continue reference geometry using actual connected map lanes, not a ray."""
    arc = np.r_[np.arange(0., path.length, 1.25), path.length]
    points = np.array([path.pose(s)[0][:2] for s in arc])
    end, heading = path.pose(path.length)
    match = network.match(end[:2], heading)
    join=None
    # This is navigation geometry, not an execution path. A reference whose
    # endpoint is outside extracted lanes remains usable by the native spatial
    # controller; inventing a straight continuation would corrupt its search.
    if match is not None:
        line = LineString(network.continuation(match[2], length=230.))
        station = line.project(Point(end[:2])); anchor = np.array(line.interpolate(station).coords[0])
        offset = end[:2]-anchor
        for ds in np.arange(1.25, min(160., line.length-station), 1.25):
            q = np.array(line.interpolate(station+ds).coords[0])
            u = min(1., ds/10.); q += offset*(1.-u*u*(3.-2.*u))
            if np.linalg.norm(q-points[-1]) > .05:
                points = np.vstack([points, q])
    elif road is not None:
        join=mapped_reference_join(end[:2],heading,network,road,clearance_m)
        if join is not None:points=np.vstack([points,join[1][1:]])
    smooth = SmoothPath(points, path.pose(0.)[1])
    arc = np.r_[np.arange(0., smooth.length, 1.25), smooth.length]
    return [dict(x=float(p[0]), y=-float(p[1]), yaw=-math.atan2(h[1], h[0]), width=3.5)
            for p, h in (smooth.pose(s) for s in arc)], dict(
                source_geometry_length_m=path.length, reference_length_m=smooth.length,
                continuation_lane_id=match[2] if match is not None else join[0] if join is not None else None,
                continuation=('directed static map; no future source timing' if match is not None
                    else 'pavement-supported junction connection to directed static lane' if join is not None
                    else 'supplied reference only; native controls remain spatially free'))


class NativeActor:
    def image(self):
        from closed_loop.simulation.world_scenario import ws_frame
        current_front=self.env.front_renderer.render(self.core)
        front=cv2.resize(current_front,(480,round(current_front.shape[0]*480/current_front.shape[1])))
        original=cv2.imread(str(self.directory.parents[1]/'design/director_views.jpg'))
        # Director collage top contains original RGB; this panel remains t0.
        first_height=original.shape[0]-800;original=original[:first_height]
        original=cv2.resize(original,(480,front.shape[0]))
        for im,label in [(original,'SOURCE RGB t=0'),(front,f'CURRENT FRONT t={self.core.time_s:.2f}')]:
            cv2.putText(im,label,(10,24),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),2)
        bev=ws_frame(self.core,{self.aid:'A1'})
        return np.vstack([np.hstack([original,front]),bev])


    def __init__(self, env, selection, directory, *, runtime_native=False, actor_api=None):
        self.env, self.core, self.selection, self.directory = env, env.core, selection, directory
        self.runtime_native = runtime_native
        self.aid = selection['actor_id']
        check_online_assets(selection['skill'])
        # The archived curved-road engine retains its original 42 junction
        # candidates and 22 cut-in candidates. Only map/state inputs are adapted.
        folder, _, _, self.searcher, dynamics, _, _, self.protocol, _ = setup('junction-merge-01')
        self.model = json.loads((folder/'model.json').read_text())
        c = self.core; self.i = next(i for i, v in enumerate(c._roster) if v['id'] == self.aid)
        network = LaneNetwork.from_bundle(c.bundle)
        self.scene=selection.get('native_scenario','crossing')
        self.merge_route=selection.get('native_merge_route')
        if selection.get('native_reference_route'):
            self.npc_route=copy.deepcopy(selection['native_reference_route'])
            self.route_info=copy.deepcopy(selection['native_reference_info'])
        else:
            path=c.multi_specs[self.i].get('_smooth_path')
            if path is None:
                vehicle=c._roster[self.i]
                path=SmoothPath(np.asarray(vehicle['background_path_xy_m']),
                    np.asarray(vehicle['initial_heading_xy']))
            self.npc_route, self.route_info = reference_route(path, network)
        # A short Ego navigation can end before the Actor's forecast window.
        # Supply connected static map geometry just as for the Actor reference;
        # the real Ego navigation and all live physical states stay untouched.
        self.ego_route,self.ego_route_info = reference_route(
            SmoothPath(c.route[:,:2],c.ego_heading),network)
        # Replace the CARLA map lookup only. Prefer actual lane polygons, with
        # the existing map lane width for lanes lacking extracted boundaries.
        from closed_loop.scenes.waymo_scene_pool import WaymoMap
        scene_path = Path(c.bundle['source_scene_state_path'])
        scene = json.loads(scene_path.read_text())
        source_map = WaymoMap(json.loads((scene_path.parent / scene['map_path']).read_text()),
                              scene['world_to_local'])
        widths = {r['lane_id']:r['width_m'] for r in source_map.lanes}
        # Cached polygons deliberately use the narrower of the two boundaries;
        # they are conservative display corridors, not full driving surfaces.
        # Reconstruct asymmetric lane edges from source boundary references.
        areas = []
        for lid,lane in network.lanes.items():
            xy=lane[1][:,:2];tangent=np.gradient(xy,axis=0)
            tangent/=np.maximum(1e-9,np.linalg.norm(tangent,axis=1))[:,None]
            normal=np.column_stack([-tangent[:,1],tangent[:,0]])
            sides=[]
            for side,sign in [('left',1.),('right',-1.)]:
                distance=np.full(len(xy),1.75)
                for ref in network.metadata.get(lid,{}).get(side+'_boundaries',[]):
                    feature=source_map.by_id.get(str(ref['boundary_feature_id']),{})
                    raw=feature.get('road_line',feature.get('road_edge',{}))
                    points=source_map.points(raw.get('polyline',[]))
                    if len(points)<2:continue
                    boundary=LineString(points[:,:2])
                    for j in range(ref.get('lane_start_index',0),min(len(xy),ref.get('lane_end_index',len(xy)-1)+1)):
                        measured=boundary.distance(Point(xy[j]))
                        if .8<=measured<=8.:distance[j]=measured
                sides.append(xy+sign*normal*distance[:,None])
            areas.append(Polygon(np.vstack([sides[0],sides[1][::-1]])).buffer(0))
        lane_surface=unary_union(areas)
        geometry=json.loads(Path(c.bundle['map_geometry_path']).read_text())
        edges=[LineString(r['xy_m']) for r in geometry['geometry'] if r['role']=='road_divider']
        # Junction pavement is wider than a union of nominal lane strips.
        # Polygonize the actual source curbs, selecting the faces containing
        # existing driving centerlines. The local box merely closes map ends;
        # no road edge is shifted or enlarged.
        x,y=c.ego_position;region=box(x-90.,y-90.,x+90.,y+90.)
        faces=list(polygonize(unary_union([e.intersection(region) for e in edges]+[region.boundary])))
        centers=unary_union([l[2] for l in network.lanes.values()])
        driving_faces=[p for p in faces if p.intersection(centers).length>2.]
        # Curbs may form incomplete faces in extracted maps. Preserve mapped
        # lane pavement too; polygonization must not delete an existing lane.
        surface=unary_union([lane_surface,*driving_faces])
        self.road = prep(surface)
        if self.route_info['continuation_lane_id'] is None:
            if selection.get('native_reference_route'):
                route=np.array([[p['x'],-p['y']] for p in self.npc_route])
                path=SmoothPath(route,np.array([math.cos(self.npc_route[0]['yaw']),-math.sin(self.npc_route[0]['yaw'])]))
            self.npc_route,self.route_info=reference_route(path,network,road=surface,
                clearance_m=c._roster[self.i]['appearance']['width_m']/2)
        if self.ego_route_info['continuation_lane_id'] is None:
            self.ego_route,self.ego_route_info=reference_route(
                SmoothPath(c.route[:,:2],c.ego_heading),network,road=surface)
        if self.scene=='cutin' and selection.get('native_merge_route') is None:
            self.merge_route=copy.deepcopy(self.ego_route)
        ego_line=LineString([(r['x'],r['y']) for r in self.ego_route])
        distances=[ego_line.distance(Point(r['x'],r['y'])) for r in self.npc_route]
        hits=[i for i,d in enumerate(distances) if d<.8]
        self.conflict={k:self.npc_route[hits[0] if hits else int(np.argmin(distances))][k] for k in ('x','y')}
        write(directory/'road_surface.json',dict(type='Feature',geometry=surface.__geo_interface__,
            properties=dict(method='source curb polygonization; faces containing mapped driving centerlines',
                            source_edge_count=len(edges),face_count=len(faces),driving_faces=len(driving_faces))))
        if runtime_native:
            from types import SimpleNamespace
            self.actuator=SimpleNamespace(state=c.multi_states[self.i]['native'])
        else:
            self.actuator = NativeActuator(env, self.aid, dynamics, self.model)
        from closed_loop.compatibility.native_map_search import MapSearch
        self.searcher = MapSearch(self.searcher,surface,c.config.duration_s,self.actuator.state)
        # Width is descriptive route context; footprint support uses the actual
        # pavement above, including curved adjacent lanes and asymmetric edges.
        for route in (self.npc_route,self.ego_route,self.merge_route or []):
            for point in route:
                match=network.match(np.array([point['x'],-point['y']]),
                                    np.array([math.cos(point['yaw']),-math.sin(point['yaw'])]))
                if match is not None:point['width']=float(widths.get(match[2],point['width']))
        prompt = native_prompt()
        prompt += '''\nOWN-MAP DEPLOYMENT (overrides simulator/view/route constants above):
You control the selected Actor using the ORIGINAL exact steer/throttle/brake candidates.
Its ACTUAL movement uses the archived calibrated dynamics at .05s, with no path snapping,
speed-intent conversion or finite-path endpoint stop. The reference is navigation, not
a prescribed trajectory: original precision steering/offset candidates remain available
where the selected archived skill supplies them. Only the selected first .25s executes.
This is our own Waymo map in a geometric WS, NOT native CARLA. The image contains source
RGB at t=0, current semantic FRONT and current BEV. Other participants are live physical
background. Their current states and body gaps are supplied, but the ORIGINAL candidate
predictor models only Actor and a reactive surrogate Ego, not these other bodies or the
real Astra Ego's future decisions. Avoid non-Ego bodies using observed geometry.
Actual Ego uses the unchanged online Astra r0b1 Harness WS executor. Review measured
feedback; candidate forecasts remain hypotheses, not guarantees that Ego will yield.
The original source task skill's scenario coordinates are replaced by current-road
navigation and initial_director_mission. No old finite-path endpoint instruction applies.
Full current reference routes come from source geometry continued on connected static
map lanes; no source future timing is supplied. Candidate road support uses actual
mapped pavement, including curved adjacent lanes. If the source vehicle starts with
part of its body outside an extracted road edge, departure toward the pavement is
allowed only while that outside-body area does not increase. No initial pose is moved.
Map membership allows 0.05 m of box/curb geometric tolerance; physical contact boxes
and execution retain their full original dimensions.
Forecasts stop at this episode's actual endpoint, rather than an assumed eight seconds.\n'''
        self.client = Actor(directory/'model_calls', prompt, protocol=self.protocol, **(actor_api or {}))
        self.skill = (SKILLS/selection['skill']/'task-skill.txt').read_text()
        self.decisions, self.memory = [], []
        self.previous = None
        files = [Path(self.searcher.__file__),Path(dynamics.__file__),
                 folder/'harness/policies.py',folder/'harness/route_coverage.py']
        if (folder/'route_precision.py').exists(): files.append(folder/'route_precision.py')
        write(directory/'policy.json',dict(system=prompt,skill=self.skill,selection=selection,
            reference=self.route_info,ego_reference=self.ego_route_info,
            actor_actuator='original steer/throttle/brake + original calibrated dynamics',
            candidate_engine='original junction-merge-01 engine; original '+self.scene+' proposals',
            source_files={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
            source_modifications=[],map_adapter='instance-bound Waymo pavement; source curbside departure; actual episode endpoint',
            adapter_source=dict(path=str(Path(__file__).with_name('native_map_search.py')),
                sha256=hashlib.sha256(Path(__file__).with_name('native_map_search.py').read_bytes()).hexdigest()),
            initial_source_offroad_area_m2=self.searcher.initial_offroad_area,
            map_edge_tolerance_m=self.searcher.edge_tolerance_m,
            episode_end_s=c.config.duration_s))
        write(directory/'reference_routes.json',dict(npc=self.npc_route,ego=self.ego_route,conflict=self.conflict))

    def current(self):
        from harness.route_coverage import supplied_slice
        c = self.core; positions, heads = c._npc_poses()
        objects = []
        for i,v in enumerate(c._roster):
            if i == self.i or not physical(v) or np.linalg.norm(positions[i]-positions[self.i]) > 70: continue
            a = v['appearance']
            objects.append(dict(actor_id=v['id'],kind=v.get('source_category'),
                **native_body(positions[i],heads[i],c.npc_speed[i],[a['length_m'],a['width_m']])))
        npc = copy.deepcopy(c.multi_states[self.i]['native'] if self.runtime_native else self.actuator.state)
        ego = native_body(c.ego_position,c.ego_heading,c.ego_speed,[4.6,1.9])
        ego['yaw_rate'] = -float(c._ego_motion.get('yaw_rate_rps',0.)) if c._ego_motion else 0.
        return dict(t=c.time_s,time_s=c.time_s,frame=round(c.time_s/.05),scenario=self.scene,
            controlled_actor_id=self.aid,npc=npc,ego=ego,background_objects=objects,
            # 25 vertices covered only ~30 m. The unchanged four-second
            # predictor plus its 5 m steering target can need >60 m; supply
            # existing map geometry beyond that window rather than truncate it.
            npc_route_ahead=supplied_slice(npc,self.npc_route,points=64),
            ego_route_ahead=supplied_slice(ego,self.ego_route,points=64),
            merge_route_ahead=supplied_slice(npc,self.merge_route,points=64) if self.merge_route else None,
            conflict_point=self.conflict,desired_npc_speed_mps=self.selection.get('desired_npc_speed_mps',7.),ego_cruise_speed_mps=c.config.initial_speed_mps,
            mission=self.selection['mission'],ego_strategy='online Astra Harness; original forecast uses reactive surrogate')

    def search(self,state):
        result = self.searcher.compare(state,self.model)
        result['feedback'] = self.searcher.feedback(self.previous,state)
        return result

    def decide(self):
        state=self.current();search=self.search(state);seq=len(self.decisions);image=self.image()
        current=dict(state='awaiting_command',episode_id=self.core.episode_id,
            scenario=self.scene,decision=seq,t=self.core.time_s,frame=state['frame'],
            observation=state,observation_sha256=digest(state),search=search,
            last_commands=self.decisions[-4:],task_skill=self.skill,
            initial_director_mission=self.selection['mission'],recent_causal_memory=self.memory[-4:])
        print(f'NATIVE ACTOR t={self.core.time_s:.2f} candidates={len(search["candidates"])} '
              f'available={sum(r["status"]=="available" for r in search["candidates"])}',flush=True)
        answer=self.client.decide(current,image);selected=self.protocol.validate(answer,current)
        row=dict(answer,control=selected['control'],time_s=self.core.time_s)
        self.decisions.append(row);self.memory.append(dict(decision=seq,t=self.core.time_s,observation=state,selected=row))
        self.memory=self.memory[-4:];self.previous=selected
        write(self.directory/'decisions.json',self.decisions)
        return selected['control']
