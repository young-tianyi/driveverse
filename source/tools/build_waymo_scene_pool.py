"""Local Waymo WebDataset + matching Perception map -> recorded scene pool.

No network, TensorFlow, lidar or nuScenes assets are needed. Original JPEGs are
kept separately from rectified rendering references. WebDataset frame times
are nominal 10 Hz estimates, anchored by the map's source first timestamp.
"""
from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor
import io
import json
import math
from pathlib import Path
import tarfile

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from closed_loop.scenes.waymo_scene_pool import WaymoMap

from closed_loop.scenes.initial_scene_pool import digest, write_json

RDF_TO_FLU = np.array([[0., 0., 1.], [-1., 0., 0.], [0., -1., 0.]])
ADAPTER_VERSION = 1


def load_arrays(path, suffix):
    with tarfile.open(path) as archive:
        return {int(m.name.split('.')[-len(suffix.split('.'))-1]):
                np.load(io.BytesIO(archive.extractfile(m).read()), allow_pickle=False)
                for m in archive if m.isfile() and m.name.endswith('.' + suffix)}


def pose(matrix, velocity):
    return {'position_xyz_m': matrix[:3, 3].tolist(),
            'orientation_xyzw': Rotation.from_matrix(matrix[:3, :3]).as_quat().tolist(),
            'velocity_world_mps': velocity.tolist(), 'speed_mps': float(np.linalg.norm(velocity[:2]))}


def camera_calibration(calibration):
    extrinsic = np.array(calibration['extrinsic']['transform']).reshape(4, 4).copy()
    extrinsic[:3, :3] = extrinsic[:3, :3] @ RDF_TO_FLU
    fx, fy, cx, cy, k1, k2, p1, p2, k3 = calibration['intrinsic']
    return {'model': 'pinhole', 'width_px': calibration['width'], 'height_px': calibration['height'],
            'intrinsics': dict(fx_px=fx, fy_px=fy, cx_px=cx, cy_px=cy),
            'sensor_to_ego': {'translation_xyz_m': extrinsic[:3, 3].tolist(),
                              'orientation_xyzw': Rotation.from_matrix(extrinsic[:3, :3]).as_quat().tolist()},
            'rectification': {'method': 'OpenCV Brown-Conrady; original K, original size',
                              'source_distortion_k1_k2_p1_p2_k3': [k1, k2, p1, p2, k3]},
            'timing_note': 'WebDataset pose per frame; exposure and rolling shutter timing unavailable'}


def adapt_segment(root, map_path, output, interval_s=2., fps=10., frame_numbers=None):
    data = json.loads(map_path.read_text()); segment = data['context']['name']
    archives = {kind: root/kind/(segment+'.tar')
                for kind in ('pose', 'intrinsic', 'all_object_info', 'image_front')}
    signature = {'adapter_version': ADAPTER_VERSION, 'interval_s': interval_s, 'fps': fps,
                 'sources': {str(p): [p.stat().st_size, p.stat().st_mtime_ns]
                             for p in [map_path, *archives.values()]}}
    if frame_numbers is not None:
        if (not frame_numbers or any(isinstance(n,bool) or not isinstance(n,int) or n<0 for n in frame_numbers)):
            raise ValueError('frame_numbers must be nonempty nonnegative integer frame IDs')
        signature['explicit_frame_numbers']=sorted(set(frame_numbers))
    folder = output/'scenes'/segment; folder.mkdir(parents=True, exist_ok=True)
    cache = folder/'candidates.json'
    if cache.exists():
        saved = json.loads(cache.read_text())
        if saved['signature'] == signature: return saved['candidates']
        raise ValueError('source or sampling changed; use a new --out directory: '+str(folder))
    calibration = next(c for c in data['context']['camera_calibrations'] if c['name'] == 'FRONT')
    camera = camera_calibration(calibration)
    sensor = np.array(calibration['extrinsic']['transform']).reshape(4, 4).copy()
    sensor[:3, :3] = sensor[:3, :3] @ RDF_TO_FLU
    cameras = load_arrays(archives['pose'], 'pose.front.npy')
    numbers = sorted(cameras)
    if len(numbers) < 2 or numbers != list(range(len(numbers))):
        raise ValueError('FRONT poses must be a contiguous sequence starting at frame zero')
    vehicle_world = {n: cameras[n] @ np.linalg.inv(sensor) for n in numbers}
    # Segment-local FLU removes the arbitrary tilt and large global origin.
    # map_pose_offset is applied to vehicle/object poses in the map frame.
    offset = np.array([(data.get('map_pose_offset') or {}).get(a, 0.) for a in ('x', 'y', 'z')])
    for matrix in vehicle_world.values(): matrix[:3, 3] += offset
    world_to_local = np.linalg.inv(vehicle_world[0])
    vehicles = {n: world_to_local @ v for n, v in vehicle_world.items()}
    map_data = WaymoMap(data, world_to_local)
    objects = {}
    with tarfile.open(archives['all_object_info']) as archive:
        for m in archive:
            if m.isfile() and m.name.endswith('.all_object_info.json'):
                objects[int(m.name.split('.')[-3])] = json.loads(archive.extractfile(m).read())
    if set(objects) != set(numbers): raise ValueError('object/pose frame identities differ')
    intrinsic = None
    with tarfile.open(archives['intrinsic']) as archive:
        for m in archive:
            if m.name.endswith('.intrinsic.front.npy'):
                intrinsic = np.load(io.BytesIO(archive.extractfile(m).read()), allow_pickle=False)
    expected = list(calibration['intrinsic'][:4]) + [calibration['width'], calibration['height']]
    if intrinsic is None or not np.allclose(intrinsic, expected, atol=1e-4):
        raise ValueError('WebDataset and source map FRONT calibration differ')
    k = camera['intrinsics']; K = np.array([[k['fx_px'], 0, k['cx_px']], [0, k['fy_px'], k['cy_px']], [0, 0, 1.]])
    distortion = np.array(camera['rectification']['source_distortion_k1_k2_p1_p2_k3'])
    mx, my = cv2.initUndistortRectifyMap(K, distortion, None, K,
        (camera['width_px'], camera['height_px']), cv2.CV_32FC1)
    stats = data['context'].get('stats', {})
    description = ' '.join(str(stats.get(k, '')) for k in ('time_of_day', 'weather', 'location'))
    origin = int(data['timestamp_us']); timestamps = [origin+round(n/fps*1e6) for n in numbers]
    states = []; candidates = []; selected = set(); slot = 0
    for n in numbers:
        if n/fps+1e-8 >= slot*interval_s:
            selected.add(n); slot = int(n/fps/interval_s+1e-8)+1
    if frame_numbers is not None:
        selected=set(frame_numbers)
        if not selected.issubset(numbers):raise ValueError('requested anchor lacks matching pose/object state')
    with tarfile.open(archives['image_front']) as archive:
        members = {int(m.name.split('.')[-4]): m for m in archive if m.isfile() and m.name.endswith('.image.front.jpg')}
        if not set(numbers).issubset(members): raise ValueError('image missing at a pose frame')
        unpaired_image_frames=sorted(set(members)-set(numbers))
        for n in sorted(selected):
            timestamp = timestamps[n]; cid = f'waymo:{segment}:{n:06d}'
            previous = max(0, n-1); following = n if n else 1
            velocity = (vehicles[following][:3, 3]-vehicles[previous][:3, 3])*fps/(following-previous)
            ego = pose(vehicles[n], velocity); actors = []
            for aid, obj in objects[n].items():
                matrix = np.array(obj['object_to_world'], float); matrix[:3, 3] += offset
                local = world_to_local @ matrix
                velocity = np.zeros(3)
                other_n = n-1 if n else 1
                other = objects.get(other_n, {}).get(aid)
                if obj.get('object_is_moving') and other is not None:
                    delta = matrix[:3, 3]-(np.array(other['object_to_world'])[:3, 3]+offset)
                    velocity = world_to_local[:3, :3] @ delta * fps/(n-other_n)
                kind = obj['object_type']
                category = {'car': 'vehicle.car', 'pedestrian': 'human.pedestrian.adult',
                            'cyclist': 'vehicle.bicycle', 'sign': 'movable_object.traffic_sign'}.get(kind)
                if category is None: raise ValueError('unknown Waymo object type: '+kind)
                actors.append(dict(actor_id=aid, category='automobile' if kind == 'car' else category,
                    source_category=category, source_object_type=kind,
                    dimensions_lwh_m=obj['object_lwh'], **pose(local, velocity)))
            raw = folder/'front_original'/f'{n:06d}.jpg'; raw.parent.mkdir(exist_ok=True)
            raw.write_bytes(archive.extractfile(members[n]).read())
            image = cv2.imdecode(np.frombuffer(raw.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
            if image is None or image.shape[:2] != (camera['height_px'], camera['width_px']):
                raise ValueError('invalid FRONT image dimensions')
            corrected = cv2.remap(image, mx, my, cv2.INTER_LINEAR)
            reference = folder/'front_rectified'/raw.name; reference.parent.mkdir(exist_ok=True)
            if not cv2.imwrite(str(reference), corrected, [cv2.IMWRITE_JPEG_QUALITY, 95]): raise IOError(reference)
            features = map_data.features(ego, actors)
            state = dict(schema_version='initial_scene.state.v1', candidate_id=cid, dataset='waymo',
                source_timestamp_us=timestamp, annotation_timestamp_us=timestamp, time_s=0.,
                coordinate_frame='segment-local first ego FLU; camera RDF; quaternion xyzw',
                timestamp_source='first source Frame timestamp + frame_no / nominal fps; estimated',
                velocity_source='adjacent source poses; t=0 uses next pose; nominal fps',
                ego=ego, actors=actors, camera=camera, features=features, image_path=str(reference),
                source_original_image_path=str(raw), scene_description=description,
                scene_name='waymo-'+segment, location=stats.get('location', 'unknown'))
            states.append(state)
            candidates.append(dict(candidate_id=cid, scene_id=segment, dataset='waymo',
                scene_name=state['scene_name'], scene_description=description, location=state['location'],
                source_timestamp_us=timestamp, source_frame_no=n, scene_offset_s=n/fps,
                remaining_recorded_time_s=(numbers[-1]-n)/fps,
                image={'path': str(reference), 'timestamp_us': timestamp, 'source': 'rectified Waymo FRONT',
                       'original_path': str(raw), 'timestamp_source': state['timestamp_source']},
                features=features, scene_state_path=str(folder/'scene.json')))
    scene = {'states': states, 'ego_route': {'timestamps_us': timestamps,
        'positions_xyz_m': [vehicles[n][:3, 3].tolist() for n in numbers]},
        'map_path': str(map_path), 'world_to_local': world_to_local.tolist(),
        'map_pose_offset': offset.tolist(), 'map_offset_policy': 'first-frame offset applied to all poses; later offsets unavailable',
        'source_archives': {k: str(v) for k, v in archives.items()}, 'nominal_fps': fps}
    scene['unpaired_image_frames_excluded']=unpaired_image_frames
    write_json(folder/'scene.json', scene)
    write_json(folder/'map_geometry.json', {'geometry': map_data.geometry,
        'lane_polygons': {l['lane_id']: list(map(list, l['polygon'].exterior.coords))
                          for l in map_data.lanes if l['polygon'] is not None and l['polygon'].geom_type == 'Polygon'},
        'source_map_path': str(map_path), 'source_map_sha256': digest(map_path),
        'ground_z_m': 0., 'note': 'Source 3D map in segment-local FLU; lane polygons conservative boundary corridors'})
    write_json(cache.with_suffix('.tmp'), {'signature': signature, 'candidates': candidates})
    cache.with_suffix('.tmp').replace(cache)
    return candidates


def build_one(task):
    name, root, map_path, output, interval_s, fps = task
    try: return name, adapt_segment(root, map_path, output, interval_s, fps), None
    except Exception as exc: return name, [], str(exc)


def build_pool(root, maps, output, *, interval_s=2., fps=10., limit=0, workers=8):
    root=Path(root).resolve(); maps=Path(maps).resolve(); output=Path(output).resolve()
    if not all(math.isfinite(v) and v>0 for v in (interval_s, fps)) or limit<0 or workers<1:
        raise ValueError('invalid sampling, worker count or limit')
    if any(output.is_relative_to(source) or source.is_relative_to(output) for source in (root, maps)):
        raise ValueError('Waymo output must have its own directory')
    sources = {p.stem for p in (root/'image_front').glob('*.tar')}
    map_files = {p.parent.name.removeprefix('segment-').removesuffix('_with_camera_labels'): p
                 for p in sorted(maps.glob('*/*/hdmap.json'))}
    names = sorted(sources & set(map_files))
    if limit: names=names[:limit]
    if not names: raise ValueError('no matching local Waymo image/map segments')
    cv2.setNumThreads(1)
    failures=[]; candidates=[]; completed=0
    tasks=[(name,root,map_files[name],output,interval_s,fps) for name in names]
    with ProcessPoolExecutor(max_workers=workers) as executor:
        for name, rows, error in executor.map(build_one, tasks):
            if error: failures.append({'scene_id': name, 'error': error})
            else: completed+=1; candidates.extend(rows)
            if (completed+len(failures))%50==0: print(f'Waymo {completed} scenes / {len(candidates)} frames; {len(failures)} failed', flush=True)
    index={'schema_version':'initial_scene.index.v1','dataset':'waymo','source_pool':str(root),
           'map_root':str(maps),'interval_s':interval_s,'nominal_fps':fps,'scenes':completed,
           'timestamp_policy':'nominal 10 Hz frame index; not exact per-frame source timestamps',
           'candidates':candidates}
    write_json(output/'index.json',index)
    write_json(output/'build_report.json',{'matched':len(names),'completed':completed,'failures':failures,
        'image_segments_without_map':sorted(sources-set(map_files)), 'candidates':len(candidates)})
    print(json.dumps({'index':str(output/'index.json'),'scenes':completed,'frames':len(candidates),'failed':len(failures)}),flush=True)
    return index


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True); parser.add_argument('--maps',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True); parser.add_argument('--interval-s',type=float,default=2.)
    parser.add_argument('--fps',type=float,default=10.); parser.add_argument('--limit',type=int,default=0)
    parser.add_argument('--workers',type=int,default=8)
    args=parser.parse_args(); result=build_pool(args.root,args.maps,args.out,interval_s=args.interval_s,
        fps=args.fps,limit=args.limit,workers=args.workers)
    raise SystemExit(0 if result['scenes'] else 1)
