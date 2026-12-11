"""Build initial scene bundles from a local ClipGT pool index and its assets."""
import argparse
from collections import defaultdict
import io
import json
import math
from pathlib import Path
import zipfile

import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageDraw

from closed_loop.scenes.initial_scene_pool import PoseSeries, digest, local_features, points, resample, write_json, xyz

CAMERA = 'camera_front_wide_120fov'


def build_pool(pool,output,interval_s=2.,minimum_future_s=3.):
    if not math.isfinite(interval_s) or interval_s<=0:raise ValueError('interval must be positive')
    pool=Path(pool).resolve();output=Path(output).resolve();output.mkdir(parents=True,exist_ok=True)
    source=json.loads((pool/'index.json').read_text());candidates=[];scenes=[]
    for record in source['scenes']:
        scene_id=record['scene_id'];assets=pool/'assets'/scene_id;tables=assets/'clipgt'
        read=lambda name:pq.read_table(tables/(name+'.parquet')).to_pylist()
        ego_series=PoseSeries(read('egomotion_estimate'),'egomotion_estimate','location')
        tracks=defaultdict(list)
        for row in read('obstacle'):tracks[row['obstacle']['trackline_id']].append(row)
        actor_series={key:PoseSeries(rows,'obstacle','center') for key,rows in tracks.items()}
        camera_rig=json.loads(read('calibration_estimate')[0]['calibration_estimate']['rig_json'])
        sensor=next(s for s in camera_rig['rig']['sensors'] if s['name'].replace(':','_')==CAMERA)
        lanes=[]
        for row in read('lane'):
            lane=row['lane'];a=points(lane['left_rail']);b=points(lane['right_rail'])
            if len(a)<2 or len(b)<2:continue
            a=resample(a);b=resample(b)
            lanes.append({'lane_id':str(row['key']['map_id']),'center':(a+b)/2,
                          'width_m':float(np.median(np.linalg.norm(a[:,:2]-b[:,:2],axis=1))),
                          'use_types':lane.get('use_types') or [],'vehicle_types':lane.get('vehicle_types') or [],
                          'direction':lane.get('lane_direction'),'source':row})
        areas={name:[points(row[name]['location']) for row in read(name) if row[name]['location']]
               for name in ['crosswalk','intersection_area']}
        with zipfile.ZipFile(record['archive_path']) as archive:
            frames={int(Path(name).stem):name for name in archive.namelist()
                    if name.startswith(('frames/'+CAMERA+'/','frames/camera:front:wide:120fov/')) and name.endswith(('.jpeg','.jpg','.png'))}
            if not frames:raise ValueError('scene has no recorded front image')
            anchor=min(frames);end=int(ego_series.times[-1]);scene_candidates=[]
            for index,timestamp in enumerate(range(anchor,end+1,round(interval_s*1e6))):
                ego=ego_series.at(timestamp)
                if ego is None:continue
                candidate_id=f'{scene_id}@{timestamp}'
                folder=output/'bundles'/scene_id/f'{timestamp}';folder.mkdir(parents=True,exist_ok=True)
                actors=[]
                for track,series in actor_series.items():
                    pose=series.at(timestamp)
                    if pose is None:continue
                    sample=tracks[track][int(np.argmin([abs(r['key']['timestamp_micros']-timestamp) for r in tracks[track]]))]['obstacle']
                    if np.linalg.norm(np.array(pose['position_xyz_m'])[:2]-np.array(ego['position_xyz_m'])[:2])>120:continue
                    actors.append({'actor_id':track,'category':sample['category'],'dimensions_lwh_m':xyz(sample['size']).tolist(),**pose})
                features=local_features(ego,actors,lanes,areas)
                state={'schema_version':'initial_scene.state.v1','candidate_id':candidate_id,'source_timestamp_us':timestamp,
                       'time_s':0.,'coordinate_frame':'original ClipGT world FLU; quaternions xyzw',
                       'ego':ego,'actors':actors,'camera':sensor,'features':features}
                write_json(folder/'state.json',state)
                image=None
                if timestamp in frames:
                    raw=archive.read(frames[timestamp]);path=folder/'front.jpeg';path.write_bytes(raw)
                    with Image.open(io.BytesIO(raw)) as im:im.verify()
                    image={'path':str(path),'sha256':digest(path),'source':'recorded_usdz','timestamp_us':timestamp,
                           'archive_member':frames[timestamp]}
                bundle={'schema_version':'initial_scene.bundle.v1','candidate_id':candidate_id,'scene_id':scene_id,
                    'artifact_uuid':record['uuid'],'archive_path':record['archive_path'],'archive_sha256':record['sha256'],
                    'hf_commit':record['hf_commit'],'source_timestamp_us':timestamp,'scene_offset_s':(timestamp-anchor)/1e6,
                    'pool_interval_s':interval_s,'remaining_recorded_time_s':(end-timestamp)/1e6,
                    'future_recording_sufficient':end-timestamp>=minimum_future_s*1e6,'image':image,
                    'image_status':'ready' if image else 'requires_timestamp_render',
                    'state_path':str(folder/'state.json'),'state_sha256':digest(folder/'state.json'),
                    'map_tables_dir':str(tables),'calibration_path':str(tables/'calibration_estimate.parquet'),
                    'features':features,'initial_state_policy':'freeze recorded ego/actors/camera/map; edit only t>0',
                    'runtime_adapter_status':'scene bundle exported; existing synthetic runtime must not be used with this RGB'}
                write_json(folder/'bundle.json',bundle)
                candidates.append({**bundle,'bundle_path':str(folder/'bundle.json')});scene_candidates.append(candidate_id)
            scenes.append({'scene_id':scene_id,'recorded_front_images':len(frames),'candidate_count':len(scene_candidates),
                           'anchor_timestamp_us':anchor,'end_timestamp_us':end})
        print(f'Indexed {scene_id}: {len(scene_candidates)} time anchors, {len(frames)} recorded front RGB',flush=True)
    catalog={'schema_version':'initial_scene.pool.v1','source_pool':str(pool),'interval_s':interval_s,
             'minimum_future_s':minimum_future_s,'scenes':scenes,'candidates':candidates,
             'counts':{'scenes':len(scenes),'candidates':len(candidates),'rgb_ready':sum(c['image'] is not None for c in candidates)}}
    write_json(output/'index.json',catalog)
    ready=[c for c in candidates if c['image']]
    sheet=Image.new('RGB',(1600,math.ceil(len(ready)/5)*205),'#202020');draw=ImageDraw.Draw(sheet)
    for index,c in enumerate(ready):
        x,y=index%5*320,index//5*205
        with Image.open(c['image']['path']) as im:im.thumbnail((320,176));sheet.paste(im,(x,y))
        draw.text((x+4,y+178),f'{c["scene_id"][7:15]}  +{c["scene_offset_s"]:g}s',fill='white')
    sheet.save(output/'contact_sheet.jpg')
    return catalog['counts']


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pool', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--interval-s', type=float, default=2.)
    parser.add_argument('--minimum-future-s', type=float, default=3.)
    args = parser.parse_args()
    print(json.dumps(build_pool(args.pool, args.out, args.interval_s, args.minimum_future_s), indent=2))
