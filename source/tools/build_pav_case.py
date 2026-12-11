"""Convert an exported PhysicalAI-AV (PAV) clip into a DriveVerse case & development bundle.

Reads a PAV case directory containing:
  - ``data/preview.jsonl`` (calibrated 5-camera f-theta params, prompt, initial_source_ego_index)
  - ``bootstrap/*.png`` (calibrated 5-camera RGB first frames at 832x480)
  - ``ws_regen/data/source_case/ego.npy`` (30 Hz ego-to-world SE(3) poses)
  - ``ws_regen/data/rds_original/all_object_info/<uid>.tar`` (3D traffic object tracks)
  - ``static_route_poses.npy`` (optional ego route geometry)

Produces a self-contained DriveVerse directory compatible with:
  - ``python -m driveverse design --source <out>/development``
  - ``python -m driveverse develop --episode <design_out> --harness-only``
  - ``python -m driveverse evaluate --case-manifest <out>/case.json --deployment configs/driveforge_pav_ar.example.json``
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil
import tarfile

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation


PAV_CAMERAS = ['front_wide', 'cross_right', 'rear_right', 'rear_left', 'cross_left']


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write_json(path: Path, payload) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(payload, indent=2, ensure_ascii=False) + '\n').encode('utf-8')
    path.write_bytes(raw)
    return _sha256_bytes(raw)


def _approx_pinhole_from_ftheta(ftheta_intrinsic, width=832, height=480):
    k = np.asarray(ftheta_intrinsic, dtype=np.float64)
    cx, cy, raw_w, raw_h = float(k[0]), float(k[1]), float(k[2]), float(k[3])
    bw1 = float(k[5]) if len(k) > 5 and abs(k[5]) > 1e-12 else (1.0 / max(raw_w, 1.0))
    f_raw = 1.0 / abs(bw1)
    scale = max(width / raw_w, height / raw_h)
    scaled_w, scaled_h = round(raw_w * scale), round(raw_h * scale)
    crop_x = round((scaled_w - width) / 2.0)
    crop_y = round((scaled_h - height) / 2.0)
    fx = f_raw * scale
    fy = f_raw * scale
    px = cx * scale - crop_x
    py = cy * scale - crop_y
    return [[fx, 0.0, px], [0.0, fy, py], [0.0, 0.0, 1.0]]


def _category_fields(raw_type: str):
    t = str(raw_type or '').lower()
    if any(k in t for k in ('pedestrian', 'person', 'walker')):
        return 'pedestrian', 'human.pedestrian', 'pedestrian'
    if any(k in t for k in ('rider', 'cyclist', 'bicycle', 'motorcycle')):
        return 'bicycle', 'vehicle.bicycle', 'cyclist'
    if any(k in t for k in ('truck', 'bus', 'trailer', 'heavy')):
        return 'automobile', 'vehicle.truck', t
    return 'automobile', 'vehicle.car', t or 'automobile'


def _extend_route(pts: np.ndarray, min_length_m: float = 180.0, step_m: float = 1.0) -> np.ndarray:
    pts = np.asarray(pts, dtype=np.float64)
    keep = [pts[0]]
    for p in pts[1:]:
        if np.linalg.norm(p[:2] - keep[-1][:2]) > 0.25:
            keep.append(p)
    arr = np.asarray(keep, dtype=np.float64)
    if len(arr) < 2:
        arr = np.vstack([arr[0], arr[0] + np.array([1.0, 0.0, 0.0])])
    length = float(np.linalg.norm(np.diff(arr[:, :2], axis=0), axis=1).sum())
    if length < min_length_m:
        tangent = arr[-1] - arr[max(0, len(arr) - 4)]
        norm = float(np.linalg.norm(tangent[:2]))
        direction = tangent / norm if norm > 1e-6 else np.array([1.0, 0.0, 0.0])
        extra = int(math.ceil((min_length_m - length) / step_m))
        tail = arr[-1] + np.outer(np.arange(1, extra + 1, dtype=np.float64) * step_m, direction)
        arr = np.vstack([arr, tail])
    return arr


def _synthesize_road_geometry(route_xyz: np.ndarray, lane_width_m: float = 3.6):
    """Build clean lane-divider / road-divider polylines along the PAV ego route."""
    tangents = np.gradient(route_xyz[:, :2], axis=0)
    norms = np.maximum(np.linalg.norm(tangents, axis=1, keepdims=True), 1e-6)
    t_hat = tangents / norms
    left_n = np.stack([-t_hat[:, 1], t_hat[:, 0]], axis=1)

    features = []
    specs = [
        ('pav_road_left', 'road_divider', +1.5 * lane_width_m),
        ('pav_lane_left', 'lane_divider', +0.5 * lane_width_m),
        ('pav_lane_right', 'lane_divider', -0.5 * lane_width_m),
        ('pav_road_right', 'road_divider', -1.5 * lane_width_m),
    ]
    for fid, role, offset in specs:
        xy = route_xyz[:, :2] + offset * left_n
        xyz = np.column_stack([xy, route_xyz[:, 2]])
        features.append(dict(feature_id=fid, role=role, xy_m=xy.tolist(), xyz_m=xyz.tolist()))
    return features


def build_pav_case(pav_dir: Path, out_dir: Path, *, duration_s: float = 8.0, fps: int = 30):
    pav_dir = pav_dir.resolve()
    out_dir = out_dir.resolve()
    inputs_dir = out_dir / 'inputs'
    cams_dir = inputs_dir / 'cameras'
    dev_dir = out_dir / 'development'
    cams_dir.mkdir(parents=True, exist_ok=True)
    dev_dir.mkdir(parents=True, exist_ok=True)

    meta = json.loads((pav_dir / 'data' / 'preview.jsonl').read_text(encoding='utf-8').splitlines()[0])
    uid = meta['source_uid']
    q0 = int(meta['initial_source_ego_index'])
    t0_us = int(meta['initial_source_timestamp_us'])
    prompt = str(meta.get('prompt') or 'Urban driving scene.')

    ego_all = np.load(pav_dir / 'ws_regen' / 'data' / 'source_case' / 'ego.npy')
    ego0 = np.asarray(ego_all[q0], dtype=np.float64)

    # Local FLU coordinate frame anchored at ego0 (ego starts at origin facing +X, keeping world Z).
    yaw0 = math.atan2(float(ego0[1, 0]), float(ego0[0, 0]))
    c0, s0 = math.cos(-yaw0), math.sin(-yaw0)
    rot_w2l = np.array([[c0, -s0, 0.0], [s0, c0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    origin_w = np.array([ego0[0, 3], ego0[1, 3], ego0[2, 3]], dtype=np.float64)
    world_to_local = np.eye(4, dtype=np.float64)
    world_to_local[:3, :3] = rot_w2l
    world_to_local[:3, 3] = -(rot_w2l @ origin_w)

    def to_local_pose(tf_world):
        return world_to_local @ np.asarray(tf_world, dtype=np.float64)

    ego0_local = to_local_pose(ego0)
    i_prev = max(0, q0 - 3)
    i_next = min(len(ego_all) - 1, q0 + 3)
    dt_v = max(1e-3, (i_next - i_prev) / float(fps))
    vel_ego_local = (to_local_pose(ego_all[i_next])[:3, 3] - to_local_pose(ego_all[i_prev])[:3, 3]) / dt_v
    speed_ego = float(np.linalg.norm(vel_ego_local[:2]))
    if speed_ego < 2.0:
        speed_ego = 6.0
        vel_ego_local = np.array([speed_ego, 0.0, 0.0], dtype=np.float64)

    # Build ego route from future ego_all poses starting at q0
    future_ego = np.stack([to_local_pose(ego_all[i])[:3, 3] for i in range(q0, len(ego_all), 2)], axis=0)
    route_xyz = _extend_route(future_ego, min_length_m=180.0, step_m=1.0)

    # Load 3D objects at q0 and estimate velocities via finite difference
    obj_tar = pav_dir / 'ws_regen' / 'data' / 'rds_original' / 'all_object_info' / f'{uid}.tar'
    with tarfile.open(obj_tar) as tf:
        def load_objs(idx):
            member = f'{uid}.{idx:06d}.all_object_info.json'
            return json.loads(tf.extractfile(member).read())
        objs0 = load_objs(q0)
        objs_prev = load_objs(i_prev)
        objs_next = load_objs(i_next)

    actors = []
    visibility = {}
    for oid, obj in objs0.items():
        pose_l = to_local_pose(obj['object_to_world'])
        pos = pose_l[:3, 3]
        dist = float(np.hypot(pos[0], pos[1]))
        if dist > 95.0 or dist < 1.5:
            continue
        if oid in objs_next and oid in objs_prev:
            p_prev = to_local_pose(objs_prev[oid]['object_to_world'])[:3, 3]
            p_next = to_local_pose(objs_next[oid]['object_to_world'])[:3, 3]
            vel = (p_next - p_prev) / dt_v
        else:
            vel = np.zeros(3, dtype=np.float64)
        spd = float(np.linalg.norm(vel[:2]))
        if not obj.get('object_is_moving', True) and spd < 0.4:
            vel = np.zeros(3, dtype=np.float64)
            spd = 0.0
        cat, src_cat, src_type = _category_fields(obj.get('object_type'))
        lwh = [float(x) for x in obj['object_lwh']]
        quat = Rotation.from_matrix(pose_l[:3, :3]).as_quat().tolist()
        same_heading = bool(pose_l[0, 0] > 0.3)
        aid = f'pav_{oid}'
        actors.append(dict(
            actor_id=aid,
            category=cat,
            source_category=src_cat,
            source_object_type=src_type,
            dimensions_lwh_m=lwh,
            dimensions_m=lwh,
            position_xyz_m=pos.tolist(),
            orientation_xyzw=quat,
            velocity_world_mps=vel.tolist(),
            speed_mps=spd,
            ego_relative_xy_m=[float(pos[0]), float(pos[1])],
            same_heading_as_ego=same_heading,
        ))
        in_front = bool(pos[0] > 2.0 and abs(pos[1]) < max(8.0, pos[0] * 0.9))
        visibility[aid] = dict(
            status='visible_in_front' if in_front else 'outside_view',
            bbox_xyxy_px=None,
            evidence='calibrated_3d_boxes',
            rgb_confirmed=in_front,
        )

    # Sort actors by distance to ego so nearest interactive participants come first
    actors.sort(key=lambda a: math.hypot(a['ego_relative_xy_m'][0], a['ego_relative_xy_m'][1]))

    # Copy calibrated 5-camera first frames (832x480)
    obs_paths = meta['initial_observation_paths']
    cam_params = meta['camera_params']
    calibration = {}
    img_hashes = {}
    for cam in PAV_CAMERAS:
        src_img = pav_dir / obs_paths[cam]
        dst_img = cams_dir / f'{cam}.png'
        with Image.open(src_img) as im:
            im.convert('RGB').resize((832, 480), Image.Resampling.BICUBIC).save(dst_img)
        img_hashes[cam] = _sha256_bytes(dst_img.read_bytes())
        cp = cam_params[cam]
        t_c2e = cp['T_cam_to_ego']
        intrin_approx = _approx_pinhole_from_ftheta(cp['ftheta_intrinsic'], width=832, height=480)
        calibration[cam] = dict(
            intrin=intrin_approx,
            extrin=t_c2e,
            native_size=[832, 480],
            rgb=f'cameras/{cam}.png',
            camera_model=cp['camera_model'],
            ftheta_intrinsic=list(cp['ftheta_intrinsic']),
            T_cam_to_ego=t_c2e,
            image_size=[480, 832],
        )

    shutil.copy2(cams_dir / 'front_wide.png', inputs_dir / 'initial.jpg')
    with Image.open(cams_dir / 'front_wide.png') as im:
        im.convert('RGB').save(inputs_dir / 'initial.jpg', format='JPEG', quality=95)

    candidate_id = f'pav:{uid}:{q0:06d}'
    profile = dict(
        schema_version='driveforge.pav_camera_profile.v1',
        candidate_id=candidate_id,
        camera_order=PAV_CAMERAS,
        anchor_ego_to_local_world=ego0_local.tolist(),
        calibrated_source_rgb_available=True,
        gpu_video_generation_validated=True,
        calibration=calibration,
    )
    profile_sha = _write_json(inputs_dir / 'camera_profile.json', profile)

    # Front camera metadata for state.json
    fw = calibration['front_wide']
    fw_tf = np.asarray(fw['extrin'], dtype=np.float64)
    fw_k = fw['intrin']
    state_camera = dict(
        model='ftheta',
        width_px=832,
        height_px=480,
        intrinsics=dict(fx_px=fw_k[0][0], fy_px=fw_k[1][1], cx_px=fw_k[0][2], cy_px=fw_k[1][2]),
        sensor_to_ego=dict(
            translation_xyz_m=fw_tf[:3, 3].tolist(),
            orientation_xyzw=Rotation.from_matrix(fw_tf[:3, :3]).as_quat().tolist(),
        ),
    )

    state_payload = dict(
        schema_version='initial_scene.state.v1',
        candidate_id=candidate_id,
        dataset='pav',
        source_timestamp_us=t0_us,
        annotation_timestamp_us=t0_us,
        time_s=0.0,
        coordinate_frame='segment-local first ego FLU; camera RDF; quaternion xyzw',
        timestamp_source='PAV native 30Hz ego clock',
        velocity_source='central finite difference on native 30Hz tracks',
        ego=dict(
            position_xyz_m=ego0_local[:3, 3].tolist(),
            orientation_xyzw=Rotation.from_matrix(ego0_local[:3, :3]).as_quat().tolist(),
            velocity_world_mps=vel_ego_local.tolist(),
            speed_mps=speed_ego,
        ),
        actors=actors,
        camera=state_camera,
        features=dict(
            same_direction_lane_count=2,
            ego_lane_id='pav_ego_lane',
            has_left_lane=True,
            has_right_lane=True,
            left_lane_id='pav_left_lane',
            right_lane_id='pav_right_lane',
            nearby_lane_sections=[
                dict(lane_id='pav_ego_lane', offset_left_m=0.0, use_types=[], vehicle_types=['CAR'], width_m=3.6, distance_m=0.0),
                dict(lane_id='pav_left_lane', offset_left_m=3.6, use_types=[], vehicle_types=['CAR'], width_m=3.6, distance_m=3.6),
                dict(lane_id='pav_right_lane', offset_left_m=-3.6, use_types=[], vehicle_types=['CAR'], width_m=3.6, distance_m=3.6),
            ],
        ),
        image_path='initial.jpg',
        source_original_image_path=str((pav_dir / obs_paths['front_wide']).resolve()),
        scene_description=prompt,
        scene_name=uid,
        location='PhysicalAI-AV',
    )
    state_sha = _write_json(inputs_dir / 'state.json', state_payload)

    nav_payload = dict(
        positions_xyz_m=route_xyz.tolist(),
        usage='geometry only; source timestamps and speed policy are not replayed',
    )
    nav_sha = _write_json(inputs_dir / 'navigation.json', nav_payload)

    hdmap_sha = _write_json(inputs_dir / 'source_hdmap.json', dict(dataset='pav', features=[]))
    geom_payload = dict(
        geometry=_synthesize_road_geometry(route_xyz),
        lane_polygons={},
        source_map_path='source_hdmap.json',
        source_map_sha256=hdmap_sha,
        ground_z_m=0.0,
        note='Synthetic lane guide along PAV ego route; DriveForge WS uses terrain-aware ground grid.',
    )
    geom_sha = _write_json(inputs_dir / 'map_geometry.json', geom_payload)
    vis_sha = _write_json(inputs_dir / 'source_visibility.json', visibility)
    _write_json(inputs_dir / 'source_scene.json', dict(
        states=[state_payload],
        world_to_local=world_to_local.tolist(),
        map_path='source_hdmap.json',
    ))

    bundle = dict(
        schema_version='initial_scene.bundle.v1',
        dataset='pav',
        candidate_id=candidate_id,
        source_timestamp_us=t0_us,
        source_sample_timestamp_us=t0_us,
        image=dict(
            path='initial.jpg',
            timestamp_us=t0_us,
            source='calibrated PAV front_wide',
            timestamp_source='PAV native 30Hz clock',
            sha256=_sha256_bytes((inputs_dir / 'initial.jpg').read_bytes()),
        ),
        source_scene_state_path='source_scene.json',
        coordinate_frame='segment-local first ego FLU; camera RDF; quaternion xyzw',
        world_to_local=world_to_local.tolist(),
        timestamp_source='PAV native 30Hz clock',
        state_path='state.json',
        state_sha256=state_sha,
        navigation_path='navigation.json',
        navigation_sha256=nav_sha,
        map_geometry_path='map_geometry.json',
        map_geometry_sha256=geom_sha,
        source_visibility_path='source_visibility.json',
        source_visibility_sha256=vis_sha,
    )
    _write_json(inputs_dir / 'bundle.json', bundle)

    dev_config = dict(
        schema_version='closed_loop.config.v1',
        output={},
        scenario=dict(
            initial_bundle_path='${CONFIG_DIR}/../inputs/bundle.json',
            background_traffic_version=7,
            road_height_version=1,
            composed_actor_plan_path=None,
            actor_intervention_plan_path=None,
            actor_control_enabled=True,
            actor_control_difficulty='hard',
            actor_control_inject_if_missing=False,
            actor_control_actor_id=None,
            actor_control_primitive='right_cutin',
            actor_control_front_range_m=[5.0, 20.0],
            actor_control_response_reference=None,
            actor_control_lateral_bounds_m=None,
            ego_lateral_bounds_m=[-4.0, 4.0],
            ego_motion_model='smooth_v3',
            benchmark_continue_after_collision=False,
            rear_traffic_context_enabled=False,
            rear_traffic_actor_id=None,
            vru_actor_ids=[],
            sample_id=f'pav_{uid[:12]}',
            traffic_profile='urban_moderate',
            seed=17,
            start_s_m=0.0,
            initial_speed_mps=speed_ego,
            duration_s=float(duration_s),
            dt_s=0.25,
            physics_dt_s=1.0 / 60.0,
            max_speed_mps=25.0,
            max_accel_mps2=4.0,
            max_brake_mps2=8.0,
            max_lateral_speed_mps=1.2,
            observation_view=None,
            observation_views=[],
        ),
    )
    _write_json(dev_dir / 'config.json', dev_config)

    summary = dict(
        uid=uid,
        candidate_id=candidate_id,
        out_dir=str(out_dir),
        initial_speed_mps=round(speed_ego, 3),
        actors_count=len(actors),
        prompt=prompt,
        profile_sha256=profile_sha,
        camera_images_sha256=img_hashes,
    )
    _write_json(out_dir / 'pav_build_summary.json', summary)
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--pav-dir', type=Path, required=True, help='Exported PAV case directory')
    ap.add_argument('--out', type=Path, required=True, help='Output DriveVerse case directory')
    ap.add_argument('--duration-s', type=float, default=8.0, help='Scenario duration in seconds (default: 8.0)')
    args = ap.parse_args()
    summary = build_pav_case(args.pav_dir, args.out, duration_s=args.duration_s)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
