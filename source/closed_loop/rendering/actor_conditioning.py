"""Keep the simulated roster separate from the actors admitted to RGB conditions.

Visibility here is calibrated box geometry, not a claim that a source pixel was
recognized. Persist that distinction so a detector/human can refine the record.
"""
from __future__ import annotations

import copy
import numpy as np
from scipy.spatial.transform import Rotation


def is_vehicle(actor):
    category = actor.get('source_category', actor.get('category', ''))
    return (actor.get('source_object_type') == 'car' or category == 'automobile'
            or category.startswith(('vehicle.car', 'vehicle.truck', 'vehicle.bus',
                                    'vehicle.trailer', 'vehicle.construction')))


def projection(actor, state):
    """Near-clipped image rectangle, in the supplied camera's pixel coordinates."""
    from closed_loop.rendering.nuscenes_hdmap import camera_points
    from closed_loop.rendering.omnidream_hdmap import project
    from closed_loop.rendering.semantic_boxes import BOX_SIGNS, BOX_EDGES
    camera = state.get('camera', {})
    if not camera.get('sensor_to_ego') or not camera.get('intrinsics'):
        return {'status': 'unknown', 'bbox_xyxy_px': None}
    dimensions = actor.get('dimensions_lwh_m', actor.get('dimensions_m'))
    corners = Rotation.from_quat(actor['orientation_xyzw']).apply(
        BOX_SIGNS * (np.asarray(dimensions) / 2)) + actor['position_xyz_m']
    points = camera_points(corners, state)
    near = .3
    if points[:, 2].max() < near or points[:, 2].min() > 150.:
        return {'status': 'outside_view', 'bbox_xyxy_px': None}
    clipped = list(points[points[:, 2] >= near])
    for a, b in BOX_EDGES:
        p, q = points[a], points[b]
        if (p[2] < near) != (q[2] < near):
            clipped.append(p + (q-p) * ((near-p[2])/(q[2]-p[2])))
    uv = project(np.asarray(clipped), camera)
    lo = np.maximum(uv.min(axis=0), [0., 0.])
    hi = np.minimum(uv.max(axis=0), [camera['width_px'], camera['height_px']])
    if np.any(hi-lo < 1.):
        return {'status': 'outside_view', 'bbox_xyxy_px': None}
    return {'status': 'geometrically_visible',
            'bbox_xyxy_px': [*lo.tolist(), *hi.tolist()]}


def visibility(actor, state, *, allow_synthetic_occluders=False):
    result = projection(actor, state)
    if result['status'] == 'geometrically_visible':
        from closed_loop.scenes.waymo_hidden_pedestrian import fully_occluded, camera_origin
        for blocker in state.get('actors', []):
            if blocker['actor_id'] == actor['actor_id']:
                continue
            # Only source objects can justify keeping an added actor hidden in
            # a reference image; an absent synthetic box is not an occluder.
            if not allow_synthetic_occluders and (blocker.get('origin') in {'synthetic', 'synthetic_proposed'}
                                                  or blocker.get('initially_present_in_source') is False
                                                  or blocker.get('conditioning_eligible') is False):
                continue
            normalized_actor = {**actor, 'dimensions_lwh_m':actor.get('dimensions_lwh_m',actor.get('dimensions_m'))}
            normalized_blocker = {**blocker, 'dimensions_lwh_m':blocker.get('dimensions_lwh_m',blocker.get('dimensions_m'))}
            if fully_occluded(normalized_actor, normalized_blocker, camera_origin(state)):
                result.update(status='occluded', occluder_actor_id=blocker['actor_id'])
                break
    result.update(evidence='calibrated_3d_boxes; buildings and image appearance unverified',
                  rgb_confirmed=None)
    return result


def annotate_roster(state, selected_ids=(), participants=()):
    """Annotate every actor, including those excluded from model conditioning."""
    selected = set(selected_ids)
    participants = {p['actor_id']: p for p in participants}
    for actor in state['actors']:
        participant = participants.get(actor['actor_id'], {})
        synthetic = (actor.get('origin') in {'synthetic', 'synthetic_proposed'}
                     or actor.get('initially_present_in_source') is False)
        first = copy.deepcopy(actor.get('initial_visibility')) or visibility(actor, state)
        explicit = participant.get('initially_visible')
        if isinstance(explicit, bool):
            first.update(status='confirmed_visible' if explicit else 'confirmed_hidden',
                         rgb_confirmed=explicit, evidence='source participant visibility annotation')
        director = actor['actor_id'] in selected
        initially_visible = first['status'] in {'geometrically_visible', 'confirmed_visible'}
        entry = copy.deepcopy(participant.get('vehicle_visibility_entry')
                              or participant.get('visibility_entry')
                              or actor.get('visibility_entry'))
        actor.update(origin='synthetic' if synthetic else 'recorded',
                     initially_present_in_source=not synthetic,
                     initial_visibility=first, director_participant=director,
                     entry_authorized=director,
                     conditioning_eligible=(not synthetic and initially_visible) or director,
                     conditioning_reason=('director_participant' if director else
                                          'source_visible_at_start' if not synthetic and initially_visible
                                          else 'not_visible_at_start_and_no_authorized_entry'))
        if entry:
            actor['visibility_entry'] = entry
    state['actor_conditioning'] = {**state.get('actor_conditioning', {}),
        'schema_version': 'driving.actor_conditioning.v1',
        'policy': 'initially_visible_source_or_authorized_participant',
        'physics_roster_preserved': True,
        'eligible_actor_ids': [a['actor_id'] for a in state['actors'] if a['conditioning_eligible']]}
    return state


def validate_reference_seed(state, settings, *, bundle=None):
    """A source photograph cannot seed a new actor already visible at t=0."""
    if settings.get('method', 'reference') == 'factory':
        return
    # An attached t0 edit is already the reference image, not the unedited
    # source photograph. The environment verifies its file hash and the runtime
    # verifies the state hash; admit the actors covered by that edit receipt.
    edited_ids = set()
    if bundle:
        edit = bundle.get('initial_state_edit', {})
        if (edit.get('image_status') == 'edited RGB attached'
                and edit.get('edited_rgb_sha256')
                and edit['edited_rgb_sha256'] == bundle.get('image', {}).get('sha256')):
            edited_ids = set(state.get('initial_scene_edit', {}).get('edited_actor_ids', []))
    conflicts = []
    for actor in state.get('actors', []):
        if actor['actor_id'] in edited_ids:
            continue
        synthetic = (actor.get('origin') in {'synthetic', 'synthetic_proposed'}
                     or actor.get('initially_present_in_source') is False)
        if synthetic and actor.get('conditioning_eligible', True):
            status = visibility(actor, state)['status']
            if status not in {'outside_view', 'occluded'}:
                conflicts.append(actor['actor_id'])
    if conflicts:
        raise ValueError('reference first frame conflicts with initially visible synthetic actors: '
                         + ', '.join(conflicts)
                         + '; configure an image-edit initial_frame factory with alignment validation, '
                           'or choose actors continuously entering from outside the initial view')


def eligible_actors(state):
    return [a for a in state['actors'] if a.get('conditioning_eligible', True)]


def current_conditioning_state(state):
    """Source-image detection is provenance, not a lifetime camera blacklist.

    Recorded physical bodies must reach the live camera raster even if the
    source detector missed them or they began outside the first frame. The
    renderer handles current frustum clipping and box depth occlusion. Preserve
    explicit WS-only participants and the admission of synthetic additions.
    This returns a copy and does not alter the source roster or replay physics.
    """
    actors=[]
    for actor in state['actors']:
        current=dict(actor)
        synthetic=(actor.get('origin') in {'synthetic','synthetic_proposed'}
                   or actor.get('initially_present_in_source') is False)
        if not synthetic and actor.get('conditioning_reason')!='world_state_only_participant':
            current.setdefault('reference_conditioning_eligible',actor.get('conditioning_eligible',True))
            current.setdefault('reference_conditioning_reason',actor.get('conditioning_reason'))
            current.update(conditioning_eligible=True,conditioning_reason='recorded_body_in_current_state')
        actors.append(current)
    policy=dict(state.get('actor_conditioning',{}))
    policy.update(schema_version='driving.actor_conditioning.v2',
        policy='recorded_bodies_and_authorized_synthetic_entries',
        eligible_actor_ids=[a['actor_id'] for a in actors if a.get('conditioning_eligible',True)],
        source_visibility_role='initial RGB evidence only; current camera clipping and depth determine rendered boxes')
    return dict(state,actors=actors,actor_conditioning=policy)


def validate_synthetic_decisions(plan, synthetic, source_alternatives):
    decisions = plan.get('synthetic_actor_decisions', [])
    if not isinstance(decisions, list) or any(not isinstance(d, dict) for d in decisions):
        raise ValueError('synthetic_actor_decisions must be an array')
    expected = {a['actor_id'] for a in synthetic}
    if {d.get('actor_id') for d in decisions} != expected or len(decisions) != len(expected):
        raise ValueError('explain the selection of every synthetic actor exactly once')
    source_ids = {a['actor_id'] for a in source_alternatives}
    for decision in decisions:
        if not isinstance(decision.get('reason'), str) or not decision['reason'].strip():
            raise ValueError('synthetic actor requires a concrete selection reason')
        assessments = decision.get('source_actor_assessments', [])
        if (not isinstance(assessments, list)
                or any(not isinstance(a, dict) for a in assessments)
                or {a.get('actor_id') for a in assessments} != source_ids
                or len(assessments) != len(source_ids)
                or any(not isinstance(a.get('reason_not_reused'), str) or not a['reason_not_reused'].strip()
                       for a in assessments)):
            raise ValueError('explain why every visible source vehicle was not reused')
