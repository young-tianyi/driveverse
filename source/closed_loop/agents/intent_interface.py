"""Semantic Director interface. Numeric domains belong exclusively to Solver."""
from __future__ import annotations
from collections.abc import Mapping

PRIMITIVES = {'change_to_path', 'partial_change_to_path', 'turn_to_path', 'decelerate', 'yield', 'follow_path'}
COMPLETIONS = {'phase_complete', 'occupies_lane', 'pressure_reached', 'speed_reduced', 'yielded', 'clears_ego_corridor', 'occupies_ego_corridor'}
SUCCESS = {'collision_free', 'smooth_motion', 'near_ego', 'pressure_reached', 'lane_entered', 'ego_corridor_cleared', 'ego_passed'}

def intent_interface():
    return {
        'schema_version': 'scenario.intent.v1',
        'roles': [{'role_id': 'symbolic name', 'selector': {
            'source': 'junction_entry|parking_edge|adjacent_lane|ego_lane',
            'side': 'left|right|either', 'initial_state': 'parked|moving|any'}}],
        'stages': [{'stage_id': 'symbolic name', 'role': 'role_id',
            'primitive': '|'.join(sorted(PRIMITIVES)), 'target': 'ego_lane|opposite_lane|own_lane',
            'strength': 'mild|moderate|strong|high',
            'completion': '|'.join(sorted(COMPLETIONS)),
            'success': 'list from success_catalog'}],
        'relations': [{'type': 'after_completion|overlap|simultaneous', 'first': 'stage_id', 'second': 'stage_id'}],
        'success_catalog': sorted(SUCCESS),
        'motion_semantics': {
            'partial_change_to_path':'one combined approach, hold and retreat motion; includes withdrawing to source lane. Do not add a separate yield/recovery stage on the same role',
            'yield':'remain in source lane while reducing a moving vehicle speed; not a retreat motion',
            'decelerate':'brake a moving lead vehicle then recover',
            'turn_to_path':'follow supplied connection; no fabricated topology'},
        'semantics': {
            'after_completion': 'second starts after measured completion of first, not a guessed timestamp',
            'pressure_reached': 'meaningful intrusion at ego proximity; does not imply complete lane entry',
            'phase_complete': 'entire motion including retreat/recovery',
            'clears_ego_corridor': 'vehicle first crosses then fully leaves ego corridor',
            'near_ego': 'perceptible interaction with ego during the maneuver',
            'geometry': 'solver binds roles to existing actors and supplied connections; missing geometry is an explicit failure'},
        'ownership': 'Director supplies only intent, roles, topology of interaction and success. Solver chooses IDs, numeric thresholds, start clocks, positions, speeds, durations and domains. No numeric fields or actor IDs allowed.',
        'limits': 'one combined motion per physical role; only listed primitives/predicates; no arbitrary code or invented topology'}

def validate_intent(intent):
    if not isinstance(intent, Mapping) or intent.get('schema_version') != 'scenario.intent.v1':
        raise ValueError('expected scenario.intent.v1')
    def symbolic(node):
        if isinstance(node, (int, float)) and not isinstance(node, bool):
            raise ValueError('Director intent must not contain numeric parameters')
        if isinstance(node, Mapping):
            for key, value in node.items():
                if key in {'actor_id', 'parameters', 'variables', 'ego_control', 'background_controls', 'require'}:
                    raise ValueError(f'Director intent cannot own {key}')
                symbolic(value)
        elif isinstance(node, list):
            for value in node: symbolic(value)
    symbolic(intent)
    if set(intent) - {'schema_version', 'roles', 'stages', 'relations'}:
        raise ValueError('unknown intent field')
    roles=intent.get('roles', []); stages=intent.get('stages', [])
    if not roles or not stages: raise ValueError('intent needs roles and stages')
    ids=[r.get('role_id') for r in roles]; sids=[s.get('stage_id') for s in stages]
    if any(not isinstance(i,str) or not i for i in ids+sids) or len(set(ids))!=len(ids) or len(set(sids))!=len(sids):
        raise ValueError('role/stage IDs must be unique nonempty strings')
    for r in roles:
        if set(r)!={'role_id','selector'}: raise ValueError('role needs role_id and selector only')
        sel=r['selector']
        if set(sel)-{'source','side','initial_state'}: raise ValueError('unknown role selector')
        if sel.get('source') not in {'junction_entry','parking_edge','adjacent_lane','ego_lane'}: raise ValueError('unsupported role source')
        if sel.get('side','either') not in {'left','right','either'} or sel.get('initial_state','any') not in {'parked','moving','any'}: raise ValueError('unsupported role selector')
    for s in stages:
        if set(s)-{'stage_id','role','primitive','target','strength','completion','success'}: raise ValueError('unknown stage field')
        if s.get('role') not in ids or s.get('primitive') not in PRIMITIVES: raise ValueError('unknown role or primitive')
        if s.get('target','ego_lane') not in {'ego_lane','opposite_lane','own_lane'}: raise ValueError('unsupported target')
        if s.get('strength','moderate') not in {'mild','moderate','strong','high'}: raise ValueError('unsupported strength')
        if s.get('completion','phase_complete') not in COMPLETIONS or not isinstance(s.get('success',[]),list) or set(s.get('success',[]))-SUCCESS: raise ValueError('unsupported success/completion')
    stage_roles=[s['role'] for s in stages]
    if len(set(stage_roles))!=len(stage_roles):
        raise ValueError('intent v1 supports one combined motion per role; partial_change_to_path already includes retreat, do not append yield/recovery for that role')
    for r in intent.get('relations',[]):
        if set(r)!={'type','first','second'} or r['type'] not in {'after_completion','overlap','simultaneous'} or r['first'] not in sids or r['second'] not in sids or r['first']==r['second']: raise ValueError('unsupported relation')
    deps={i:[] for i in sids}
    for r in intent.get('relations',[]):
        if r['type']=='after_completion': deps[r['second']].append(r['first'])
    visited=set()
    def visit(i,active):
        if i in active: raise ValueError('intent dependency cycle')
        if i in visited:return
        for d in deps[i]:visit(d,active|{i})
        visited.add(i)
    for i in sids:visit(i,set())
    return intent
