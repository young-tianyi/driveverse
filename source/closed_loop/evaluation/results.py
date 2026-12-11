"""Outcome classification for executed driving episodes."""


def ego_contact(contact):
    return contact.get('kind') != 'controlled_actor_contact' and (
        not contact.get('other_actor_id') or contact['other_actor_id'] == 'ego' or contact.get('actor_id') == 'ego')


def completion(episode,*,runtime_error=None):
    """Report contact and completion independently; a safe stop is not a crash."""
    records=episode.get('records',[]);final=episode.get('final_info',{})
    if not records:return dict(collision=None,completed=False,success=None,reason='no executed state')
    elapsed=records[-1]['time_s'];horizon=episode['config']['duration_s']
    collisions=final.get('collisions',[])
    peers=[c for c in collisions if not ego_contact(c)]
    ego=[c for c in collisions if ego_contact(c)]
    contact=bool(ego) or bool(final.get('collision') and not collisions)
    completed=elapsed>=horizon-1e-6 or bool(episode.get('route_completed'))
    return dict(collision=contact,completed=completed,success=completed and not contact if not runtime_error else None,
        elapsed_s=elapsed,target_duration_s=horizon,route_completed=bool(episode.get('route_completed')),
        progress_m=round(records[-1]['ego']['route_s_m']-records[0]['ego']['route_s_m'],3),
        contacts=ego,non_ego_contacts=peers,non_ego_collision=bool(peers),any_collision=bool(collisions) or contact,
        reason='execution_error' if runtime_error else
            'collision' if contact else 'completed_without_collision' if completed else 'incomplete')


def outcome(episode,*,minimum_progress_m=None):
    records=episode.get('records',[])
    if not records:return {'status':'unknown','reason':'no executed episode'}
    final=episode.get('final_info',{})
    all_collisions=final.get('collisions',[])
    collisions=[c for c in all_collisions if ego_contact(c)]
    if collisions or (final.get('collision') and not all_collisions):
        return dict(status='fail',reason='executed ego contact',contacts=len(collisions))
    start,end=records[0],records[-1]
    horizon=float(episode['config']['duration_s'])
    complete=end['time_s']>=horizon-1e-6
    remaining=episode.get('route_length_m')
    route_complete=bool(episode.get('route_completed')) or (remaining is not None and end['ego']['route_s_m']>=remaining-1e-6)
    progress=end['ego']['route_s_m']-start['ego']['route_s_m']
    threshold=(max(2.,min(8.,start['ego']['speed_mps']*horizon*.15))
        if minimum_progress_m is None else minimum_progress_m)
    if (complete or route_complete) and progress>=threshold:
        status,reason='pass','contact-free completed horizon/route with progress'
    else:
        status,reason='inconclusive','safe stop, insufficient progress, or incomplete horizon'
    return dict(status=status,reason=reason,progress_m=round(progress,3),
        minimum_progress_m=threshold,completed_horizon=complete,route_complete=route_complete,
        elapsed_s=end['time_s'])
