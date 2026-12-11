"""Summarize interaction strength using existing hard-risk and response evidence."""
from __future__ import annotations
from closed_loop.evaluation.interaction_preflight import RISK_PROFILES


def numeric_review(metrics):
    actors={}
    evidence=metrics.get('action_criticality',{}).get('evidence_by_actor',{})
    profile=RISK_PROFILES['hard']
    for aid,event in metrics.get('per_event_actor',{}).items():
        probes=evidence.get(aid,[])
        effective=bool(event.get('meaningful_interaction') or probes)
        duration=event.get('longest_continuous_risk_s',0.)
        ttc=event.get('minimum_2d_ttc_s');gap=event.get('minimum_body_gap_m')
        strong=effective and (bool(probes) or bool(event.get('contact')) or duration>=.09 and (
            ttc is not None and ttc<=profile['ttc_s'] or
            gap is not None and gap<=profile['body_gap_m']))
        actors[aid]={'effective_pressure':effective,'high_pressure':bool(strong),
            'minimum_body_gap_m':gap,'minimum_ttc_s':ttc,'risk_duration_s':duration,
            'counterfactual_response_evidence':len(probes),'response_evidence':probes}
    effective=sum(a['effective_pressure'] for a in actors.values())
    strong=sum(a['high_pressure'] for a in actors.values())
    status='passed' if strong else 'warning' if effective else 'failed' if actors else 'unassessed'
    return {'schema_version':'scenario.ws_interaction_strength.v1','status':status,
        'summary_zh':{'passed':'已有高强度交互证据，具体难度由人工结合 WS 判断。',
            'warning':'有交互，但高压力证据不足。',
            'failed':'交互强度不足：没有有效逼近、持续冲突或响应必要性证据。',
            'unassessed':'暂无交互强度数据。'}[status],
        'effective_actor_count':effective,'high_pressure_actor_count':strong,
        'selected_actor_count':len(actors),'per_actor':actors,
        'maximum_ego_brake_mps2':metrics.get('maximum_brake_mps2'),
        'criteria':{'hard_ttc_s':profile['ttc_s'],'hard_body_gap_m':profile['body_gap_m'],
            'minimum_continuous_risk_s':.09},
        'meaning':'Existing dynamic-risk and counterfactual-response evidence. Proximity, stopping, actor count or ego braking alone does not qualify. Human review still decides rendering.'}
