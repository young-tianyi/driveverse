"""Executed-event feedback for Director prompts; never rejects or retries a case."""
from collections import Counter
import json
from pathlib import Path
import random

CONFIG = Path(__file__).resolve().parents[2]/'configs/event_balance.json'
LABELS = {
    'cut_in':'相邻车辆切入', 'pedestrian_crossing':'行人横穿',
    'lead_hard_brake':'前车急刹', 'parking_exit':'路侧/停车位驶出',
    'junction_crossing':'横向车辆穿越路口', 'junction_merge':'支路/路口转弯汇入',
    'oncoming_encroachment':'对向车辆侵入', 'lateral_blocking':'侧向争道',
    'close_rear_following':'后车紧跟',
}


def feedback_from_annotations(annotations, targets):
    counts=Counter();denominator=0;annotated=0
    for annotation in annotations:
        annotated+=1
        types={t for event in annotation.get('events',[]) if event.get('high_pressure') is True
               for t in event.get('types',[])}
        # Count pressure cases, including types outside the target vocabulary.
        if not types:continue
        denominator+=1;counts.update(types)
    factors=[]
    for event,limits in targets.items():
        rate=counts[event]/denominator if denominator else 0.
        midpoint=sum(limits)/2
        factors.append(dict(event_type=event,label_zh=LABELS[event],count=counts[event],
            observed_rate=rate,target_range=limits,
            underrepresented=rate<limits[0],
            coverage_deficit=max(0.,limits[0]-rate),
            suggestion_weight=min(2.5,max(.7,(midpoint+.02)/(rate+.02)))))
    return dict(evidence_scope='accepted_executed_annotations',annotated_cases=annotated,
        high_pressure_cases=denominator,factors=factors)


def accepted_event_feedback(app):
    config=json.loads(CONFIG.read_text())
    with app.connect() as db:
        rows=db.execute("""SELECT i.id,r.fingerprint FROM items i JOIN reviews r ON r.item_id=i.id
            WHERE i.kind='video' AND r.decision='accepted' AND r.fingerprint=i.fingerprint""").fetchall()
    annotations=[]
    for row in rows:
        path=app.store/'actual_factor_annotations'/(row['id']+'.json')
        if not path.is_file():continue
        annotation=json.loads(path.read_text())
        if annotation.get('asset_fingerprint')==row['fingerprint']:
            annotations.append(annotation)
    result=feedback_from_annotations(annotations,config['high_pressure_event_coverage_ranges'])
    result.update(config_version=config['version'],max_priorities=2,
        unannotated_accepted_cases=len(rows)-len(annotations),
        refresh='read current accepted annotations before each Director call')
    return result


def scene_event_feedback(feedback, context, *, rng=None):
    """Choose up to two weak-mechanism suggestions using current actor abilities.

    Applicability only changes suggestions, never scene eligibility or execution.
    """
    rng=rng or random
    from closed_loop.director.director_opportunities import path_opportunities
    paths=path_opportunities(context)
    actors=[a for a in context['nearby_vehicles']+context.get('optional_added_participants',[]) if a.get('selectable')]
    caps={c for a in actors for c in a.get('capabilities',[])}
    vehicles=[a for a in actors if not a['category'].startswith('human.pedestrian')]
    front=[a for a in vehicles if -2<a['forward_m']<55 and a['heading_alignment']>.5]
    applicable={
        'cut_in':bool(front), 'lateral_blocking':bool(front),
        'pedestrian_crossing':'pedestrian' in caps,
        'lead_hard_brake':any(abs(a['left_m'])<3.5 and a['forward_m']>0 for a in front),
        'parking_exit':'parking_exit' in caps,
        'junction_crossing':any(p['geometry_hint']=='transverse_or_opposing_path' for p in paths),
        'junction_merge':any(p['geometry_hint']=='joins_forward_direction' for p in paths),
        'oncoming_encroachment':'oncoming_encroachment' in caps,
        'close_rear_following':'rear_following' in caps,
    }
    pool=[f for f in feedback['factors'] if f['underrepresented'] and applicable.get(f['event_type'])]
    selected=[]
    while pool and len(selected)<2:
        choice=rng.choices(pool,weights=[f['suggestion_weight']*f['coverage_deficit']/(f['target_range'][0]+.02)
                                       for f in pool],k=1)[0]
        selected.append(choice);pool.remove(choice)
    return {**feedback,'priority_suggestions':selected,'path_opportunities':paths,
        'instruction_zh':DIRECTOR_FEEDBACK_INSTRUCTION}


DIRECTOR_FEEDBACK_INSTRUCTION = '''这是已通过结果中实际发生的高压力事件反馈，不是当前场景状态，也不是固定任务清单。
优先考虑 priority_suggestions 中欠缺的机制，但必须结合当前首帧道路、参与者位置及可执行运动判断；不适合时自由设计其他高难机制，不要求凑配额、不因此跳过本帧。
不要默认用“侧车切入后停车”或“行人横穿”替代所有机制。横向车应在 Ego 即将抵达时通过实际冲突区；汇入应在支路/转向与 Ego 的前方路径交汇，不能只是普通并行换道；急刹应让真正位于行进前方的车辆产生短时闭合压力，不把横穿车减速算作前车急刹。
在最长10秒内优先形成至少两次有因果衔接的强交互：第一事件改变 Ego 动作后，第二事件根据实际速度与到达时间再次形成短反应窗口；不要把多个无动作 Actor 或同一动作的多个阶段当成多事件。威胁以 Ego 前方/侧前方为主，后方只作紧跟/延迟制动配合，不主动加速追撞。
数值比例只指导批量多样性，不是本条验收条件。用户的具体场景要求优先。骑行者不需要补足。'''
