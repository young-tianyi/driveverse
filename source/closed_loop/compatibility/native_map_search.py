"""Own-map boundary for the archived HarnessDrive candidate predictor.

The archived proposals, controls, calibrated dynamics, scoring and feedback stay
intact. Road membership, reference vertex coverage and the episode endpoint
depend on our WS instead of the original straight two-lane / eight-second scene.
"""
import math
from types import FunctionType

from shapely.geometry import Polygon
from shapely.prepared import prep


def footprint(actor):
    """Native right-handed image coordinates -> WS map coordinates."""
    co, si = math.cos(actor['yaw']), math.sin(actor['yaw'])
    return Polygon([(actor['x']+dx*co-dy*si, -(actor['y']+dx*si+dy*co))
        for dx,dy in [(-actor['half_length'],-actor['half_width']),
                      (-actor['half_length'],actor['half_width']),
                      (actor['half_length'],actor['half_width']),
                      (actor['half_length'],-actor['half_width'])]])


class MapSearch:
    def __init__(self, archived, road, episode_end_s, initial_actor, edge_tolerance_m=.05):
        self.archived, self.road = archived, road
        self.prepared_road = prep(road)
        # Source boxes, curb polylines and their piecewise polygon join do not
        # agree to the millimetre. This affects map membership only: actual
        # physical bodies, contact tests and the saved road are unchanged.
        self.edge_tolerance_m = edge_tolerance_m
        self.episode_end_s = float(episode_end_s)
        self.initial_offroad_area = self.offroad_area(initial_actor)
        self.departure_budget = (self.initial_offroad_area if
            footprint(initial_actor).intersection(road).area>1e-7 else 0.)
        # Rebind only compare's call to forecast. No shared module/global map
        # replacement: two Actors in different scenes keep their own geometry.
        self.compare = FunctionType(archived.compare.__code__,
            dict(archived.compare.__globals__, forecast=self.forecast))

    def __getattr__(self, name):
        return getattr(self.archived, name)

    def offroad_area(self, actor):
        body = footprint(actor)
        if self.prepared_road.covers(body): return 0.
        body = body.buffer(-self.edge_tolerance_m,join_style=2)
        return body.difference(self.road).area

    def road_supported(self, actor, previous_offroad_area):
        outside = self.offroad_area(actor)
        # Some recorded curbside vehicles already straddle an extracted edge.
        # Preserve their measured pose and allow departure toward the road,
        # without inflating pavement or permitting a new/worsening excursion.
        budget = min(self.departure_budget, previous_offroad_area)
        return outside <= budget+1e-7, outside

    def coverage(self, actor, route, horizon):
        report = self.archived.coverage(actor,route,horizon)
        if report['status'] != 'endpoint_context_only': return report
        # On a bend, the closest point can be an INTERNAL polyline vertex.
        # The straight-road archive mistakes the preceding segment's raw>1
        # projection for the end of the whole reference, even with 30 m ahead.
        nearest = None
        for i,(a,b) in enumerate(zip(route,route[1:])):
            dx,dy = b['x']-a['x'],b['y']-a['y']; length = math.hypot(dx,dy)
            if length<1e-6: continue
            raw = ((actor['x']-a['x'])*dx+(actor['y']-a['y'])*dy)/(length*length)
            q = min(1.,max(0.,raw))
            distance = math.hypot(actor['x']-a['x']-q*dx,actor['y']-a['y']-q*dy)
            if nearest is None or distance<nearest[0]: nearest = (distance,i,raw)
        _,i,raw = nearest
        internal = (raw>1. and i<len(route)-2) or (raw<0. and i>0)
        if internal:
            enough = report['remaining_supplied_route_m']>=report['required_horizon_support_m']
            report.update(local_segment_available=True,forecast_supported=enough,
                status='supported' if enough else 'insufficient_forward_coverage')
        return report

    def forecast(self, state, proposal, model):
        """Archived forecast, with instance map support and the real endpoint.

        Keep the original .05 s predictor and .25 s first hold, reactive Ego,
        contact truncation, finite reference support and returned score fields.
        """
        a = self.archived
        s = dict(state,npc=dict(state['npc']),ego=dict(state['ego']))
        minimum = min_at = first_brake = short = reason = None
        collision = False; max_offset = elapsed = 0.
        ego_extrapolated = a.speed(s['ego'])>15.
        def control_supported():
            if proposal['kind'] not in ('precision','precision_coast'): return True
            from route_precision import project
            route = s['npc_route_ahead']
            target = project(s['npc'],route)['arc_m']+proposal['lookahead']
            length = sum(math.hypot(b['x']-p['x'],b['y']-p['y']) for p,b in zip(route,route[1:]))
            return target<=length
        if control_supported(): first = a.control_for(s,proposal)
        else:
            first = None
            reason = 'precision_target_exceeds_supplied_route'
        u = first
        outside = self.offroad_area(s['npc'])
        steps = min(round(a.HORIZON/a.DT),
                    max(0,round((self.episode_end_s-state['t'])/a.DT)))
        for j in range(steps):
            for role in ('npc','ego'):
                if not self.coverage(s[role],s[role+'_route_ahead'],a.DT)['forecast_supported']:
                    reason = 'finite_route_support_exhausted'; break
            if reason: break
            if j%a.HOLD == 0:
                if not control_supported():
                    reason = 'precision_target_exceeds_supplied_route'; break
                u = a.control_for(s,proposal)
            eu,_ = a.reactive_ego(s['ego'],s['npc'],s['ego_route_ahead'],s['ego_cruise_speed_mps'])
            if eu['brake']>0 and first_brake is None: first_brake = j*a.DT
            n = a.advance(s['npc'],u,model); e = a.advance(s['ego'],eu,model)
            s = dict(s,npc=n,ego=e,t=state['t']+(j+1)*a.DT); elapsed = (j+1)*a.DT
            if j == a.HOLD-1: short = dict(npc=n,ego=e)
            _,k = a.route_target(n,s['npc_route_ahead']); p = s['npc_route_ahead'][k]
            off = abs(-math.sin(p['yaw'])*(n['x']-p['x'])+math.cos(p['yaw'])*(n['y']-p['y']))
            max_offset = max(max_offset,off)
            supported,outside = self.road_supported(n,outside)
            if not supported:
                reason = 'predicted_footprint_outside_route_corridor'; break
            # The calibrated controlled body is the Actor. A SimWAM Ego can
            # legitimately exceed 15 m/s during a run; its reactive forecast
            # is only a surrogate hypothesis, not a second controlled Actor.
            # Report extrapolation instead of discarding every Actor command
            # because the real Ego accelerated. Actor support stays unchanged.
            ego_extrapolated = ego_extrapolated or a.speed(e)>15.
            if a.speed(n)>15.:
                reason = 'speed_outside_model_development_support'; break
            ttc = a.swept_box_ttc(n,e)
            if ttc == 0.:
                collision = True; break
            if ttc is not None and (minimum is None or ttc<minimum): minimum = ttc; min_at = elapsed
        hold_supported = short is not None and (reason is None or elapsed>a.HOLD*a.DT+1e-8)
        result=dict(id=proposal['id'],proposal=proposal,control=first,
            predicted_precontact_min_TTC_s=minimum if reason is None else None,
            partial_prediction_min_TTC_s=minimum,long_prediction_supported=reason is None,
            predicted_min_at_s=min_at,predicted_overlap=collision,predicted_first_ego_brake_s=first_brake,
            max_route_offset_m=max_offset,predicted_hold_end=short,predicted_seconds=elapsed,
            status='available' if reason is None or hold_supported else 'unavailable',reason=reason,
            prediction_status='contact_truncated' if collision else 'complete' if reason is None else 'unsupported',
            hold_prediction_available=short is not None)
        if ego_extrapolated:
            result['ego_surrogate_extrapolation']=dict(archived_speed_limit_mps=15.,
                observed_ego_speed_mps=a.speed(state['ego']),
                note='Reactive surrogate prediction outside archived speed support; actual Ego state/control unchanged.')
        return result
