"""High-level action schema and the 20 Hz executor (pure pursuit + PI speed).

The model chooses intent; this file only tracks it. Guards are opt-in per action
(the model decides), and every guard intervention is reported back.
"""
import math

import numpy as np

from . import predict as P

PRED_TS = np.arange(0.0, 2.61, 0.2)

GUARDS = ('none', 'lead', 'all')
HIDDEN_DZ = 30.0  # same as oracle.HIDDEN_DZ
DRIVE_OVER_PROPS = ('dirtdebris',)  # same list as oracle.DRIVE_OVER_PROPS
LIMITS = dict(target_speed=(-3.0, 20.0), duration=(0.5, 4.0), lateral_offset=(-4.5, 4.5), stop_at=(0.0, 120.0))


class ActionError(ValueError):
    pass


def validate_action(a, expected_seq=None):
    if not isinstance(a, dict):
        raise ActionError('action must be an object')
    need = {'seq', 'target_speed', 'duration', 'lateral_offset', 'stop_at', 'guard', 'note'}
    if set(a) != need:
        raise ActionError('fields must be exactly %s (got %s)' % (sorted(need), sorted(a)))
    if type(a['seq']) is not int or (expected_seq is not None and a['seq'] != expected_seq):
        raise ActionError('stale/mismatched seq %r (current %r)' % (a['seq'], expected_seq))
    for k in ('target_speed', 'duration', 'lateral_offset'):
        v = a[k]
        lo, hi = LIMITS[k]
        if type(v) not in (int, float) or not math.isfinite(v) or not lo <= v <= hi:
            raise ActionError('%s must be a number in [%g, %g]' % (k, lo, hi))
    if abs(a['duration'] / 0.05 - round(a['duration'] / 0.05)) > 1e-6:
        raise ActionError('duration must be a multiple of 0.05 s')
    if a['stop_at'] is not None:
        v = a['stop_at']
        lo, hi = LIMITS['stop_at']
        if type(v) not in (int, float) or not math.isfinite(v) or not lo <= v <= hi:
            raise ActionError('stop_at must be null or a number in [0, 120] (metres ahead of the front bumper)')
    if a['guard'] not in GUARDS:
        raise ActionError('guard must be one of %s' % (GUARDS,))
    if not isinstance(a['note'], str) or len(a['note']) > 400:
        raise ActionError('note must be a string of at most 400 chars')
    return a


def smoothstep(x):
    x = min(1.0, max(0.0, x))
    return x * x * (3 - 2 * x)


class VehicleParams:
    def __init__(self, ego):
        pc = ego.get_physics_control()
        wheels = pc.wheels
        try:
            front = np.mean([[w.position.x, w.position.y] for w in wheels[:2]], 0)
            rear = np.mean([[w.position.x, w.position.y] for w in wheels[2:]], 0)
            wb = float(np.hypot(*(front - rear))) / 100.0
        except Exception:
            wb = 2.9
        self.wheelbase = wb if 1.5 < wb < 6.0 else 2.9
        try:
            self.max_steer = math.radians(float(wheels[0].max_steer_angle))
        except Exception:
            self.max_steer = math.radians(70.0)
        if not 0.2 < self.max_steer < 1.6:
            self.max_steer = math.radians(70.0)
        bb = ego.bounding_box
        self.ex, self.ey = bb.extent.x, bb.extent.y


def lane_gap_unsafe(f, ego_ex, lx, v_ego, va, relaxed=False):
    """Gap rule for entering an adjacent lane. relaxed = yielding to an emergency vehicle behind us
    (predictive braking still protects against an actual hit)."""
    if f >= 0:
        gap = f - ego_ex - lx
        if relaxed:
            return gap, gap < max(2.0, 0.3 * v_ego) or (v_ego > va and gap < (v_ego - va) * 1.0 + 2.0)
        return gap, gap < max(3.0, 0.6 * v_ego) or (v_ego > va and gap < (v_ego - va) * 2.0 + 3.0)
    gap = -f - ego_ex - lx
    if relaxed:
        return gap, gap < 2.5 or (va > v_ego and gap < (va - v_ego) * 1.5 + 2.5)
    return gap, gap < 4.0 or (va > v_ego and gap < (va - v_ego) * 3.0 + 4.0)


class GuardScan:
    """Cheap per-tick scan for lead objects in the commanded corridor and crossing conflicts."""

    def __init__(self, world, ego, route, parked):
        self.world, self.ego, self.route, self.parked = world, ego, route, parked

    def scan(self, x, y, s, offset_fn, speed, params, want_cross):
        route = self.route
        lead = None  # (gap, along_speed)
        cross = None  # (stop_s, actor id)
        half = params.ey
        self.movers = []
        self.statics = []
        self.ev_behind = None
        ego_yaw = math.radians(self.ego.get_transform().rotation.yaw)
        ego_z = self.ego.get_transform().location.z
        cy, sy = math.cos(ego_yaw), math.sin(ego_yaw)
        for a in self.world.get_actors():
            t = a.type_id
            if a.id == self.ego.id or not (t.startswith('vehicle.') or t.startswith('walker.') or t.startswith('static.prop')):
                continue
            if t.startswith('static.prop') and any(w in t for w in DRIVE_OVER_PROPS):
                continue  # flat road debris: driven over, never an obstacle
            loc = a.get_transform().location
            if abs(loc.z - ego_z) > HIDDEN_DZ:
                continue  # hidden below ground until its scenario triggers
            va = a.get_velocity()
            spd_a = math.hypot(va.x, va.y)
            if math.hypot(loc.x - x, loc.y - y) > max(55.0, 2.8 * spd_a + 15.0):
                continue
            if t.startswith('vehicle.') and spd_a > 2.0 and (a.attributes.get('special_type', '') == 'emergency'
                                                             or any(w in t for w in ('ambulance', 'police', 'firetruck'))):
                # only a MOVING emergency vehicle is yielded to (a police car parked at an accident is an obstacle)
                fe = (loc.x - x) * cy + (loc.y - y) * sy
                le = -(-(loc.x - x) * sy + (loc.y - y) * cy)
                if fe < 0 and abs(le) < 2.0:
                    self.ev_behind = 'v%d' % a.id
            pr = route.project(loc.x, loc.y, s - 3.0, s + 50.0)
            if pr is None:
                continue
            s_a, lat_a, _, dist = pr
            bex, bey = P.actor_extents(a)
            v = a.get_velocity()
            rh = math.radians(route.heading_at(s_a))
            along = v.x * math.cos(rh) + v.y * math.sin(rh)
            if s_a > s and abs(lat_a - offset_fn(s_a)) < half + bey + 0.35 and dist < 6.0:
                gap = s_a - s - params.ex - bex
                if lead is None or gap < lead[0]:
                    lead = (gap, along, 'v%d' % a.id)
                continue
            if math.hypot(v.x, v.y) <= 0.4 and math.hypot(loc.x - x, loc.y - y) < 15.0 and bex > 0.05:
                self.statics.append(dict(id=('s' if t.startswith('static') else 'v' if t.startswith('vehicle') else 'w') + str(a.id),
                                         x=loc.x, y=loc.y, yaw=a.get_transform().rotation.yaw, ex=bex, ey=bey))
            if math.hypot(v.x, v.y) > 0.4 and math.hypot(loc.x - x, loc.y - y) < max(40.0, 2.8 * math.hypot(v.x, v.y) + 12.0) \
                    and not t.startswith('static'):  # radius covers the 2.6 s prediction horizon of fast movers
                tf_a = a.get_transform()
                self.movers.append(dict(id=('w' if t.startswith('walker') else 'v') + str(a.id), x=loc.x, y=loc.y,
                                        vx=v.x, vy=v.y, yaw=tf_a.rotation.yaw, yaw_rate_dps=a.get_angular_velocity().z,
                                        ex=bex, ey=bey, walker=t.startswith('walker'), s_a=s_a))
            if want_cross and math.hypot(v.x, v.y) > 0.4:
                if along > 0.82 * math.hypot(v.x, v.y):
                    # same direction: only a cut-in if ahead of our front and drifting toward our corridor
                    v_left = -(-v.x * math.sin(rh) + v.y * math.cos(rh))
                    toward = v_left * (-1 if lat_a - offset_fn(s_a) > 0 else 1)
                    if s_a < s + params.ex + 1.0 or toward < 0.5:
                        continue
                self._cross(route, s, offset_fn, speed, params, loc.x, loc.y, v.x, v.y, bey, a.id, out := [])
                if out and (cross is None or out[0][0] < cross[0]):
                    cross = out[0]
        for p in self.parked:
            if math.hypot(p['x'] - x, p['y'] - y) < 15.0:
                self.statics.append(dict(id=p['id'], x=p['x'], y=p['y'], yaw=p['yaw'], ex=p['ex'], ey=p['ey']))
            if math.hypot(p['x'] - x, p['y'] - y) > 45.0:
                continue
            pr = route.project(p['x'], p['y'], s - 3.0, s + 45.0)
            if pr is None:
                continue
            s_a, lat_a, _, dist = pr
            if s_a > s and abs(lat_a - offset_fn(s_a)) < half + p['ey'] + 0.35 and dist < 6.0:
                gap = s_a - s - params.ex - p['ex']
                if lead is None or gap < lead[0]:
                    lead = (gap, 0.0, p['id'])
        return lead, cross

    def predictive(self, frame, s, speed, v_target, offset_fn, params):
        """Footprint collision check vs CTRV-predicted movers. Returns (actor id, t) if continuing toward
        v_target would collide within 2.6 s while braking now (4.5 m/s^2) would not; else None."""
        movers = getattr(self, 'movers', [])
        if not movers:
            return None
        v0 = max(0.0, speed)
        acc = max(-3.0, min(3.5, (v_target - v0) / 1.0))  # controller reaches ~4-5 m/s^2 from rest; 3.5 is a mild underestimate
        s_cont = s + np.maximum(0.0, v0 * PRED_TS + 0.5 * acc * PRED_TS ** 2) if acc >= 0 else \
            s + np.array([max(0.0, v0 * t + 0.5 * acc * t * t) if v0 + acc * t > 0 else v0 * v0 / (-2 * acc) for t in PRED_TS])
        t_stop = v0 / 4.5
        s_brake = s + np.array([v0 * min(t, t_stop) - 0.5 * 4.5 * min(t, t_stop) ** 2 for t in PRED_TS])

        def ego_fp(svals):
            pts = [self.route.point_at(sv, offset_fn(sv)) for sv in svals]
            xs = np.array([q[0] for q in pts]); ys = np.array([q[1] for q in pts])
            hs = np.radians([q[2] for q in pts])
            # anchor the first sample at the true pose (route projection may differ slightly)
            xs = xs - xs[0] + frame.x; ys = ys - ys[0] + frame.y; hs[0] = math.radians(frame.yaw)
            return P.circles(xs, ys, hs, params.ex, params.ey)
        cont, rc = ego_fp(s_cont)
        brake, rb = ego_fp(s_brake)
        best = None
        for m in movers:
            f, _ = frame.point(m['x'], m['y'])
            mh = math.degrees(math.atan2(m['vy'], m['vx']))
            same_dir = abs(((mh - frame.yaw) + 180) % 360 - 180) < 35
            if f < -params.ex and same_dir:
                continue  # following traffic behind us: braking cannot help
            xs, ys, hs = P.mover_path(m, PRED_TS)
            mc, mr = P.circles(xs, ys, hs, m['ex'], m['ey'])
            c_cont = P.clearance(cont, rc, mc, mr)
            hit = np.where(c_cont < 0.0)[0]
            if not len(hit) or hit[0] == 0:
                continue  # no conflict, or already overlapping now (contact: not a braking decision)
            if (P.clearance(brake, rb, mc, mr) < 0.0).any():
                continue  # braking would not avoid it either
            t_hit = float(PRED_TS[hit[0]])
            if best is None or t_hit < best[1]:
                best = (m['id'], t_hit)
        return best

    def side_clearance_hold(self, frame, s, speed, off_now, offset_fn, params):
        """If the commanded lateral path would sweep our footprint into a stationary object beside us
        (bike, prop, parked car) while keeping the current offset would not, return (id, gap, off_now)."""
        statics = getattr(self, 'statics', [])
        if not statics:
            return None
        ts = np.arange(0.0, 1.61, 0.2)
        s_path = s + max(0.5, speed) * ts

        def fp(fn):
            pts = [self.route.point_at(sv, fn(sv)) for sv in s_path]
            return P.circles(np.array([q[0] for q in pts]), np.array([q[1] for q in pts]),
                             np.radians([q[2] for q in pts]), params.ex, params.ey)
        cmd, hold = fp(offset_fn), fp(lambda sv: off_now)
        worst = None
        for st in statics:
            f, _ = frame.point(st['x'], st['y'])
            if not -(params.ex + st['ex'] + 1.0) <= f <= params.ex + st['ex'] + 2.0:
                continue  # only objects beside us; things ahead are the lead guard's job
            sc = P.circles(np.full(len(ts), st['x']), np.full(len(ts), st['y']),
                           np.full(len(ts), math.radians(st['yaw'])), st['ex'], st['ey'])
            c_cmd = float(P.clearance(cmd[0], cmd[1], sc[0], sc[1]).min())
            c_hold = float(P.clearance(hold[0], hold[1], sc[0], sc[1]).min())
            if c_cmd < 0.0 and c_hold > c_cmd + 0.1 and (worst is None or c_cmd < worst[1] - 0.5):
                worst = (st['id'], round(c_cmd + 0.5, 2))
        return None if worst is None else worst + (off_now,)

    def lane_change_hold(self, carla_map, frame, target_xy, speed, params, ld, relaxed=False):
        """If the steering target lies in an adjacent same-direction lane without a safe gap, return
        (blocking id, gap, hold target xy) to keep tracking the current lane; else None."""
        import carla
        wp = carla_map.get_waypoint(carla.Location(x=frame.x, y=frame.y), project_to_road=True)
        if wp is None or wp.is_junction:
            return None
        nxt = wp.next(max(2.0, ld))
        if not nxt:
            return None
        # At lane splits (exit ramps, added lanes) next() returns several branches. Hold the branch we are
        # actually heading along; taking nxt[0] blindly once steered the car at speed into a diverging lane
        # and a guardrail.
        ref = (frame.x + ld * frame.c, frame.y + ld * frame.s)
        centre = min(nxt, key=lambda q: math.hypot(q.transform.location.x - ref[0], q.transform.location.y - ref[1]))
        if centre.is_junction:
            return None
        if math.hypot(centre.transform.location.x - ref[0], centre.transform.location.y - ref[1]) > 0.5 * centre.lane_width + 0.5:
            return None  # our lane does not continue where we are heading: never steer to it
        lane = __import__('oracle').EgoFrame(centre.transform)
        _, lat = lane.point(*target_xy)
        w = centre.lane_width
        if abs(lat) < 0.5 * w:
            return None  # target stays in the current lane
        side = 1 if lat > 0 else -1
        adj = centre.get_left_lane() if side > 0 else centre.get_right_lane()
        if adj is None or adj.lane_type != carla.LaneType.Driving or (adj.lane_id > 0) != (centre.lane_id > 0):
            return None  # opposite-direction / non-driving lanes are left to the driver and the predictor
        here = __import__('oracle').EgoFrame(wp.transform)
        v_ego = max(0.0, speed)
        worst = None
        for a in self.world.get_actors().filter('vehicle.*'):
            if a.id == self.ego.id:
                continue
            loc = a.get_transform().location
            if math.hypot(loc.x - frame.x, loc.y - frame.y) > 60.0 or abs(loc.z - self.ego.get_location().z) > HIDDEN_DZ:
                continue
            f, l = here.point(loc.x, loc.y)
            if abs(l - side * w) > 0.6 * w:
                continue
            v = a.get_velocity()
            va = v.x * here.c + v.y * here.s
            lx = a.bounding_box.extent.x
            gap, unsafe = lane_gap_unsafe(f, params.ex, lx, v_ego, va, relaxed)
            if unsafe and (worst is None or gap < worst[1]):
                worst = ('v%d' % a.id, round(gap, 1))
        if worst is None:
            return None
        loc = centre.transform.location
        return worst + ((loc.x, loc.y), 'lane_change_hold_yield_relaxed' if relaxed else 'lane_change_hold')

    def rear_gap(self, frame, params):
        """Smallest bumper gap to anything directly behind the ego (ego frame, straight reverse)."""
        best = None
        items = []
        for a in self.world.get_actors():
            t = a.type_id
            if a.id == self.ego.id or not (t.startswith('vehicle.') or t.startswith('walker.') or t.startswith('static.prop')):
                continue
            loc = a.get_transform().location
            if math.hypot(loc.x - frame.x, loc.y - frame.y) > 20.0 or abs(loc.z - self.ego.get_location().z) > HIDDEN_DZ \
                    or (t.startswith('static.prop') and any(w in t for w in DRIVE_OVER_PROPS)):
                continue
            items.append((loc.x, loc.y) + tuple(P.actor_extents(a)))
        for p in self.parked:
            if math.hypot(p['x'] - frame.x, p['y'] - frame.y) < 20.0:
                items.append((p['x'], p['y'], p['ex'], p['ey']))
        for x, y, ex, ey in items:
            f, l = frame.point(x, y)
            if f < 0 and abs(l) < params.ey + max(ex, ey) * 0.7 + 0.3:
                gap = -f - params.ex - min(ex, ey * 2)
                best = gap if best is None else min(best, gap)
        return best

    @staticmethod
    def _cross(route, s, offset_fn, speed, params, px, py, vx, vy, half_w, aid, out):
        lo = route.index_at(max(0.0, s - 1.0))
        hi = route.index_at(s + 35.0) + 1
        if hi - lo < 1:
            return
        a = route.xy[lo:hi]
        d = route.seg_dir[lo:hi]
        L = route.seg_len[lo:hi]
        ts = np.arange(0.0, 4.01, 0.25)
        P = np.stack([px + vx * ts, py + vy * ts], 1)
        rel = P[:, None, :] - a[None]
        tt = np.clip((rel * d[None]).sum(2), 0, L[None])
        foot = a[None] + d[None] * tt[..., None]
        diff = P[:, None, :] - foot
        right = -diff[..., 0] * d[None, :, 1] + diff[..., 1] * d[None, :, 0]
        offs = np.array([offset_fn(route.s[i]) for i in range(lo, hi)])
        lat = -right - offs[None, :]
        dist = np.hypot(diff[..., 0], diff[..., 1])
        k = dist.argmin(1)
        idx = np.arange(len(ts))
        inside = np.abs(lat[idx, k]) < params.ey + half_w + 0.6
        if not inside.any():
            return
        i_in = int(np.argmax(inside))
        rest = np.where(~inside[i_in:])[0]
        t_exit = float(ts[i_in + rest[0]]) if len(rest) else 6.0
        s_c = float(route.s[lo + int(k[i_in])] + tt[i_in, k[i_in]])
        ahead = s_c - s - params.ex
        if ahead < -1.0 or ahead > 30.0:
            return
        v_exp = max(speed, 3.0)
        t_e = max(0.0, ahead - 1.0) / v_exp
        if ts[i_in] - 1.0 <= t_e <= t_exit + 1.0:
            out.append((s_c - params.ex - 3.0, 'v%d' % aid))


class Executor:
    def __init__(self, action, route, params, s0, offset0, speed0):
        self.a = action
        self.route, self.p = route, params
        self.s0, self.off0 = s0, offset0
        self.blend = max(8.0, 2.2 * max(0.0, speed0))  # lateral transition length from the CURRENT speed
        self.s_stop = None if action['stop_at'] is None else s0 + float(action['stop_at'])
        self.integral = 0.0
        self.prev_steer = None
        self.events = []
        self.min_lead_gap = None
        self.v_max = 0.0

    def offset_ref(self, s):
        return self.off0 + (self.a['lateral_offset'] - self.off0) * smoothstep((s - self.s0) / self.blend)

    def reverse_step(self, speed, rear_gap, sim_time):
        """Negative target speed: straight-line reverse (steer 0), optional rear guard."""
        want = -self.a['target_speed']  # positive reverse speed
        back = max(0.0, -speed)
        self.v_max = max(self.v_max, back)
        if rear_gap is not None:
            self.min_lead_gap = rear_gap if self.min_lead_gap is None else min(self.min_lead_gap, rear_gap)
            allow = math.sqrt(2 * 3.0 * max(0.0, rear_gap - 0.8))
            if allow < want:
                want = allow
                if not self.events or self.events[-1][1] != 'rear':
                    self.events.append((round(sim_time, 2), 'rear', 'behind', round(rear_gap, 1)))
        if speed > 0.3:  # still rolling forward: stop first
            return dict(throttle=0.0, steer=0.0, brake=1.0, reverse=False), dict(v_ref=-round(want, 2))
        if want < 0.05:
            return dict(throttle=0.0, steer=0.0, brake=1.0, reverse=True), dict(v_ref=0.0)
        err = want - back
        if err < -0.3:
            return dict(throttle=0.0, steer=0.0, brake=min(1.0, 0.35 * -err), reverse=True), dict(v_ref=-round(want, 2))
        throttle = min(0.6, max(0.0, 0.25 + 0.25 * err))
        return dict(throttle=throttle, steer=0.0, brake=0.0, reverse=True), dict(v_ref=-round(want, 2))

    def target_point(self, s, speed):
        ld = min(14.0, max(3.5, 2.0 + 0.55 * max(0.0, speed)))
        tx, ty, _ = self.route.point_at(s + ld, self.offset_ref(s + ld))
        return (tx, ty), ld

    def step(self, frame, speed, s, offset, scan, dt, sim_time, hold=None, pred=None, side_hold=None):
        """frame: oracle.EgoFrame of current pose. Returns carla control dict + debug."""
        p, route, a = self.p, self.route, self.a
        if speed < -0.3:  # still rolling backwards after a reverse action: stop first
            return dict(throttle=0.0, steer=0.0, brake=1.0), dict(v_ref=0.0, guard=None)
        v = max(0.0, speed)
        self.v_max = max(self.v_max, v)
        # Lateral: pure pursuit on the offset route.
        ld = min(14.0, max(3.5, 2.0 + 0.55 * v))
        if hold is not None:
            tx, ty = hold[2]
        elif side_hold is not None:
            tx, ty, _ = route.point_at(s + ld, side_hold[2])
        else:
            tx, ty, _ = route.point_at(s + ld, self.offset_ref(s + ld))
        f, l = frame.point(tx, ty)
        alpha = math.atan2(l, max(f, 0.1))
        delta = math.atan(2.0 * p.wheelbase * math.sin(alpha) / ld)
        steer = max(-1.0, min(1.0, -delta / p.max_steer))
        if self.prev_steer is not None:
            steer = 0.65 * steer + 0.35 * self.prev_steer
        self.prev_steer = steer
        # Longitudinal reference.
        v_ref = a['target_speed']
        k = route.curvature_ahead(s, max(10.0, 2.5 * v))
        if k > 1e-3:
            v_ref = min(v_ref, math.sqrt(3.0 / k))
        if self.s_stop is not None:
            d = self.s_stop - s
            v_ref = min(v_ref, 0.0 if d < 0.4 else math.sqrt(2 * 2.5 * max(0.0, d - 0.4)))
        # No forced stop at the route end: the evaluator ends the route on completion, and the
        # polyline is extended 40 m past the end so tracking continues (stopping short blocked completion).
        guard_hit = None
        if scan is not None:
            lead, cross = scan
            if lead is not None:
                gap, vl, lid = lead
                self.min_lead_gap = gap if self.min_lead_gap is None else min(self.min_lead_gap, gap)
                vl = max(0.0, vl)
                allow = min(math.sqrt(vl * vl + 2 * 4.0 * max(0.0, gap - 3.0)),
                            vl + max(0.0, gap - (3.0 + 1.0 * vl)) * 0.6 + 0.3)
                if allow < v_ref:
                    v_ref = allow
                    guard_hit = ('lead', lid, round(gap, 1))
            if cross is not None:
                stop_s, cid = cross
                allow = math.sqrt(2 * 4.5 * max(0.0, stop_s - s))
                if allow < v_ref:
                    v_ref = allow
                    guard_hit = ('crossing', cid, round(stop_s - s, 1))
        if pred is not None:
            v_ref = 0.0
            guard_hit = ('predicted_collision', pred[0], pred[1])
        if hold is not None and (not self.events or self.events[-1][1:3] != (hold[3] if len(hold) > 3 else 'lane_change_hold', hold[0])):
            self.events.append((round(sim_time, 2), hold[3] if len(hold) > 3 else 'lane_change_hold', hold[0], hold[1]))
        if side_hold is not None and (not self.events or self.events[-1][1:3] != ('side_clearance_hold', side_hold[0])):
            self.events.append((round(sim_time, 2), 'side_clearance_hold', side_hold[0], side_hold[1]))
        if guard_hit and (not self.events or self.events[-1][1:3] != guard_hit[:2]):
            self.events.append((round(sim_time, 2),) + guard_hit)
        # PI speed control.
        err = v_ref - v
        if v_ref < 0.05 and v < 0.6:
            throttle, brake = 0.0, 1.0
            self.integral = 0.0
        elif err < -0.3:
            throttle = 0.0
            brake = min(1.0, max(0.08, 0.32 * -err + (0.25 if v_ref < 0.1 else 0.0)))
            self.integral = max(0.0, self.integral - dt)
        else:
            self.integral = min(4.0, max(0.0, self.integral + err * dt))
            throttle = min(0.85, max(0.0, 0.16 + 0.022 * v_ref + 0.22 * err + 0.06 * self.integral))
            brake = 0.0
        return dict(throttle=float(throttle), steer=float(steer), brake=float(brake)), dict(v_ref=round(v_ref, 2), guard=guard_hit, hold=hold[0] if hold else None, side=side_hold[0] if side_hold else None)

    def report(self, traveled, speed_end):
        return dict(reverse=self.a['target_speed'] < 0, traveled_m=round(traveled, 1), end_speed=round(speed_end, 2), max_speed=round(self.v_max, 2),
                    min_lead_gap_m=None if self.min_lead_gap is None else round(self.min_lead_gap, 1),
                    guard_interventions=[list(e) for e in self.events[:8]])
