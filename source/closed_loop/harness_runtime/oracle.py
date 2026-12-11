"""Privileged (oracle) scene description for the LLM driver.

Everything here reads ground truth from the CARLA world: actor poses/velocities,
traffic-light states and timers, route geometry, lane topology. This is an
explicitly privileged-input experiment (Think2Drive-style information level),
not a sensor-only agent. Ego frame: fwd = metres ahead, left = metres to the left.
"""
import math

import numpy as np

from . import predict as P

KIND_BY_BASE = {'car': 'car', 'truck': 'truck', 'van': 'van', 'bus': 'bus', 'motorcycle': 'motorbike',
                'bicycle': 'bike'}


def wrap_deg(a):
    return (a + 180.0) % 360.0 - 180.0


class Route:
    """Dense route polyline (world x/y) with arc length and per-point map info."""

    def __init__(self, plan, carla_map):
        pts, opts, locs = [], [], []
        for tf, opt in plan:
            p = (tf.location.x, tf.location.y)
            if pts and math.hypot(p[0] - pts[-1][0], p[1] - pts[-1][1]) < 0.2:
                continue
            pts.append(p)
            opts.append(getattr(opt, 'name', str(opt)))
            locs.append(tf.location)
        self.n_route = len(pts)
        end = np.asarray(pts[-1], dtype=float)
        d = end - np.asarray(pts[-2], dtype=float)
        d /= max(np.hypot(*d), 1e-6)
        ext = [tuple(end + d * k) for k in range(2, 42, 2)]  # 40 m straight extension past the end
        self.xy = np.asarray(pts + ext, dtype=float)
        seg = np.diff(self.xy, axis=0)
        self.seg_len = np.maximum(np.hypot(seg[:, 0], seg[:, 1]), 1e-6)
        self.seg_dir = seg / self.seg_len[:, None]
        self.s = np.concatenate([[0.0], np.cumsum(self.seg_len)])
        self.length = float(self.s[self.n_route - 1])  # true route length (progress/remaining)
        self.ext_length = float(self.s[-1])
        self.opt = opts + ['ROUTE_END'] * len(ext)
        self.junction = np.zeros(len(self.xy), dtype=bool)
        self.lane_width = np.full(len(self.xy), 3.5)
        self.road_lane = []
        for i, loc in enumerate(locs):
            wp = carla_map.get_waypoint(loc, project_to_road=True)
            self.junction[i] = bool(wp.is_junction)
            self.lane_width[i] = float(wp.lane_width)
            self.road_lane.append((wp.road_id, wp.lane_id))
        self.lane_width[len(locs):] = self.lane_width[len(locs) - 1]
        self.idx = 0

    def _project(self, x, y, lo, hi):
        lo = max(0, lo)
        hi = min(len(self.seg_len), hi)
        a = self.xy[lo:hi]
        d = self.seg_dir[lo:hi]
        rel = np.array([x, y]) - a
        t = np.clip((rel * d).sum(1), 0, self.seg_len[lo:hi])
        foot = a + d * t[:, None]
        dist = np.hypot(*(np.array([x, y]) - foot).T)
        k = int(np.argmin(dist))
        i = lo + k
        dx, dy = x - foot[k][0], y - foot[k][1]
        # CARLA world is left-handed: right normal of direction (c,s) is (-s,c).
        right = -dx * self.seg_dir[i][1] + dy * self.seg_dir[i][0]
        return float(self.s[i] + t[k]), float(-right), i, float(dist[k])

    def locate(self, x, y):
        """Progress along route for the ego, searched near the previous index."""
        s, left, i, dist = self._project(x, y, self.idx - 15, self.idx + 120)
        if dist > 8.0:
            s, left, i, dist = self._project(x, y, 0, len(self.seg_len))
        self.idx = i
        return s, left

    def project(self, x, y, s_lo=None, s_hi=None):
        lo = 0 if s_lo is None else int(np.searchsorted(self.s, s_lo)) - 1
        hi = len(self.seg_len) if s_hi is None else int(np.searchsorted(self.s, s_hi)) + 1
        if hi - max(lo, 0) < 1:
            return None
        return self._project(x, y, lo, hi)

    def index_at(self, s):
        return int(min(len(self.seg_len) - 1, max(0, np.searchsorted(self.s, s) - 1)))

    def point_at(self, s, left=0.0):
        s = float(min(max(s, 0.0), self.ext_length))
        i = self.index_at(s)
        t = s - self.s[i]
        c, sn = self.seg_dir[i]
        x, y = self.xy[i] + self.seg_dir[i] * t
        # left offset = minus right normal
        return x - left * (-sn), y - left * c, math.degrees(math.atan2(sn, c))

    def heading_at(self, s):
        c, sn = self.seg_dir[self.index_at(s)]
        return math.degrees(math.atan2(sn, c))

    def curvature_ahead(self, s, distance):
        """Max |curvature| (1/m) of the route in [s, s+distance]."""
        lo, hi = self.index_at(s), self.index_at(s + distance)
        if hi - lo < 2:
            return 0.0
        h = np.unwrap(np.arctan2(self.seg_dir[lo:hi + 1, 1], self.seg_dir[lo:hi + 1, 0]))
        ds = np.maximum(self.seg_len[lo:hi + 1], 0.3)
        k = np.abs(np.diff(h)) / ds[1:]
        if len(k) >= 3:
            k = np.convolve(k, np.ones(3) / 3, mode='same')
        return float(k.max()) if len(k) else 0.0


class EgoFrame:
    def __init__(self, tf):
        self.x, self.y = tf.location.x, tf.location.y
        self.yaw = tf.rotation.yaw
        r = math.radians(self.yaw)
        self.c, self.s = math.cos(r), math.sin(r)

    def point(self, x, y):
        dx, dy = x - self.x, y - self.y
        fwd = dx * self.c + dy * self.s
        right = -dx * self.s + dy * self.c
        return fwd, -right

    def vec(self, vx, vy):
        fwd = vx * self.c + vy * self.s
        right = -vx * self.s + vy * self.c
        return fwd, -right


EMERGENCY_WORDS = ('ambulance', 'police', 'firetruck', 'fire_truck')


HIDDEN_DZ = 30.0  # scenario actors wait 200-500 m below ground before they are triggered (30 m: no false hits on hills)
DRIVE_OVER_PROPS = ('dirtdebris',)  # flat road debris (ControlLoss / construction markers): no obstacle, drive over


def is_emergency_vehicle(actor):
    t = actor.type_id
    return t.startswith('vehicle.') and (actor.attributes.get('special_type', '').lower() == 'emergency'
                                         or any(w in t for w in EMERGENCY_WORDS))


def actor_kind(actor):
    t = actor.type_id
    if t.startswith('walker.'):
        return 'walker'
    if t == 'static.prop.mesh':
        return 'parked_car(static, kerbside)'  # route-spawned parked vehicle (mesh); cannot move or open doors
    if t.startswith('static.prop'):
        name = t.split('.')[-1]
        if any(w in name for w in DRIVE_OVER_PROPS):
            return 'debris(flat, drive over):' + name
        return 'prop:' + name
    if t.startswith('vehicle.'):
        if is_emergency_vehicle(actor):
            model = next((w for w in EMERGENCY_WORDS if w in t), 'emergency')
            siren = False
            try:
                import carla
                siren = bool(int(actor.get_light_state()) & int(carla.VehicleLightState.Special1))
            except Exception:
                pass
            v = actor.get_velocity()
            if math.hypot(v.x, v.y) < 1.0:
                # parked / blocking (e.g. a police car at an accident scene): an obstacle, NOT something to yield to
                return 'stopped-%s%s' % (model, '(lights on, stationary obstacle)' if siren else '(stationary)')
            return 'EMERGENCY-%s%s' % (model, '(siren ON)' if siren else '')
        base = actor.attributes.get('base_type', '').lower()
        if base in KIND_BY_BASE:
            return KIND_BY_BASE[base]
        if actor.attributes.get('number_of_wheels') == '2':
            return 'bike'
        return 'car'
    return t


class SceneIndex:
    """Static things computed once per episode: lights/stop signs on the route, parked cars."""

    def __init__(self, world, carla_map, route, ego):
        import carla
        self.route = route
        self.lights = []  # (actor, s_stop)
        for tl in world.get_actors().filter('traffic.traffic_light'):
            best = None
            for wp in tl.get_stop_waypoints():
                loc = wp.transform.location
                pr = route.project(loc.x, loc.y)
                if pr and abs(pr[1]) < 2.0 and pr[3] < 2.5:
                    best = pr[0] if best is None else min(best, pr[0])
            if best is not None:
                self.lights.append((tl, best))
        self.stops = []  # (actor id, s_stop)
        for st in world.get_actors().filter('traffic.stop'):
            tv = st.trigger_volume
            loc = st.get_transform().transform(tv.location)
            pr = route.project(loc.x, loc.y)
            if pr and pr[3] < 4.0:
                self.stops.append((st.id, pr[0]))
        self.parked = []  # dicts with world center, yaw, extents
        labels = []
        for name in ('Car', 'Truck', 'Bus', 'Motorcycle', 'Bicycle', 'Vehicles'):
            if hasattr(carla.CityObjectLabel, name):
                labels.append(getattr(carla.CityObjectLabel, name))
        seen = set()
        for lab in labels:
            try:
                objs = world.get_environment_objects(lab)
            except RuntimeError:
                continue
            for o in objs:
                if o.id in seen:
                    continue
                seen.add(o.id)
                bb = o.bounding_box
                pr = route.project(bb.location.x, bb.location.y)
                if pr and pr[3] < 12.0:
                    self.parked.append(dict(id='p%d' % (o.id % 100000), x=bb.location.x, y=bb.location.y,
                                            yaw=bb.rotation.yaw, ex=bb.extent.x, ey=bb.extent.y))
        self.ego_extent = (ego.bounding_box.extent.x, ego.bounding_box.extent.y)
        # scenario flow tracking (cars of a flow appear at a fixed source point and keep constant speed)
        self.flow_seen = {}
        self.flow_spawns = []
        self.obs_first = self.obs_prev = self.obs_last = None

    def begin_obs(self, t):
        if self.obs_first is None:
            self.obs_first = t
        self.obs_prev, self.obs_last = self.obs_last, t

    def note_flow_car(self, aid, x, y, vx, vy, t, dist, view_radius):
        if aid in self.flow_seen:
            return
        self.flow_seen[aid] = t
        if self.obs_prev is None or dist > view_radius - 15.0 or math.hypot(vx, vy) < 1.0:
            return  # present from the start, or drove into view from outside: not a spawn
        self.flow_spawns.append(dict(x=x, y=y, vx=vx, vy=vy, t=t, dt=t - self.obs_prev))

    def flow_sources(self, route, s_ego, frame, ex, ey, half_lane, t_now):
        """Points where scenario flow cars have been seen appearing out of nowhere (their spawn source),
        clustered by direction and line. The listed point is the most upstream first sighting (the source is at
        or slightly upstream of it)."""
        clusters = []
        for sp in self.flow_spawns:
            h = math.atan2(sp['vy'], sp['vx'])
            for c in clusters:
                if abs(wrap_deg(math.degrees(h - c['h']))) < 20.0:
                    ux, uy = math.cos(c['h']), math.sin(c['h'])
                    lat = -(sp['x'] - c['x']) * uy + (sp['y'] - c['y']) * ux
                    if abs(lat) < 3.0:
                        c['items'].append(sp)
                        if (sp['x'] - c['x']) * ux + (sp['y'] - c['y']) * uy < 0:
                            c['x'], c['y'] = sp['x'], sp['y']
                        break
            else:
                clusters.append(dict(h=h, x=sp['x'], y=sp['y'], items=[sp]))
        out = []
        for c in clusters:
            items = c['items']
            if len(items) < 2:
                continue  # a single appearance may be a scenario actor being raised into place, not a flow
            v = float(np.mean([math.hypot(i['vx'], i['vy']) for i in items]))
            ts = sorted(i['t'] for i in items)
            iv = [b - a for a, b in zip(ts, ts[1:])]
            vx, vy = v * math.cos(c['h']), v * math.sin(c['h'])
            f, l = frame.point(c['x'], c['y'])
            if math.hypot(f, l) > 160.0:
                continue
            cf = _conflict(route, s_ego, half_lane, c['x'], c['y'], vx, vy, 1.0, 0.0, ey, horizon=10.0, ahead=60.0)
            out.append(dict(fwd=round(f - ex, 1), left=round(l, 1), speed=round(v, 1), spawns=len(items),
                            mean_interval_s=round(float(np.mean(iv)), 1) if iv else None,
                            last_seen_spawn_s_ago=round(t_now - ts[-1], 1),
                            reaches_route_ahead_m=None if not cf else round(cf['at_route_ahead_m'] - ex, 1),
                            reaches_in_s=None if not cf else cf['t_enter']))
        return out

    def summary(self):
        return dict(route_length_m=round(self.route.length, 1), lights_on_route=len(self.lights),
                    stop_signs_on_route=len(self.stops), parked_static_cars_near_route=len(self.parked))


def _conflict(route, s_ego, half_lane, px, py, vx, vy, half_w, yaw_rate_dps=0.0, ego_half=1.05, horizon=6.0, ahead=60.0):
    """When does this actor enter/leave the ego route corridor? Union of constant-velocity and
    constant-turn-rate (CTRV) predictions, so actors curving through a junction are not missed."""
    ts = np.arange(0.0, horizon + 1e-6, 0.25)
    paths = [np.stack([px + vx * ts, py + vy * ts], 1)]
    if abs(yaw_rate_dps) > 2.0:
        xs, ys, _ = P.ctrv(px, py, math.atan2(vy, vx), math.hypot(vx, vy), math.radians(yaw_rate_dps), ts)
        paths.append(np.stack([xs, ys], 1))
    best = None
    for path in paths:
        c = _conflict_path(route, s_ego, max(half_lane, ego_half + 0.3), path, ts, half_w, ahead)
        if c is None:
            continue
        if best is None:
            best = c
        else:
            best = dict(t_enter=min(best['t_enter'], c['t_enter']),
                        t_exit=None if best['t_exit'] is None or c['t_exit'] is None else max(best['t_exit'], c['t_exit']),
                        at_route_ahead_m=min(best['at_route_ahead_m'], c['at_route_ahead_m']))
    return best


def _conflict_path(route, s_ego, half_corr, Ppath, ts, half_w, ahead):
    lo = route.index_at(max(0.0, s_ego - 2.0))
    hi = route.index_at(s_ego + ahead) + 1
    if hi - lo < 1:
        return None
    a = route.xy[lo:hi]
    d = route.seg_dir[lo:hi]
    L = route.seg_len[lo:hi]
    P_ = Ppath  # (T,2)
    rel = P_[:, None, :] - a[None, :, :]  # (T,S,2)
    t = np.clip((rel * d[None]).sum(2), 0, L[None])
    foot = a[None] + d[None] * t[..., None]
    dist = np.hypot(*(P_[:, None, :] - foot).transpose(2, 0, 1))
    k = dist.argmin(1)
    dmin = dist[np.arange(len(ts)), k]
    inside = dmin < (half_corr + half_w + 0.3)
    if not inside.any():
        return None
    i_in = int(np.argmax(inside))
    out_after = np.where(~inside[i_in:])[0]
    t_out = float(ts[i_in + out_after[0]]) if len(out_after) else None
    seg = lo + int(k[i_in])
    s_c = float(route.s[seg] + t[i_in, k[i_in]])
    return dict(t_enter=float(ts[i_in]), t_exit=t_out, at_route_ahead_m=round(s_c - s_ego, 1))


GO_DT = 0.2
GO_TGO = 6.0  # seconds simulated after the start of the go
GO_WAITS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0)


def _ego_accel(v):
    """Measured executor acceleration at full demand: ~4 m/s^2 up to ~12 m/s, falling off above."""
    return 4.0 if v < 12.0 else max(2.0, 4.0 - 0.25 * (v - 12.0))


def _mover_track(m, ts):
    """Constant velocity, or constant turn rate (capped at a 90 deg heading change) for clearly turning vehicles."""
    spd = math.hypot(m['vx'], m['vy'])
    h0 = math.atan2(m['vy'], m['vx']) if spd > 0.2 else math.radians(m['yaw'])
    w = 0.0 if m['walker'] else math.radians(m['yaw_rate_dps'])
    if abs(w) < math.radians(4.0):
        return m['x'] + spd * math.cos(h0) * ts, m['y'] + spd * math.sin(h0) * ts, np.full(len(ts), h0)
    w = max(-P.MAX_YAW_RATE, min(P.MAX_YAW_RATE, w))
    t_cap = (math.pi / 2) / abs(w)
    tc = np.minimum(ts, t_cap)
    hs = h0 + w * tc
    xs = m['x'] + spd / w * (np.sin(hs) - math.sin(h0))
    ys = m['y'] - spd / w * (np.cos(hs) - math.cos(h0))
    extra = np.maximum(0.0, ts - t_cap)
    return xs + spd * np.cos(hs) * extra, ys + spd * np.sin(hs) * extra, hs


def _ego_profile(route, s0, v0, v_target, wait, horizon, lead):
    """Along-route positions on the GO_DT grid: hold still for `wait` s (if waiting), then full acceleration toward
    v_target, capped by route curvature (lat. accel 3 m/s^2, like the executor) and by following the lead."""
    n = int(round(horizon / GO_DT)) + 1
    ss, vs = np.zeros(n), np.zeros(n)
    s, v = s0, (0.0 if wait > 0 else v0)
    lag = 0.2 if v < 0.5 else 0.0
    for i in range(n):
        t = i * GO_DT
        ss[i], vs[i] = s, v
        if t < wait - 1e-6:
            continue
        cap = v_target
        k = route.curvature_ahead(s, max(10.0, 2.5 * v))
        if k > 1e-3:
            cap = min(cap, math.sqrt(3.0 / k))
        if lead is not None:
            gap = lead[0] + lead[1] * t - (s - s0)
            vl = max(0.0, lead[1])
            cap = min(cap, math.sqrt(vl * vl + 8.0 * max(0.0, gap - 3.0)), vl + max(0.0, gap - (3.0 + vl)) * 0.6 + 0.3)
        if lag > 0 and t < wait + lag - 1e-6:
            continue
        v_new = min(cap, v + _ego_accel(v) * GO_DT) if v < cap else max(cap, v - 4.0 * GO_DT)
        s += 0.5 * (v + v_new) * GO_DT
        v = max(0.0, v_new)
    return ss, vs


def _side(fx, fy, yaw, x, y):
    """Where (x, y) lies relative to a pose, in the same ego-frame convention as EgoFrame.point."""
    c, sn = math.cos(yaw), math.sin(yaw)
    dx, dy = x - fx, y - fy
    f = dx * c + dy * sn
    left = -(-dx * sn + dy * c)
    a = math.degrees(math.atan2(left, f))
    if abs(a) < 30:
        return 'ahead'
    if abs(a) > 150:
        return 'behind'
    if abs(a) < 70:
        return 'front-left' if a > 0 else 'front-right'
    if abs(a) < 110:
        return 'left' if a > 0 else 'right'
    return 'rear-left' if a > 0 else 'rear-right'


def go_check(route, s_ego, off_now, frame, speed, ex, ey, movers, lead_o, v_limit, red_ahead):
    """Hypothetical 'go' plans checked against predicted movers (footprints, like the predictive guard).
    Informational only: nothing here constrains the executor."""
    if red_ahead is not None:
        return dict(skipped='red/yellow light %.1f m ahead' % red_ahead)
    v0 = max(0.0, speed)
    lead_id, lead = None, None
    if lead_o is not None and lead_o['route'].get('gap_m') is not None:
        lead_id = lead_o['id']
        r = lead_o['route']
        v_al = lead_o['speed'] if r['direction'] == 'same' else 0.0
        lead = (float(r['gap_m']), float(v_al))
    v_lim = min(20.0, max(4.0, v_limit))
    # traffic we would be merging with: vehicles moving along the route direction ~25 m ahead, faster than the limit
    h_exit = math.radians(route.heading_at(s_ego + 25.0))
    flow_v = 0.0
    for m in movers:
        if m['walker']:
            continue
        spd = math.hypot(m['vx'], m['vy'])
        if spd > v_lim + 1.0 and abs(wrap_deg(math.degrees(math.atan2(m['vy'], m['vx']) - h_exit))) < 30.0 \
                and math.hypot(m['x'] - frame.x, m['y'] - frame.y) < 70.0:
            flow_v = max(flow_v, spd)
    targets = [(round(v_lim, 1), 'limit')]
    if flow_v > 0:
        targets.append((round(min(20.0, flow_v), 1), 'flow speed'))
    if v0 >= 1.5 and all(abs(v0 - v) > 1.5 for v, _ in targets):
        targets.insert(0, (round(v0, 1), 'keep current speed'))
    waits = GO_WAITS if v0 < 1.5 else (0.0,)
    t_max = max(waits) + GO_TGO
    ts = np.arange(0.0, t_max + 1e-6, GO_DT)
    yaw = math.radians(frame.yaw)
    # movers to check: skip the followed lead and ordinary followers behind us in our own lane
    tracks = []
    for m in movers:
        if m['id'] == lead_id:
            continue
        f, l = frame.point(m['x'], m['y'])
        same = abs(wrap_deg(math.degrees(math.atan2(m['vy'], m['vx'])) - frame.yaw)) < 30.0
        if same and f < -ex and abs(l) < 1.8:
            continue
        if math.hypot(f, l) > 30.0 + math.hypot(m['vx'], m['vy']) * t_max + v_lim * GO_TGO:
            continue
        xs, ys, hs = _mover_track(m, ts)
        tracks.append((m['id'], P.circles(xs, ys, hs, m['ex'], m['ey']), xs, ys, m.get('scenario', False)))
    blend = max(8.0, 2.2 * v0)
    head_err = math.radians(wrap_deg(frame.yaw - route.heading_at(s_ego)))
    rows = []
    for v_t, label in targets:
        res = []
        for w in waits:
            horizon = w + GO_TGO
            ss, _ = _ego_profile(route, s_ego, v0, v_t, w, horizon, lead)
            bl = np.array([smoothstep_((sv - s_ego) / blend) for sv in ss])
            pts = [route.point_at(sv, off_now * (1.0 - b)) for sv, b in zip(ss, bl)]
            exs = np.array([q[0] for q in pts]); eys = np.array([q[1] for q in pts])
            # start from the true pose: the position error and heading error fade out over the blend length
            exs = exs + (frame.x - exs[0]) * (1.0 - bl); eys = eys + (frame.y - eys[0]) * (1.0 - bl)
            ehs = np.radians([q[2] for q in pts]) + head_err * (1.0 - bl)
            ec = P.circles(exs, eys, ehs, ex, ey)
            n = len(ss)
            j0 = int(round(w / GO_DT))  # judge the go from its start; passes while still waiting are the PASSES lines' job
            hit, tight = None, None
            for mid, (mc, mr), mxs, mys, scen in tracks:
                cl = P.clearance(ec[0], ec[1], mc[:n], mr)
                cl[:j0] = 99.0
                k = int(np.argmin(cl))
                if cl[k] > 50.0:
                    continue
                bad = np.where(cl < 0.0)[0]
                if len(bad):
                    j = int(bad[0])
                    if hit is None or j < hit[1]:
                        hit = (mid, j, _side(exs[j], eys[j], ehs[j], mxs[j], mys[j]), float(cl[k]), scen)
                elif tight is None or cl[k] < tight[1]:
                    tight = (mid, float(cl[k]))
            if hit is not None:
                res.append(dict(wait=w, hit=hit[0], t=round(hit[1] * GO_DT, 1), side=hit[2],
                                overlap=round(-hit[3], 1), scenario=hit[4]))
            else:
                res.append(dict(wait=w, clear=True, tight=None if tight is None else tight[0],
                                gap=None if tight is None else round(tight[1] + 0.5, 1)))
        rows.append(dict(v=v_t, label=label, results=res))
    return dict(rows=rows, moving=v0 >= 1.5)


def smoothstep_(x):
    x = min(1.0, max(0.0, x))
    return x * x * (3 - 2 * x)


def _lane_gaps(objects, ego_info, off_left, half_lane, speed, ex):
    """Nearest object ahead/behind in the ego's current lane and each adjacent driving lane."""
    w = 2.0 * half_lane
    own = round(off_left / w) * w  # centre of the lane the ego is in, relative to route centre
    out = {}
    for side, sign in (('current', 0), ('left', 1), ('right', -1)):
        if side != 'current' and ego_info['lane'][side] == 'none':
            out[side] = dict(lane='none')
            continue
        centre = own + sign * w
        best_a = best_b = None
        for o in objects:
            if o['kind'] == 'walker':
                continue
            r = o.get('route')
            if r and r['where'] != 'behind_route_start':
                lat, ahead, va = r['lateral_from_route_center_left_m'], r['route_ahead_m'], o.get('_v_along')
            else:
                lat, ahead, va = o['left'] + off_left, o['fwd'], o['vel_fwd']
            if va is None:
                va = o['vel_fwd']
            if abs(lat - centre) > 0.6 * w:
                continue
            half_len = o['size'][0] / 2
            if ahead > 0:
                gap = ahead - ex - half_len
                if best_a is None or gap < best_a['gap_m']:
                    best_a = dict(id=o['id'], kind=o['kind'], gap_m=round(gap, 1), v=round(va, 1), dv=round(va - speed, 1))
            else:
                gap = -ahead - ex - half_len
                if best_b is None or gap < best_b['gap_m']:
                    closing = va - speed
                    best_b = dict(id=o['id'], kind=o['kind'], gap_m=round(gap, 1), v=round(va, 1),
                                  closing_mps=round(closing, 1),
                                  ttc_s=round(max(gap, 0.0) / closing, 1) if closing > 0.1 else None)
        out[side] = dict(lane=ego_info['lane'][side] if side != 'current' else 'ego_lane', ahead=best_a, behind=best_b)
    return out


def observe(world, carla_map, ego, route, index, sim_time, last_control=None, radius=75.0, time_limit=None):
    import carla
    tf = ego.get_transform()
    frame = EgoFrame(tf)
    v = ego.get_velocity()
    speed = v.x * frame.c + v.y * frame.s
    acc = ego.get_acceleration()
    accel = acc.x * frame.c + acc.y * frame.s
    yaw_rate = ego.get_angular_velocity().z
    s_ego, off_left = route.locate(frame.x, frame.y)
    index.begin_obs(sim_time)
    half_lane = float(route.lane_width[route.index_at(s_ego)]) / 2.0
    route_heading = route.heading_at(s_ego)
    ex, ey = index.ego_extent

    wp = carla_map.get_waypoint(tf.location, project_to_road=True)

    def side(lane):
        if lane is None or lane.lane_type != carla.LaneType.Driving:
            return 'none'
        same = (lane.lane_id > 0) == (wp.lane_id > 0)
        return 'same_direction' if same else 'opposite_direction'

    lc = str(wp.lane_change).split('.')[-1]
    ego_info = dict(speed_mps=round(speed, 2), accel_mps2=round(accel, 2), yaw_rate_dps=round(yaw_rate, 1),
                    speed_limit_mps=round(ego.get_speed_limit() / 3.6, 1),
                    length_m=round(2 * ex, 2), width_m=round(2 * ey, 2),
                    offset_from_route_center_left_m=round(off_left, 2),
                    heading_error_deg=round(wrap_deg(tf.rotation.yaw - route_heading), 1),
                    lane=dict(road=wp.road_id, lane=wp.lane_id, width_m=round(wp.lane_width, 2),
                              in_junction=bool(wp.is_junction), left=side(wp.get_left_lane()),
                              right=side(wp.get_right_lane()), lane_change_allowed=lc))
    if last_control is not None:
        ego_info['last_control'] = {k: round(float(last_control[k]), 2) for k in ('throttle', 'brake', 'steer')}

    # Route preview and next maneuver.
    preview = []
    for d in (5, 10, 15, 20, 30, 40, 55):  # metres ahead of the FRONT BUMPER along the route
        if s_ego + ex + d > route.length:
            break
        x, y, _ = route.point_at(s_ego + ex + d)
        f, l = frame.point(x, y)
        i = route.index_at(s_ego + ex + d)
        preview.append([d, round(f - ex, 1), round(l, 1), route.opt[i], bool(route.junction[i])])
    maneuver = None
    i0 = route.index_at(s_ego)
    for i in range(i0, len(route.opt)):
        if route.s[i] - s_ego > 120:
            break
        if route.opt[i] not in ('LANEFOLLOW', 'VOID'):
            maneuver = dict(command=route.opt[i], in_m=round(max(0.0, route.s[i] - s_ego - ex), 1))
            break
    junction_in = None
    junction_in_centre = None  # JSON only (rule-baseline compatibility), never rendered for the model
    for i in range(i0, len(route.opt)):
        if route.s[i] - s_ego > 120:
            break
        if route.junction[i]:
            junction_in = round(max(0.0, route.s[i] - s_ego - ex), 1)
            junction_in_centre = round(max(0.0, route.s[i] - s_ego), 1)
            break

    lights = []
    for tl, s_stop in index.lights:
        d = s_stop - s_ego - ex
        if -3.0 < d < 90.0:
            st = str(tl.get_state()).split('.')[-1]
            dur = {'Red': tl.get_red_time(), 'Green': tl.get_green_time(), 'Yellow': tl.get_yellow_time()}.get(st)
            item = dict(state=st, stop_line_ahead_m=round(d, 1), elapsed_in_state_s=round(tl.get_elapsed_time(), 1))
            if dur:
                item['state_duration_s'] = round(dur, 1)
            lights.append(item)
    lights.sort(key=lambda z: z['stop_line_ahead_m'])
    # Stop point = projected trigger-volume centre. The evaluator counts a stop only if the ego CENTRE is within
    # 4 m of it while speed < 0.1 m/s, i.e. front bumper about 1.5 m before to ~2 m past the point is safe.
    stops = sorted((dict(stop_sign_line_ahead_m=round(s_stop - s_ego - ex, 1)) for _, s_stop in index.stops
                    if -4.0 < s_stop - s_ego - ex < 60.0), key=lambda z: z['stop_sign_line_ahead_m'])

    objects = []
    pos_ego = np.array([frame.x, frame.y])

    ego_fp = P.circles(np.full(17, frame.x), np.full(17, frame.y), np.full(17, math.radians(frame.yaw)), ex, ey)
    hold_ts = np.arange(0.0, 4.01, 0.25)

    def add(oid, kind, x, y, yaw, vx, vy, lx, wy, yaw_rate=0.0):
        f, l = frame.point(x, y)
        vf, vl = frame.vec(vx, vy)
        spd = math.hypot(vx, vy)
        pr = route.project(x, y, s_ego - 45.0, s_ego + 90.0)
        rel = None
        v_along = None
        if pr is not None:
            s_a, lat_a, _, dist = pr
            rr = math.radians(route.heading_at(s_a))
            v_along = vx * math.cos(rr) + vy * math.sin(rr)
            rh = wrap_deg(yaw - route.heading_at(s_a))
            in_lane = abs(lat_a) < half_lane + wy - 0.15 and dist < 6.0
            direction = 'same' if abs(rh) < 40 else ('opposite' if abs(rh) > 140 else 'crossing')
            ahead = s_a - s_ego
            if s_a < 0.05 and f < 0:
                where = 'behind_route_start'
            elif in_lane and ahead > 0:
                where = 'in_route_lane_ahead'
            elif in_lane:
                where = 'in_route_lane_behind'
            elif dist < half_lane + 3.7 + wy:
                where = 'adjacent_left' if lat_a > 0 else 'adjacent_right'
            else:
                where = 'off_route'
            if kind.startswith('debris'):
                where, in_lane = 'debris_drive_over', False
            rel = dict(where=where, direction=direction, route_ahead_m=round(ahead, 1),
                       lateral_from_route_center_left_m=round(lat_a, 1))
            if in_lane and ahead > 0:
                rel['gap_m'] = round(ahead - ex - lx, 1)
        o = dict(id=oid, kind=kind, fwd=round(f, 1), left=round(l, 1), dist=round(math.hypot(f, l), 1),
                 heading_rel_deg=round(wrap_deg(yaw - frame.yaw)), speed=round(spd, 1),
                 vel_fwd=round(vf, 1), vel_left=round(vl, 1), size=[round(2 * lx, 1), round(2 * wy, 1)])
        if spd > 0.4 and not kind.startswith(('prop', 'debris', 'parked')):
            o['_m'] = dict(id=oid, x=x, y=y, vx=vx, vy=vy, yaw=yaw, yaw_rate_dps=yaw_rate, ex=lx, ey=wy,
                           walker=(kind == 'walker'), scenario=kind.endswith('[scenario]'))
        if rel:
            o['route'] = rel
            o['_v_along'] = v_along
        approaching = True
        if rel and rel['direction'] == 'same':
            # same-direction traffic only "crosses" if it is ahead and drifting toward the route corridor
            rh = math.radians(route.heading_at(max(0.0, rel['route_ahead_m'] + s_ego)))
            v_left = -(-vx * math.sin(rh) + vy * math.cos(rh))
            approaching = rel['route_ahead_m'] > ex and v_left * (-1 if rel['lateral_from_route_center_left_m'] > 0 else 1) > 0.5
        if spd > 0.4 and o['dist'] < 45.0 and not kind.startswith('prop'):
            xs, ys, hs = P.mover_path(dict(x=x, y=y, vx=vx, vy=vy, yaw=yaw, yaw_rate_dps=yaw_rate,
                                           walker=(kind == 'walker')), hold_ts)
            cl = P.clearance(ego_fp[0], ego_fp[1], *P.circles(xs, ys, hs, lx, wy))
            k = int(cl.argmin())
            if cl[k] < 2.5:  # report close passes only; +0.5 converts the circle model to an approximate edge gap
                o['pass_if_hold'] = dict(gap_m=round(float(cl[k]) + 0.5, 1), t=round(float(hold_ts[k]), 2))
        if spd > 0.4 and approaching:
            c = _conflict(route, s_ego, half_lane, x, y, vx, vy, wy, yaw_rate, ey)
            same_dir_behind = rel and rel['direction'] == 'same' and (rel['where'] in ('in_route_lane_behind', 'behind_route_start') or f < 0)
            if c and c['at_route_ahead_m'] > -1.0 and not same_dir_behind and not (
                    rel and rel['where'] == 'in_route_lane_ahead' and rel['direction'] == 'same'):
                o['conflict'] = c
        objects.append(o)

    for a in world.get_actors():
        t = a.type_id
        if a.id == ego.id or not (t.startswith('vehicle.') or t.startswith('walker.') or t.startswith('static.prop')):
            continue
        atf = a.get_transform()
        if abs(atf.location.z - tf.location.z) > HIDDEN_DZ:
            continue  # parked underground until its scenario triggers (or on another level): not on our road
        av = a.get_velocity()
        lim = radius if not t.startswith('static') else 45.0
        if t.startswith('walker.'):
            lim = 50.0
        elif t.startswith('vehicle.'):
            lim = max(lim, min(130.0, 6.0 * math.hypot(av.x, av.y) + 10.0))  # fast flows: whole 6 s conflict horizon
        if math.hypot(atf.location.x - frame.x, atf.location.y - frame.y) > lim:
            continue
        bex, bey = P.actor_extents(a)
        kind = actor_kind(a)
        if t.startswith('vehicle.') and math.hypot(av.x, av.y) < 0.2 and kind in ('car', 'van', 'truck'):
            awp = carla_map.get_waypoint(atf.location, project_to_road=False, lane_type=carla.LaneType.Any)
            if awp is not None and awp.lane_type != carla.LaneType.Driving:
                kind += '(parked at roadside: a door may open ~1 m into the road)'
        scripted = t.startswith('vehicle.') and a.attributes.get('role_name', '') == 'scenario'
        if scripted:
            if math.hypot(av.x, av.y) > 1.0:
                kind += '[scenario]'  # scripted scenario actor: flow cars keep constant speed and do NOT brake for you
            index.note_flow_car(a.id, atf.location.x, atf.location.y, av.x, av.y, sim_time,
                                math.hypot(atf.location.x - frame.x, atf.location.y - frame.y), lim)
        add(('v' if t.startswith('vehicle') else 'w' if t.startswith('walker') else 's') + str(a.id), kind,
            atf.location.x, atf.location.y, atf.rotation.yaw, av.x, av.y, bex, bey,
            a.get_angular_velocity().z)
    for p in index.parked:
        if math.hypot(p['x'] - frame.x, p['y'] - frame.y) < 45.0:
            add(p['id'], 'parked_static_car', p['x'], p['y'], p['yaw'], 0.0, 0.0, p['ex'], p['ey'])

    def priority(o):
        r = o.get('route', {})
        if 'pass_if_hold' in o and o['pass_if_hold']['gap_m'] < 1.0:
            return (0, o['pass_if_hold']['t'] - 10.0)  # close passes first
        if 'conflict' in o:
            return (0, o['conflict']['t_enter'])
        if r.get('where') == 'in_route_lane_ahead':
            return (1, r['route_ahead_m'])
        if r.get('where', '').startswith('adjacent'):
            return (2, o['dist'])
        if r.get('where') == 'in_route_lane_behind':
            return (3, o['dist'])
        return (4, o['dist'])

    objects.sort(key=priority)
    lanes = _lane_gaps(objects, ego_info, off_left, half_lane, speed, ex)
    movers = [o.pop('_m') for o in objects if '_m' in o]
    lead_o = next((o for o in objects if o.get('route', {}).get('where') == 'in_route_lane_ahead'
                   and (o['route'].get('gap_m') or -1.0) > 0.0
                   and (o['route']['direction'] == 'same' or o['speed'] < 0.5)), None)
    red_ahead = next((t['stop_line_ahead_m'] for t in lights if t['state'] in ('Red', 'Yellow')
                      and -1.0 < t['stop_line_ahead_m'] < 40.0), None)
    go = None
    try:
        go = go_check(route, s_ego, off_left, frame, speed, ex, ey, movers, lead_o,
                      ego_info['speed_limit_mps'], red_ahead)
    except Exception as exc:  # an analysis aid must never break the observation
        go = dict(error=repr(exc)[:200])
    try:
        flows = index.flow_sources(route, s_ego, frame, ex, ey, half_lane, sim_time)
    except Exception:
        flows = []
    for o in objects:
        o.pop('_m', None)
    emergency = []
    for o in objects:
        if o['kind'].startswith('EMERGENCY') and o['dist'] < 90:
            r = o.get('route') or {}
            item = dict(id=o['id'], kind=o['kind'], fwd=o['fwd'], left=o['left'], speed=o['speed'],
                        where=r.get('where'), closing_mps=None if o.get('_v_along') is None else round(o['_v_along'] - speed, 1))
            emergency.append(item)
    for o in objects:
        o.pop('_v_along', None)
        # Unified reference: every longitudinal distance shown to the driver is measured from the FRONT BUMPER.
        o['fwd'] = round(o['fwd'] - ex, 1)
        if 'route' in o:
            o['route']['route_ahead_m'] = round(o['route']['route_ahead_m'] - ex, 1)
        if 'conflict' in o:
            o['conflict']['at_route_ahead_m'] = round(o['conflict']['at_route_ahead_m'] - ex, 1)
    for e in emergency:
        e['fwd'] = round(e['fwd'] - ex, 1)
    lead = next((o for o in objects if o.get('route', {}).get('where') == 'in_route_lane_ahead'
                 and o['route']['route_ahead_m'] > 0), None)
    return dict(sim_time=round(sim_time, 2), ego=ego_info,
                route=dict(progress_m=round(s_ego, 1), length_m=round(route.length, 1),
                           remaining_m=round(route.length - s_ego, 1), next_maneuver=maneuver,
                           next_junction_in_m=junction_in, _junction_in_centre_m=junction_in_centre, preview=preview),
                traffic_lights=lights[:2], stop_signs=stops[:2], lanes=lanes, emergency=emergency, go_check=go,
                flow_sources=flows,
                time_budget=None if time_limit is None else dict(
                    left_s=round(max(0.0, time_limit - sim_time), 1),
                    need_mps=round((route.length - s_ego) / max(1.0, time_limit - sim_time), 1)),
                lead=(dict(id=lead['id'], gap_m=lead['route'].get('gap_m'), speed=lead['speed']) if lead else None),
                objects=objects[:22], objects_total=len(objects))


def render_go(go):
    if not go:
        return []
    if go.get('error'):
        return ['GO-CHECK unavailable (%s)' % go['error']]
    if go.get('skipped'):
        return ['GO-CHECK skipped: %s' % go['skipped']]
    rows = go['rows']
    if all(all(r.get('clear') and (r.get('gap') is None or r['gap'] >= 2.0) for r in row['results']) for row in rows):
        return ['GO-CHECK clear: accelerating along the route now, no moving actor comes within 2 m of you in %.0f s'
                % GO_TGO]
    head = ('GO-CHECK (what-if, not a guard: full acceleration ~4 m/s^2 to V along the route%s; predicted footprints '
            'vs every mover at constant speed/turn; flows never brake for you; lights/stop signs ignored):' % (
                '' if go.get('moving') else ', starting after waiting W s'))
    out = [head]
    for row in rows:
        parts = []
        first_clear = None
        for r in row['results']:
            tag = 'now' if r['wait'] == 0 else 'W=%g' % r['wait']
            if r.get('clear'):
                if first_clear is None:
                    first_clear = r['wait']
                parts.append('%s clear%s' % (tag, '' if r['gap'] is None else ' (min %.1f m %s)' % (r['gap'], r['tight'])))
            else:
                parts.append('%s HIT %s%s at %.1fs from %s (overlap %.1f m)' % (
                    tag, r['hit'], '[scenario]' if r.get('scenario') else '', r['t'], r['side'], r['overlap']))
        summ = ''
        if not go.get('moving'):
            summ = ' => first clear start: %s' % ('none within 4 s' if first_clear is None else
                                                  ('now' if first_clear == 0 else 'after %g s' % first_clear))
        out.append(' V=%.1f m/s (%s): %s%s' % (row['v'], row['label'], ' | '.join(parts), summ))
    return out


def render(obs, seq, extra=None):
    """Compact text for the model (~1-2k tokens)."""
    e = obs['ego']
    r = obs['route']
    lines = []
    tb = obs.get('time_budget')
    lines.append('OBS seq=%d sim=%.2fs | route %.1f/%.1f m (%.0f%%), remaining %.1f m%s' % (
        seq, obs['sim_time'], r['progress_m'], r['length_m'], 100 * r['progress_m'] / max(r['length_m'], 1),
        r['remaining_m'], '' if not tb else ' | TIME the run is cut in %.0f sim s: finishing needs avg %.1f m/s%s' % (
            tb['left_s'], tb['need_mps'], ' (NOT reachable: every second of waiting now costs route completion)'
            if tb['need_mps'] > 20.0 else '')))
    ln = e['lane']
    lines.append('EGO v=%.2f m/s a=%.2f yaw_rate=%.1f deg/s limit=%.1f m/s | offset_left=%.2f m heading_err=%.1f deg | '
                 'lane w=%.1f junction=%s left=%s right=%s change=%s' % (
                     e['speed_mps'], e['accel_mps2'], e['yaw_rate_dps'], e['speed_limit_mps'],
                     e['offset_from_route_center_left_m'], e['heading_error_deg'], ln['width_m'],
                     'yes' if ln['in_junction'] else 'no', ln['left'], ln['right'], ln['lane_change_allowed']))
    m = r['next_maneuver']
    lines.append('NEXT maneuver=%s junction_in=%s m | preview [ahead_of_bumper_m: fwd,left cmd J]: %s' % (
        ('%s in %.1f m' % (m['command'], m['in_m'])) if m else 'none',
        r['next_junction_in_m'] if r['next_junction_in_m'] is not None else 'none',
        ' '.join('%d:%.1f,%.1f%s%s' % (p[0], p[1], p[2], '' if p[3] == 'LANEFOLLOW' else ' ' + p[3],
                                       ' J' if p[4] else '') for p in r['preview'])))
    if obs['traffic_lights']:
        lines.append('LIGHTS ' + '; '.join('%s stop_line=%.1f m (in state %.1f/%s s)' % (
            t['state'], t['stop_line_ahead_m'], t['elapsed_in_state_s'], t.get('state_duration_s', '?'))
            for t in obs['traffic_lights']))
    else:
        lines.append('LIGHTS none on route within 90 m')
    for k, st in enumerate(obs['stop_signs']):
        d = st['stop_sign_line_ahead_m']
        lines.append('STOP SIGN%s stop point %.1f m ahead of your front bumper. It only counts if you are fully stopped '
                     '(<0.1 m/s) with your front bumper between ~1.5 m before and ~2 m past this point -> use --stop-at %.1f, '
                     'hold until v<0.1, then go%s' % (
                         ' (next)' if k == 0 else ' (after that)', d, max(0.0, d), '' if d > -2.5 else ' (passed)'))
    if obs['lead']:
        lines.append('LEAD %s gap=%s m speed=%.1f' % (obs['lead']['id'], obs['lead']['gap_m'], obs['lead']['speed']))
    for e in obs.get('emergency') or []:
        lines.append('EMERGENCY %s %s at (%.1f,%.1f) v=%.1f %s closing=%s m/s -> it has priority. Behind you in your '
                     'lane: move to a free adjacent lane so it can pass (it must end up in front of you). Crossing or '
                     'approaching a junction: stay out of its path even on green (it may run the light)' % (
                         e['id'], e['kind'], e['fwd'], e['left'], e['speed'], e['where'], e['closing_mps']))

    def lane_txt(name, d):
        if d.get('lane') == 'none':
            return '%s=none' % name
        parts = []
        a, b = d.get('ahead'), d.get('behind')
        parts.append('ahead ' + ('%s gap %.1f m v=%.1f (dv %+.1f)' % (a['id'], a['gap_m'], a['v'], a['dv']) if a else 'clear'))
        parts.append('behind ' + ('%s gap %.1f m v=%.1f closing %+.1f%s' % (
            b['id'], b['gap_m'], b['v'], b['closing_mps'], (' TTC %.1fs' % b['ttc_s']) if b['ttc_s'] else '') if b else 'clear'))
        return '%s(%s): %s' % (name, d['lane'], ', '.join(parts))
    ln_ = obs.get('lanes') or {}
    if ln_:
        lines.append('LANES ' + ' | '.join(lane_txt(k, ln_[k]) for k in ('current', 'left', 'right') if k in ln_))
    lines.extend(render_go(obs.get('go_check')))
    for fs in obs.get('flow_sources') or []:
        lines.append('FLOW SOURCE scenario cars appear out of nowhere near (%.1f,%.1f) at v=%.1f (%d seen%s, last ~%.0f s ago)%s' % (
            fs['fwd'], fs['left'], fs['speed'], fs['spawns'],
            (', every ~%.1f s' % fs['mean_interval_s']) if fs['mean_interval_s'] else '', fs['last_seen_spawn_s_ago'],
            (' -> a car appearing there now enters your path %.1f m ahead in %.1f s' % (
                fs['reaches_route_ahead_m'], fs['reaches_in_s'])) if fs['reaches_in_s'] is not None else ''))
    lines.append('OBJECTS %d shown of %d (fwd from your front bumper to object centre, left from your centreline; heading rel ego; speed; vel fwd,left; size LxW; route relation route+ = along-route from your front bumper; conflict):' % (
        len(obs['objects']), obs['objects_total']))
    for o in obs['objects']:
        rr = o.get('route')
        rel = ''
        if rr:
            rel = ' %s/%s route+%.1f lat=%.1f' % (rr['where'], rr['direction'], rr['route_ahead_m'],
                                                   rr['lateral_from_route_center_left_m'])
            if 'gap_m' in rr:
                rel += ' gap=%.1f' % rr['gap_m']
        cf = ''
        if 'conflict' in o:
            c = o['conflict']
            cf = ' CONFLICT enters your path %.1f m ahead of your front bumper in %.2fs, leaves %s' % (
                c['at_route_ahead_m'], c['t_enter'], ('in %.2fs' % c['t_exit']) if c['t_exit'] is not None else '>6s')
        ph = ''
        if 'pass_if_hold' in o:
            q = o['pass_if_hold']
            ph = ' PASSES ~%.1f m from your body at %.2fs if you hold still%s' % (
                q['gap_m'], q['t'], ' <- DANGER, do not move toward it' if q['gap_m'] < 0.5 else '')
        lines.append(' %s %s (%.1f,%.1f) hdg=%d v=%.1f (%.1f,%.1f) %sx%s%s%s%s' % (
            o['id'], o['kind'], o['fwd'], o['left'], o['heading_rel_deg'], o['speed'], o['vel_fwd'], o['vel_left'],
            o['size'][0], o['size'][1], rel, cf, ph))
    if extra:
        lines.extend(extra)
    return '\n'.join(lines)
