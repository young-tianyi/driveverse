# Scenario playbook (Bench2Drive scenario families)

**Signalized junction, turning left (incl. "EnterFlow")**
- Approach at moderate speed and stop at the line on red (`--stop-at <stop_line - 0.5>`).
- On green, oncoming and crossing traffic still has priority. Use the CONFLICT windows of each oncoming car.
- The flow comes in platoons with gaps. Commit when your conflict-zone occupancy ends at least 1.5 s before the next car's `t_enter`.
- While committing use `--guard lead` and `--dur 1`, and keep accelerating through to the exit. Don't stop inside the junction.
- If the light shows little green time left, plan to clear the junction before red, or wait for the next cycle.

**Signalized junction, right turn / straight**
- Obey the light. On a right turn on green, yield to pedestrians crossing your exit.

**Right turn into a flow from the left (SignalizedJunctionRightTurn, NonSignalizedJunctionRightTurn)**
- A `[scenario]` flow (14–20 m/s) comes from your left, goes straight across and continues in the very lane your right turn ends in. It runs its red light and never brakes. Two collisions in earlier runs: a flow car rear-ended the ego that had turned in slowly in front of it.
- Wait at the line (stop point / stop sign done) without nosing into the flow lane.
- Go right after a flow car passes your entry, when GO-CHECK (flow-speed row) is clear and no FLOW SOURCE / visible car is due within ~3 s. Use `--speed` = flow speed and keep it up through the turn exit; the curvature cap slows you in the turn, so every 0.1 s of hesitation counts.
- After the turn keep accelerating to the flow speed until the next flow car is no longer closing on you (LANES behind: closing ≤ 0).

**Unprotected turn across a continuous flow (NonSignalizedJunctionLeftTurn and similar)**
- Flow vehicles drive at constant speed and do **not** brake for you. Gaps can be as short as 2.2–2.6 s and will not get bigger.
- Stop at the stop point (if any). Then creep to the last position where every oncoming car PASSES ≥ 0.5 m.
- Leave right behind a passing car with a high target speed (6–8 m/s, short dur), so that you clear the oncoming lane before the next car arrives. Check with GO-CHECK and the CONFLICT windows. Keep guard all: its predictive check only blocks you if you would actually be hit.
- If GO-CHECK shows no clear start for a long time, the flow headway is too short for a full stop-and-go; pick the start with the smallest overlap that is a pass *behind* a car (not in front of one), right as that car clears.

**Unsignalized junction / stop sign**
- At a stop sign, use the STOP SIGN line's stop point: `--stop-at <that distance>`, so the front bumper stops at the point. The stop only counts within about 1.5 m before to 2 m past it (the evaluator checks that your centre is within 4 m of it). Hold until v < 0.1, then go. Stopping earlier does NOT count; creep up to the point first.
- Yield to crossing vehicles whose window overlaps yours.

**Obstacle in lane (Accident, ConstructionObstacle, ParkedObstacle, HazardAtSideLane, InvadingTurn)**
- Slow down and look at the obstacle's lateral extent: `lat` ± width/2 relative to the route centre.
- Choose an offset that clears it by ≥ 0.8 m: `offset ≈ lat ± (obj_w/2 + ego_w/2 + 0.8)`, using the side with the free lane.
- If you pass through the opposite-direction lane, check oncoming vehicles: you need your passing time + 2 s before they arrive.
- Return to offset 0 once your rear has passed the obstacle by ~5 m.
- For a parked car only partly in the lane, a small offset (0.5–1.5 m) without leaving the lane is often enough.
- `--guard all` brakes for things in the commanded corridor. After choosing a clearing offset, the obstacle is no longer in the corridor.

**Pedestrian or bicycle crossing (DynamicObjectCrossing, PedestrianCrossing, VehicleTurningRoute)**
- Any walker with a CONFLICT at a short distance: slow down, or stop before the conflict point until it leaves.
- They may emerge from behind parked cars or obstacles. Keep the speed modest near them.

**Merging / lane change (route command CHANGELANELEFT/RIGHT, HighwayCutIn, MergerIntoSlowTraffic)**
- The route itself contains the lane change. Offset 0 follows it.
- Read LANES for the target side (ahead/behind gaps, closing speed, TTC). Wait for a gap with ≥ 2 s headway in front of and behind you. Postpone by holding an offset that cancels the route's shift (see SKILL.md, Lane changes).
- Keep up with the target-lane speed. If the target lane carries a `[scenario]` flow faster than your limit (e.g. 15 m/s vs limit 8.3), accelerate to the flow speed *before* moving over, in your current lane, and then slot into a gap; at the limit the flow keeps overtaking you and the lane change never becomes safe, and the route end/junction eventually forces you over into a car (earlier run: collision at the route end after 20 s alongside the flow at 8.3 m/s).
- HighwayCutIn: a car from an on-ramp merges into your lane in front of you; keep `--guard all`, a ≥ 1.5 s gap and let it in.

**Cut-in / sudden brake ahead (ControlLoss, HardBreakRoute, CutIn)**
- Keep a ≥ 1.5 s time gap. `--guard all` or `lead` handles emergency braking, but a sane gap prevents it.

**Emergency vehicle behind (YieldToEmergencyVehicle)**
- The EV approaches from behind in your lane, much faster than you (about +7 m/s). The check passes only if it ends up **in front of you**.
- As soon as an EMERGENCY line shows it behind you, change into the adjacent lane (offset ±lane width).
- Match that lane's speed (LANES `v` of the cars there, often 12–15 m/s) while merging. A slow merge into a fast lane never finds a gap.
- While the EV is behind you, the lane-change hold uses relaxed gaps so you can slot in behind a passing car. Predictive braking still prevents an actual hit.
- Do not stop in its lane. Once it is ahead of you and gone, return to offset 0 when the route needs you back.

**Red-light runner / emergency vehicle crossing a junction (OppositeVehicleRunningRedLight, OppositeVehicleTakingPriority)**
- A crossing vehicle may run its red light; in these scenarios it is often an emergency vehicle with its siren on. Even on green, check CONFLICT windows before entering a junction.
- An EMERGENCY line for a vehicle crossing your route: stop before the conflict point and let it pass, then continue.

**Accident scene (Accident, AccidentTwoWays)**
- A stopped police car with lights on (`stopped-police`), warning props and crashed cars block your lane. They are obstacles: pass them like any obstacle in lane (offset, clearance ≥ 0.8 m).
- *TwoWays*: passing uses the oncoming lane; wait for an oncoming gap of your passing time + 2 s.

**Parked car opening a door (VehicleOpensDoorTwoWays)**
- A car parked at the roadside opens its road-side door about 1 m into your lane as you approach.
- Pass it with the door included: offset so that you clear the car's road-side edge by ≥ 1.8 m; this usually means using part of the oncoming lane, so check oncoming CONFLICT windows / gaps first.

**Fast traffic flows: merges, exits, interurban junctions (EnterActorFlow, MergerIntoSlowTraffic, MergerIntoSlowTrafficV2, HighwayExit, HighwayCutIn, InterurbanActorFlow, InterurbanAdvancedActorFlow)**
- Flow vehicles (`[scenario]`) drive at a constant 9–19 m/s and do not yield to you. New ones appear at a fixed source point upstream (FLOW SOURCE line), so an empty stretch behind the last car may fill within a few seconds.
- The speed limit does not apply to matching the flow: there is no speeding penalty.
- Merging into a flow: accelerate to the flow's speed (target speed up to 20 m/s) and slot into a gap with ≥ 2 s headway ahead and behind (LANES). Merging slowly into a fast lane never finds a gap.
- Exiting across flow lanes (HighwayExit): start the lane changes early, one lane at a time, each into a ≥ 2 s gap.
- Turning across a fast flow: use the CONFLICT windows; at 16–19 m/s a car 80 m away arrives in about 4–5 s.

**Crossing bicycle flow (CrossingBicycleFlow)**
- A continuous flow of bicycles (about 5–12 m/s, spaced 5–20 m) crosses at the junction, typically in a bike lane along the road you turn into. Treat it like a vehicle flow: stop before the crossing and enter only when GO-CHECK is clear / every bicycle's CONFLICT window clears yours by ≥ 1.5 s. Bikes are narrow: their PASSES gap is what matters.

**Parking exit (ParkingExit)**
- You start parked in a kerbside slot between two parked cars (front and rear gaps of a few metres). The route pulls you out into the driving lane beside you.
- Pull out slowly (2–4 m/s, guard all) only when the lane beside you is clear behind (LANES/GO-CHECK); traffic in that lane does not expect you. Once your rear has cleared the car in front, accelerate to the lane's speed.

**Long routes and the time budget**
- The run is cut at a fixed simulated time (the OBS line shows what is left and the average speed needed). On long routes route completion is limited by time: cruise at the limit (or up to ~1.25× it on clear road when the TIME note says you cannot finish), use dur 3–4 on clear roads, and do not wait for anything that is not a real conflict.

**Road debris / loss of control (ControlLoss)**
- `debris(flat, drive over)` objects are driven over; never stop for them.
- Near them the simulator adds random throttle and steering noise to your car. Drive through at a moderate speed (6–8 m/s), keep `--guard all`, and re-centre with the offset if you get pushed sideways.

**Car pulling out of a parking spot (ParkingCutIn)**
- A car parked beside your lane pulls out in front of you. When passing parked cars, keep a moderate speed; the guard brakes for the cut-in, a sane speed avoids a hard stop.
