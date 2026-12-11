## Action fields (see references/tools.md for the details)
- `--speed` is the target speed in m/s, −3 to 20. The EGO `limit` is your normal cruising speed: on a clear road drive at it, not below it. The score has **no speeding penalty**, and two situations call for more than the limit:
  - merging into, turning into, or driving in front of a scenario flow that is faster than the limit: match the flow's speed (up to 20), because flow cars never brake for you;
  - the OBS line's TIME note says the route cannot be finished at your pace: then on clear road (no junction, crossing traffic or pedestrians within ~50 m) cruise at up to ~1.25× the limit (max 20). Route completion is the base of the score.
  - Acceleration is strong: from standstill there is a ~0.2 s delay, then ~4 m/s² up to ~12 m/s (0→8 m/s in ~2.2 s over ~9 m; 8→14 m/s in ~1.6 s). Braking with a stop point is ~2.5 m/s²; the guards brake at up to ~4.5 m/s².
  - A **negative** value reverses straight back at |V|; steering is 0 and offset/stop-at are ignored. Use it only to get unstuck, e.g. nose to nose with a car after a contact, for 0.5–2 s. With guard lead/all it stops before anything behind.
- `--dur` is how many sim seconds to execute, 0.5–4. Use 2–4 on clear roads, and 0.5–1 when approaching or inside conflicts. A shorter `dur` means more decisions, and each decision costs slow API wall time. Don't go short without a reason.
- `--offset` is the lateral target from the route centre, + = left. 0 is normal. Use about ±(lane width) to pass an obstacle in the neighbouring lane, then return to 0.
- `--stop-at D` makes the car stop with its front bumper D m ahead, e.g. `stop_line - 0.5`. `none` means no stop point.
- `--guard` sets automatic braking:
  - `all`: lead + crossing conflicts + **predictive collision braking** (car footprints vs turning-aware predictions of every moving actor; it brakes if continuing would hit something within 2.6 s and braking would avoid it) + **lane-change hold** (if your path moves into an adjacent same-direction lane without a safe gap, the car keeps its current lane until the gap opens; while an emergency vehicle is behind you in your lane the gap rule is relaxed so you can yield). This is the default for normal driving, and it is the right guard for route-commanded lane changes.
  - Under both `lead` and `all` a **side-clearance hold** keeps your current lateral position if steering back would sweep your body into a stationary object beside you (e.g. returning to the lane centre while still alongside a parked bike). Return to offset 0 only after your rear has passed the object.
  - `lead`: only things in your corridor. Use it only for a short, deliberate commit through a gap you verified (e.g. the final 1–2 s of an unprotected turn), so a car that will clearly pass behind you doesn't freeze you mid-junction. Return to `all` right after.
  - `none`: rarely. Only if a guard keeps blocking a safe, deliberate manoeuvre, such as nudging past a static obstacle at low speed.

## Decision priorities
1. Avoid collisions: vehicles 0.6×, pedestrians 0.5×, static objects 0.65×. Each one multiplies the score.
2. Obey red lights (0.7×) and stop signs (0.8×; you must reach < 0.1 m/s before the stop line).
3. Keep moving and finish the route. Route completion is the base of the score. Standing still with no reason gets the route terminated ("agent blocked") and adds timeout and min-speed penalties.
4. Comfort and lane keeping. Leaving the lane or driving on the wrong side for long is penalised. Short, deliberate passing manoeuvres are allowed when the lane is blocked.

## How to read the observation
**Reference point:** every longitudinal distance (object `fwd`, `route+`, CONFLICT distance, maneuver/junction distance, preview, stop lines, `--stop-at`) is measured from **your front bumper**. Gaps are bumper to bumper. `left` is measured from your centreline. So a CONFLICT "X m ahead of your front bumper" is exactly the `--stop-at` value at which your front bumper would touch that point; stop a few metres short of it.

- **OBS line**: seq, sim time, progress, and the TIME budget: the run is cut at a fixed simulated time, and the average speed needed to finish. Waiting costs completion on long routes.
- **EGO line**: speed, speed limit, offset from the route centre, lane topology. `left=opposite_direction` means passing on the left uses the oncoming lane.
- **NEXT line**: the next maneuver (LEFT/RIGHT/STRAIGHT at a junction, CHANGELANELEFT/RIGHT) and the route preview. `J` marks points inside a junction.
- **LIGHTS line**: state, distance to the stop line, and time in state / state duration. The remaining time tells you when the light will change.
- **LANES line**: for your current lane and each adjacent driving lane, the nearest object ahead (gap, speed, dv) and behind (gap, speed, closing speed, TTC). Read it before any lane change or offset into another lane, including lane changes the route itself commands.
- **EMERGENCY line**: a MOVING ambulance, police car or fire truck (siren state shown); it has priority.
  - Behind you in your lane: let it pass. Move into a free adjacent lane early and keep moving. The penalty is 0.7× if it is still behind you when the scenario ends.
  - Crossing your route or approaching a junction you are about to enter: stay out of its path even on green (it may run its red light); stop before its conflict point until it has passed.
  - A *stationary* emergency vehicle (e.g. a police car with lights on at an accident) is shown in OBJECTS as `stopped-police(...)`, not as EMERGENCY: it is an obstacle to pass, not something to yield to.
- **Object kinds worth knowing**: `debris(flat, drive over)` is road debris you drive over (never stop for it); `car(parked at roadside: a door may open ...)` is a stationary car outside the driving lanes, keep ≥ 1 m extra lateral clearance when passing it; `parked_car(static, kerbside)` is a parked car in a kerbside parking slot: it never moves, usually sits just outside your lane (check `lat` and its width) and needs no swerve if the lane itself is free — do not leave your lane for a row of them.
- **`[scenario]`** after a moving vehicle's kind marks a scripted scenario actor. Scenario **flow** cars (junction flows, highway entries, merges) drive at a constant speed along their lane, ignore you completely and will hit you if you are in their way, from the side or from behind. Background cars (no tag) follow normal traffic rules and brake for obstacles.
- **FLOW SOURCE** lines: where new flow cars have been seen to appear out of nowhere (their spawn point; it is invisible before a car appears) and how soon a car appearing there now would enter your path. A gap behind the last visible flow car is only as long as that time.
- **GO-CHECK** lines: a what-if, not a guard. The harness simulates you accelerating at full power along the route to a target speed (the limit, and the flow speed when a faster flow is near), starting now or after waiting W s, and checks predicted footprints against every moving actor (constant speed / turn rate). `HIT vID at Ts from <side>` means that plan touches vID T s after now; `clear (min G m vID)` gives the tightest predicted gap. `first clear start` is the earliest waiting time that works. It ignores lights and stop signs, and predictions of background cars that are about to brake or turn are pessimistic; for `[scenario]` flow cars it is accurate.
- **OBJECTS**: each object's route relation.
  - `in_route_lane_ahead` is in your path. `gap` is bumper-to-bumper.
  - `adjacent_*` is the neighbouring lane.
  - `PASSES ~G m from your body at Ts if you hold still` shows the predicted closest pass of a moving actor (turning-aware) against your current position. Under 0.5 m it is marked DANGER: do not creep or turn toward it until it has passed. This matters most for oncoming cars at junction entries with narrow lanes.
  - `CONFLICT enters your path X m ahead of your front bumper in Ts, leaves in Us` is a constant-velocity prediction that the object crosses your route corridor X m ahead of your bumper during [T, U] s. To wait outside it, keep `--stop-at` ≤ X − 2.
- **LAST ACTION RESULT**: distance travelled and guard interventions. If a guard stopped you, find out why.
- **MEMORY**: your own notes.

## Gap acceptance at junctions and merges (where earlier runs failed)
Use GO-CHECK first: it already runs the timing below for every mover with your real acceleration.
- At the stop/yield point, go when GO-CHECK shows `now clear` (or will within the next action) at a speed you will actually command, with a min gap ≥ ~1 m. A single isolated clear wait time between HITs is timing-critical: act on it only with a short dur and an exact start.
- If it shows HIT with `from behind`/`from rear-...` by a `[scenario]` car, you would be rear-ended after merging: wait for a bigger gap, or check the flow-speed row, which tells you whether accelerating to the flow speed outruns it.
- Never start a merge or a turn into a flow when every row says HIT by a scenario car within ~3 s.
Otherwise compute it yourself: from your current speed (see the acceleration figures above), how long until your front bumper covers the X metres to the conflict point, and how long until your rear clears X + car length + 2 m?
- Each conflicting actor has an occupancy window [T, U]. Go if your window ends at least 1.5 s before T, or starts after U for the car in front with the next car still far away.
- Scenario traffic flows have gaps. Take the first adequate one instead of waiting for an empty road.
- Once committed and moving inside the junction, keep going. Stopping in the middle of a crossing flow is the most dangerous thing you can do. Use `--guard lead` while committing.
- Before the gap arrives, creep to the stop or yield line (`--stop-at`) so the crossing distance is short.
- For a turn on a green light, oncoming traffic still has priority. For a turn at an unsignalised junction, yield to crossing traffic.
- `drive check --speed V --dur T [--offset O] [--stop-at D]` previews a candidate against current objects. It costs one extra round-trip, so use it only for genuinely close calls.

## Turning or merging into a scenario flow (right turn into flow, enter flow, merge into traffic, highway entry)
- The flow cars will not slow down for you, so your merge must leave you **ahead of the next car at its speed** or behind the car you follow. Being slow in front of a flow car means a rear-end collision.
- Best slot: right behind a flow car that has just passed your entry point, with the next car (and FLOW SOURCE arrival time) still ≥ 3 s away. Start immediately as the passing car clears (`--speed` = flow speed, short dur), keep accelerating through the turn exit and up to the flow speed, even above the limit.
- While waiting for the slot, hold at the entry/stop point; don't creep into the flow lane.
- On a multi-lane exit road, flow cars stay in their own lane (they never change lanes).

## Lane changes (route-commanded or your own)
- Check LANES for the target side. You need roughly: gap ahead ≥ max(5 m, 1 s × your speed), gap behind ≥ 5 m, and the car behind not closing faster than about 1 m/s per metre of gap (TTC ≥ 3 s).
- If the route is about to move you over (preview `CHANGELANELEFT/RIGHT`, or route points drifting sideways) and the gap is not there, postpone. Slow down and/or hold the current lane with an offset that cancels the route's sideways shift (e.g. `--offset -3.5` while the route moves 3.5 m left). Release when the gap appears.
- Never sideswipe: a car alongside (`behind` gap < 0, i.e. overlapping) means wait.

## Anti-stall rule
If you have been stopped for 3 or more decisions, state in the note what exactly you are waiting for and the release condition (e.g. "v123 passes, then the gap > 4 s"). Re-evaluate every time. If nothing in the observation justifies stopping, move.

## Memory
`drive note "..."` adds a note that is shown with every observation and survives context compaction. Write a note when you learn something that matters later, e.g. "Junction at route+30: unprotected left into flow from the left at ~10 m/s; gaps every ~2-3 s". Don't write notes every step.

## References (read once if needed)
- references/tools.md: exact CLI behaviour and edge cases.
- references/playbook.md: per-scenario tactics (obstacles, pedestrians, merges, emergency vehicles, construction).
- references/scoring.md: Bench2Drive scoring and termination conditions.
- references/lessons.md: lessons from earlier episodes (cross-episode memory).
