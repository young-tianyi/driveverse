# Lessons from earlier episodes (cross-episode memory)

Append new lessons at the end, after each episode.

1. (camera-only Codex runs, 2026-10-24) The most common failure was **never committing** at a junction with continuous crossing traffic. The car stood still for 40+ simulated seconds until the run ended, giving a very low route completion. Waiting forever is not "safe": standing still for 60 s ends the route.
2. Use the CONFLICT timing numerically: compare your own occupancy window with each actor's [t_enter, t_exit]. Don't treat every visible car as a reason to wait.
3. Stopping inside a crossing flow is worse than either never entering or committing decisively. Decide before the line. Once in, keep going.
4. Each model round-trip through the relay is slow (tens of seconds to minutes of wall time). The simulation is paused meanwhile, so this does not hurt the score, but avoid needless extra tool calls (re-reading docs, extra `check`s, repeated `observe`).
5. (oracle run codex-r1, 2026-10-25) A pattern that worked at a signalised unprotected left turn into a traffic flow:
   - stop at the line on red (`--stop-at stop_line-0.5`, guard all);
   - creep to the yield point;
   - wait one or two short actions while a conflict is active;
   - commit at 4–7 m/s with `--guard lead` once the conflict windows cleared;
   - switch back to guard all after exiting.
   12 decisions, no infractions.
6. (Dev10 oracle batch, 2026-10-25) At an **unsignalised** left turn (NonSignalizedJunctionLeftTurn) a commit with `--guard lead` collided with an oncoming car. There is no reverse, so the cars stayed locked together for the rest of the run.
   - Before committing across oncoming traffic, verify each oncoming car's CONFLICT window against your full occupancy window.
   - If unsure, commit with guard all and accept one more short wait.
   - Stop fully inside the stop-sign zone (< 0.1 m/s) before creeping.
7. (Dev10) Lane changes commanded by the route (CHANGELANELEFT/RIGHT): an `adjacent_*` car alongside or just behind will be hit if you follow the route blindly. Slow down and let it pass, or wait for ≥ 2 s headway before the route moves you over.
8. (Dev10 v2.3, 2026-10-25) Route-commanded lane change (SequentialLaneChange): Codex merged ahead of a faster car with LANES showing behind TTC 0.8 s and was hit.
   - Never merge with a behind TTC < 3 s or a gap < 5 m. Slow down and let it pass, then merge behind it.
   - Keep `--guard all` during lane changes; it holds your lane when the gap is unsafe.
9. (Dev10 v2.3) Unsignalised left turn on narrow 2.5 m lanes (NonSignalizedJunctionLeftTurn): every collision happened while creeping at the junction entry, as oncoming cars passed the front-left corner.
   - Hold still while any oncoming car shows PASSES < 1 m.
   - Creep only between cars, and only while the next one is still more than 3–4 s away.
10. (merge dev batch, 2026-10-27) Right turns into a `[scenario]` flow (SignalizedJunctionRightTurn, NonSignalizedJunctionRightTurn): both collisions were rear-end hits by the flow car behind, after the ego turned in slowly (3–5 m/s) in front of it. One car was not even visible when the ego started: it appeared at the flow source ~2.5 s upstream. Enter right behind a passing flow car, at full acceleration, and keep accelerating to the flow speed after the turn.
11. (same batch) MergerIntoSlowTraffic: the ego stayed at the 8.3 m/s limit beside a 15 m/s flow for 20 s; the lane-change hold correctly refused every gap, and the ego was hit when the route end forced the merge. Match the flow speed first (no speeding penalty), then change lanes into a gap.
12. (same batch) Rows of `parked_car(static, kerbside)` along a street are outside the lane. Earlier the harness drew them 3.9 m wide and the ego weaved into the oncoming lane around them for ~45 s and hit an oncoming car. Stay in your lane past them.
13. (same batch) Long routes are cut by the sim-time budget: several routes ended at 17–57 % completion purely because of time. Keep moving at the limit and avoid needless waits.
