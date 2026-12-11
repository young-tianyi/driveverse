# DriveVerse

DriveVerse builds multi-event driving scenarios and evaluates a driving policy against online traffic Actors. In the five-camera benchmark, the simulator executes the Ego and Actor actions together. OpenDWM renders the updated scene for the policy’s next decision.

| What would you like to do? | What you need |
| --- | --- |
| [Reproduce Table 2](#reproduce-table-2) | Source and `../data/results/`; CPU only |
| [Run your policy in the five-camera benchmark](#evaluate-an-existing-case-with-your-models) | A case with evaluation inputs, your Ego adapter, OpenDWM or DriveForge-PAV-AR on GPU and an online Actor service |
| [Create a design from a prepared scene](#reproduce-scenario-development) | A prepared scene and a Director endpoint; add Harness and Actor endpoints to drive it |

## Start on CPU

Use Linux or WSL2 with Python 3.12 and FFmpeg on `PATH`. From `source/`:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-closed-loop.txt
python -m driveverse smoke --multiview-only --out output/smoke
```

This checks installation on a synthetic case and writes the executed trajectory, five camera videos and `result.json` under `output/smoke/multiview/`. The CPU diagnostic profile (`configs/evaluation_cpu.json`) uses a constant Ego policy, geometric images and recorded Actor commands. You can reuse `output/smoke/fixture/case.json` to [test your own policy adapter](docs/plugins.md) before bringing up OpenDWM.

## Reproduce Table 2

From `source/`, aggregate the 720 released rows (8 policy configurations × 90 cases):

```bash
python -m driveverse score --index ../data/results/score_index.json --runs ../data/results/scored_rollouts.jsonl --out table2.json
```

Compare the output with `../data/results/table2.json`. The [scoring guide](docs/paper_scores.md) gives the six metric definitions and shows how to score a new rollout. The [data guide](docs/benchmark_data.md) explains how the 90 designs and executed Harness reference episodes join to the results by case ID.

## Evaluate an existing case with your models

Use the included [benchmark inputs](docs/benchmark_data.md), install the [OpenDWM worker and weights](docs/runtime.md#multi-view), and copy the five-camera deployment profile. Its defaults are an HTTP Ego policy, OpenDWM on GPU 0 and online Actors. Set `DRIVING_POLICY_URL`, `DRIVEVERSE_OPENDWM_ROOT`, `DV_ACTOR_BASE_URL` and `DV_ACTOR_API_KEY`, and replace `your-actor-model` with the model served by your Actor endpoint. The [adapter guide](docs/plugins.md) also covers waypoint models and Python factories. The example below uses ordinary Actors; 30 other cases use the included [native Actor kit](docs/runtime.md#native-actor-cases).

```bash
cp configs/deployment.example.json configs/my-evaluation.json
# Edit the copied profile as described above.
DATA=../data
CASE_ID=25ee8d754987b087a51022b2
python -m driveverse evaluate --data-root "$DATA" --case-id "$CASE_ID" \
  --deployment configs/my-evaluation.json --check
python -m driveverse evaluate --data-root "$DATA" --case-id "$CASE_ID" \
  --deployment configs/my-evaluation.json --out output/evaluation
```

`--check` checks local prerequisites without calling the models. During the rollout, Actors receive the current simulated state, including the tested Ego, on their own decision clock. The case fixes their missions and scheduled mission changes; the Actors choose new controls. In `output/evaluation/result.json`, inspect `world_model`, `generated`, `actor_protocol.mode` and `online_actor_summary`. In `online_actors/decisions.json`, each tick pairs the observed Ego state with the Actor action. The separate Harness reference episode supplies the comparison for scoring.

## Reproduce scenario development

Use a prepared scene to generate a Director plan and executable Actor missions, then run the privileged Harness Ego against online Actors. One such scene is included in `../data/cases/`:

```bash
SCENE="../data/cases/16cf578b0aba3d8ff2e1ace6/development"
python -m driveverse design --source "$SCENE" --check
python -m driveverse design --source "$SCENE" --out output/design
python -m driveverse develop --episode output/design --harness-only
```

The [runtime guide](docs/runtime.md#single-view-scenario-development) describes the endpoints, the paired SimWAM/OmniDreams and Harness runs, and their saved decisions and world-state trajectories. You can evaluate a released case directly without regenerating its design.
