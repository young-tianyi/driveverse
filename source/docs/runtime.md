# Architecture and runtime setup

```mermaid
flowchart LR
    S[Prepared scene] --> G[Director and plan compiler]
    G --> WS[Initial world state and actor missions]
    WS --> T[Shared traffic execution]
    T --> H[Harness Ego]
    H --> T
    T --> O[OmniDreams front view]
    O --> SIM[SimWAM]
    SIM --> T
    T --> D[OpenDWM five views]
    D --> P[Benchmark policy]
    P --> T
    T --> E[Outcome and executed evidence]
```

The three policy paths in the diagram are separate rollouts. The Harness and SimWAM pair supports scenario development. The multi-view rollout consumes an admitted, already compiled case.

| Paper component | Implementation |
| --- | --- |
| Scenario Generation Subagent | `director/ws_adversarial.py` produces the structured plan and executable configuration from a supplied scene. |
| Adversarial Simulation Subagent | `director/live_director.py` updates Actor missions. `actors/actor_control.py` translates actions, and `simulation/world_scenario.py` runs the WS episode. `evaluation/benchmark_actors.py` connects online Actors to five-view evaluation. |
| Traffic state and inner loop | `simulation/interactive_env.py` and `simulation/composed_runtime.py` advance traffic. `evaluation/multiview.py` coordinates the timed observation and action loop for five cameras. |
| Reference policy | `harness_runtime/harness_ego.py` implements the WS policy lifecycle. The same package contains the WS bridge, decision client, forecast, controller and bundled instructions. The current state, guard predictions and executor feedback inform the next action. |
| Solvability assessment | `development/development.py` runs the two policy branches. `evaluation/results.py` classifies outcomes. |
| Visual world models | `development/development_policy.py` supplies single-camera observations through the OmniDreams worker. `model_adapters/opendwm_multiview.py` and `model_adapters/opendwm_worker.py` supply multi-camera observations with persistent latent history. |

Module paths in the table are relative to `closed_loop/`. The public CLI is `driveverse.py`, and the multi-view plugin contract is `benchmark_interfaces.py`.

## Package layout

| Package | Files and responsibilities |
| --- | --- |
| `commands/` | Scenario design, the two closed-loop workflows, case lookup and offline evaluation. |
| `scenes/` | `initial_scene_pool.py` and `waymo_scene_pool.py` provide shared geometry, pose interpolation and Waymo bundle materialization. `waymo_intersection_proposals.py` and `waymo_hidden_pedestrian.py` prepare scene-specific geometry. |
| `director/` | `ws_adversarial.py`, `director_additions.py` and `actor_intervention.py` support scenario compilation on a supplied frame. `director_opportunities.py`, `event_balance.py` and `recommendation.py` supply decision context. `live_director.py` updates missions during a rollout. |
| `agents/` | Driving and Actor contracts, VLM clients, chunk and composed agents, and the Director request and repair interfaces. |
| `actors/` | `harness_actor.py` implements Actor decisions. `actor_control.py`, `action_schema.py`, `pedestrian_motion.py` and `vru_control.py` handle actions and execution inputs. `actor_director.py` supports the explicitly enabled Actor-plan option in the single-view config runner. |
| `harness_runtime/` | `harness_ego.py` owns the reference Ego policy lifecycle. `ws.py`, `oracle.py`, `predict.py` and `controller.py` build the observation, obtain decisions, forecast interactions and execute control. The three bundled Markdown files contain runtime instructions. |
| `simulation/` | `world_scenario.py`, `interactive_env.py`, `composed_runtime.py` and `clipgt_runtime.py` advance world state. Timing, geometry, traffic, trajectory and intervention modules support execution. `rollout_inputs.py`, `driving_replay.py` and `driving_video.py` handle saved state and replay. `global_base_pipeline.py` also supplies the route and traffic primitives used by the synthetic example and shared simulator. |
| `development/` | `development.py` prepares and runs Harness and SimWAM branches. `development_policy.py` couples the front camera to its driving policy. `development_audit.py` inspects the executed observation and policy timeline. `pipeline.py` runs a single-view config and supports CPU smoke. |
| `evaluation/` | `multiview.py` runs the five-view loop, and `multiview_policy.py` adapts the benchmark policy. `benchmark_actors.py`, timing, preflight and Ego impairment modules implement the evaluation protocol. `results.py` is shared by both workflows. |
| `rendering/` | `ws_front.py` and the map modules produce camera geometry and conditioning. The preview modules export recorded views. `actor_conditioning.py`, `vehicle_visual_validation.py` and `ws_numeric_review.py` validate inputs or summarize replay evidence. |
| `model_adapters/` | `omnidream*` and `flashdreams_omnidream.py` adapt single-camera inference. `simwam*` implements its policy worker, contracts and tracker. `opendwm_multiview.py`, `opendwm_worker.py` and `opendwm_conditions.py` adapt five-camera inference. `backends.py` includes the identity backend used in CPU smoke. |
| `runtime/` | `config.py` resolves deployment settings. `api_roles.py` and `api_scheduling.py` route model calls. `artifacts.py` handles persisted records. `transport.py` and `worker.py` implement inference subprocess communication. |
| `compatibility/` | Adapts historical `harness.native_actor.v1` cases. Recorded diagnostics load the case's checked dynamics module. Online native Actors also need the bundled HarnessDrive Actor kit in `vendor/harnessdrive/`. The Harness Ego reference policy is included in the repository. |

The small `closed_loop/*.py` factory modules forward imports for previously saved configurations. New configs refer to the implementations in the packages above. The top-level `closed_loop.config.v1` schema identifier continues to identify the same config format.

## Synthetic data and optional scene preparation

The map catalog, route and map for the CPU example live under `examples/fixtures/synthetic_straight/`. The sample loader also accepts an existing `scenario_library/` with a custom catalog and routes. Waymo development reads prepared initial bundles, and five-view evaluation reads a case manifest and camera profile.

The released development workflow takes a prepared initial scene. `rendering/nuscenes_hdmap.py` supplies camera projection helpers used by Waymo, and `simulation/driving_replay.py` can consume saved episodes.

To build a new candidate pool from your own source data, run one of these optional tools from the repository root. Use a separate output directory. Neither command is needed for Final90 or for a scene that is already prepared.

```bash
python -m tools.build_initial_scene_pool --pool /path/to/clipgt-pool --out /path/to/clipgt-candidates
python -m tools.build_waymo_scene_pool --root /path/to/waymo-webdataset --maps /path/to/matching-maps --out /path/to/waymo-candidates
```

The default Director examples are newly drawn diagrams. To use another reference set, see `assets/director_references/README.md`.

## Single-view scenario development

Pass `design --source` a prepared `waymo.dataset_base.v1` record with `extraction.ready_for_director` and its adjacent `runtime_template.json`. The template points to a bundle with the initial RGB, world state, navigation and map. The loader also accepts an existing scenario directory containing `config.json`. The design output contains `config.json`, `source_design.json`, `actor_composition.json` and the `design/` artifacts consumed by `develop`. Keep the referenced source inputs accessible.

The standard roles use `DRIVING_BASE_URL` and `DRIVING_API_KEY` for Director and Harness Ego, and `DV_ACTOR_BASE_URL` and `DV_ACTOR_API_KEY` for online development Actors. Select models with `--actor-model`, `--harness-model` and `--director-model`; choose role prefixes with `--actor-prefix`, `--harness-prefix`, or `--director-prefix`. Configure `_API_FORMAT` as `chat` or `responses` and `_API_PATH` when required by your endpoint. A Director chat gateway that requires the role contract repeated in user content can opt in with `<PREFIX>_REPEAT_SYSTEM_IN_USER=1`.

```bash
python -m driveverse design --source /path/to/prepared-scene/record.json --check
python -m driveverse design --source /path/to/prepared-scene/record.json --out output/design
python -m driveverse develop --episode output/design --harness-only
```

`design --check` builds the local Director context and reports the number of selectable Actors without a model call. To try it on a real scene, use the `cases/16cf578b0aba3d8ff2e1ace6/development` directory under `../data/` as `--source`. The initial state is the same as the saved case; `design` recompiles the scenario without asking the Director to repeat the archived plan. The sibling `case.json` is the entry point for evaluating that archived design. With only the code, `python -m driveverse smoke --out output/smoke` runs a single-view worker and a five-view feedback loop on synthetic data.

To run the paired SimWAM and Harness branches, provision the single-view model environments below and run:

```bash
python -m driveverse develop --episode output/design \
  --policy-config configs/simwam_development.example.json \
  --world-model-config configs/omnidreams_front.example.json --gpu 0
```

Use `--prepare-only` to inspect the resolved branch configs. Results are written under `harness_test/` or `dual_test/` in the episode directory. The CPU command `driveverse smoke` exercises both workflows by default.

After a new SimWAM run with generated images, `closed_loop_audit.json` reports whether its decisions used the current frames and whether the next render was conditioned on the executed controls. Add `--export-review-videos` to a paired run to also encode review videos. To audit a saved trial or export videos later without calling any model, run:

```bash
python -m closed_loop.development.development_audit --trial output/design/dual_test --export-review-videos
```

The audit `status` describes the timeline checks; `video_export_status` reports the optional encoding result separately. `--prepare-only` writes configs and `--harness-only` creates no SimWAM frames to export.

In the Harness branch, start with `development_outcome.json` for termination and progress, `ws_run/episode.json` for the world-state and action timeline, and `ws_run/ego_model_calls/` for the reference policy's decisions and executor feedback. Harness Ego operates on the current privileged simulator state, navigation and short-horizon motion forecasts, whereas standard five-camera benchmark policies receive only synchronized camera observations and ego proprioception.

## External model environments

The repository contains the orchestration code, worker adapters and configuration templates. Install model source, environments and checkpoints separately. The templates use the original inference settings and `${...}` placeholders for the deployment paths. Copy a template to give a worker a different interpreter or to set local CUDA and cache directories. Keep `model_root` and interpreter paths absolute.

### Single-view

- Set `DRIVEVERSE_DEVELOPMENT_ROOT` to the directory containing `repos/simwam/official`, `repos/omnidreams`, `envs/simwam`, `envs/omnidreams` and the `weights/` layout referenced by the templates and the adapter. The SimWAM adapter uses the official Waymo implementation at revision `1433ee7e06a62bd8b89da74455df0d82bda7b726`.
- `closed_loop/model_adapters/` contains the DriveVerse OmniDreams loader, SimWAM observation filter, trajectory controller and inference adapter taken from the single-view deployment. Older installations can set `settings.pipeline_root` explicitly to keep using their installed tracker.
- Set `DRIVEVERSE_OMNIDREAM_CPATH` to the Python include directory for the OmniDreams worker. Review the CUDA toolkit and architecture settings in both templates for the chosen GPU. The GPU recipe inherits the archived deployment settings. CPU smoke and Harness-only mode do not load these environments.
- The OmniDreams config loads `closed_loop.model_adapters.omnidreams:load_model`. The policy config loads the SimWAM Waymo RL checkpoint. Both model processes have isolated Python environments. `--prepare-only` saves branch settings without model calls and keeps adapter environment placeholders symbolic.

SimWAM also uses `weights/simwam/waymo_dataset_stats.json`, the fixed text embedding listed in `closed_loop/model_adapters/simwam.py`, and `weights/Wan2.2_VAE.pth`. Put the embedding in `weights/simwam/text_embeds_cache/`. The OmniDreams template lists its checkpoint, VAE, decoder and text encoder paths.

### Multi-view

**OpenDWM (Waymo 5-camera):** Set `DRIVEVERSE_OPENDWM_ROOT` to an installed OpenDWM working directory. The adapter looks for `repos/OpenDWM/src` and `.venv/bin/python` under that directory. Use `world_model.settings.python` in your copy of [`deployment.example.json`](../configs/deployment.example.json) if the environment is elsewhere. The default [`opendwm_scene.example.json`](../configs/opendwm_scene.example.json) names the SD 3.5 Medium base and matching OpenDWM checkpoint. Use `world_model.settings.config` to point to a copy with your installed asset paths. Keep the configuration and checkpoint fixed across cases in an evaluation run.

**DriveForge-PAV-AR (PhysicalAI-AV 5-camera causal streaming):** DriveVerse integrates [DriveForge](https://github.com/linghaiCTL/DriveForge) (`DriveForge-PAV-AR`, 4-step chunk-causal autoregressive diffusion with persistent KV-cache reuse and native terrain-aware World-Scenario rendering) as a built-in `driveforge` world-model adapter (`model_adapters/driveforge_multiview.py`, `model_adapters/driveforge_worker.py`). Set `DRIVEFORGE_ROOT`, `DRIVEFORGE_CHECKPOINT` (pointing to `pav_ar/model.safetensors` from `Magnefic/DriveForge`), `DRIVEFORGE_AUX_DIR` (containing `Wan2.2_VAE.pth`, `models_t5_umt5-xxl-enc-bf16.pth`, and `google/umt5-xxl`), and `DRIVEFORGE_PYTHON`. Prepare a PAV case with `python -m tools.build_pav_case --pav-dir <pav_clip> --out <out_dir>`, generate a design via `driveverse design`, and evaluate in closed loop using [`configs/driveforge_pav_ar.example.json`](../configs/driveforge_pav_ar.example.json). Both native Wan2.2 VAE (`"decoder": "native"`) and streaming `TAEW2.2-Super` (`"decoder": "super"`) decoding are supported.

A case manifest should include `id`, `active: true`, `source_episode` and `multiview_camera_profile`. The last two paths may be relative to the manifest. The episode's bundle and composition paths can be relative to the episode file. The camera profile contains `camera_order` and `calibration` for each view. Each entry has the native image size, `intrin`, `extrin` and a first-frame `rgb` path, which can be relative to the profile. OpenDWM also reads `crossview_mask`. The CPU smoke command writes an example manifest and five-camera profile in `fixture/`. For a benchmark data bundle, use `--data-root` and `--case-id`. Use `--case-manifest` for a standalone fixture or an existing manifest outside the bundle layout.

A policy JSON describes a Python factory using `{"factory": "module:create_policy", "settings": {}}`. The returned policy implements `reset(metadata)`, `act(observation)` and `close()`. The action uses `driving.action.v1` and the current `observation_id`. See the [plugin guide](plugins.md) for waypoint, HTTP, VLM and Python integration. The five-view interface provides synchronized images and calibration, Ego state and navigation. Actor state is routed to the renderer and Actors.

The evaluation writes `run_request.json`, executed trajectories, `result.json` and `scoring_input.json`. Inspect the result's `purpose`, collision, progress and Actor protocol when comparing runs. Use [offline scoring](paper_scores.md) to calculate the paper metrics from a completed evaluation and its paired reference. The geometry smoke output has `purpose: integration_smoke`.

### Native Actor cases

The saved Actor composition identifies cases that use native HarnessDrive control. For a geometry diagnostic, use recorded Actors; the input bundle supplies each case's original, checksum-verified dynamics module. To run those cases with `actor.mode: online`, the default loader uses `source/vendor/harnessdrive/{project,skills}` directly. No extra setup is needed for these paths. To use a different kit installation, override the defaults:

```bash
export DRIVEVERSE_NATIVE_ACTOR_PROJECT=/path/to/harnessdrive-actor/project
export DRIVEVERSE_NATIVE_ACTOR_SKILLS=/path/to/harnessdrive-actor/skills
```

The kit provides the original candidate search, dynamics, prompts, skills and decision schema. Both the ordinary and native online Actor clients use the model and endpoint role selected in the deployment; this is separate from your Ego policy endpoint. `evaluate --check` checks the kit files for the case without calling the endpoints. Cases with ordinary Actors use the bundled runtime and do not need the kit.

To run the Actor behavior tests on the distributed case, set `DRIVEVERSE_BENCHMARK_ROOT` to `../data` (from `source/`), then run `python -m unittest discover -s tests -p test_benchmark_online_actors.py -v`. These tests substitute a reactive decision function for the model endpoint and run the released traffic simulator.
