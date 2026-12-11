# Bring your own models to multi-camera evaluation

Start with an existing `case.json` and copy [`configs/deployment.example.json`](../configs/deployment.example.json). `driveverse evaluate` owns the feedback loop, Actor mission schedule, physics and outcome metrics. Change backends in the profile to evaluate the same case with another policy or renderer.

| Profile field | Options |
| --- | --- |
| `policy` | `trajectory` for models that predict waypoints, `http` for a policy service returning controls, `vlm` for an OpenAI-compatible vision model, `constant` for an interface check, or your Python factory for full control. |
| `world_model` | `opendwm` for the standard five Waymo views, `driveforge` for causal 5-camera DriveForge-PAV-AR streaming, `geometry` for an interface check, or your Python factory. |
| `actor` | `online` by default, using the original Actor model and `DRIVING` endpoint prefix. Optional `model` and `config_prefix` select a different Actor VLM and endpoint together. `recorded` explicitly replays saved Actor controls for diagnostics. |
| `views` | Optional ordered camera IDs, defaulting to `side_left`, `front_left`, `front`, `front_right`, `side_right`. A custom rig requires matching case calibration, first frames and adapter support. |

The profile schema is `driveverse.evaluation.v1`. Each adapter field accepts a built-in name, an inline object with `adapter` or `factory` and optional `settings`, or a path to an adapter JSON relative to the profile. `${CONFIG_DIR}` is the directory containing the JSON that uses it. `${PROJECT_ROOT}`, `${PYTHON}` and `${ENV_VAR}` also work. Existing `--policy-config`, `--world-model-config`, `--actor-config`, `--actor-mode` and `--timing-config` remain available.

## Configure services

The example uses `DRIVING_POLICY_URL` for the Ego policy service, `DRIVEVERSE_OPENDWM_ROOT` for the installed renderer, and `DV_ACTOR` as the online Actor endpoint prefix. Set `DV_ACTOR_BASE_URL`, `DV_ACTOR_API_KEY` and `DV_ACTOR_API_FORMAT` (`chat` or `responses`) in the process environment. Set the Actor model name in the profile. `_API_PATH` and `_RESPONSE_FORMAT=omit` are available for compatible gateways that need them. Keep credentials out of tracked JSON files.

To use a vision model directly for Ego decisions, replace `policy` in the profile with the following object and set the corresponding `DV_EGO_*` variables. Ego and Actor can use separate endpoints and model names.

```json
{
  "adapter": "vlm",
  "settings": {"model": "your-vision-model", "config_prefix": "DV_EGO"}
}
```

For the `http` option, your service implements `POST /reset` with `{"interface": ...}` and `POST /act` with `{"observation": ...}`. Return JSON from both endpoints. Each observation carries a base64 image and its format, calibration and timestamp for every camera. Return an action directly or as `{"action": ...}`. The service handles its own model prompts, tensor conversion or output decoding. Use one service instance per active rollout if it stores session state. See [`examples/http_policy_agent.py`](../examples/http_policy_agent.py) for the request adapter.

For OpenDWM, follow the [worker and checkpoint setup](runtime.md#multi-view). Its built-in recipe uses the Waymo five-camera order and the full-block timing. For a custom installation, use absolute paths or `${CONFIG_DIR}` for `world_model.settings.python` and `world_model.settings.config`.

## Try an HTTP policy and a custom renderer on CPU

In one terminal, start the [example policy service](../examples/policy_service.py) from the checkout:

```bash
python -m examples.policy_service --port 8767
```

In another terminal, reuse `output/smoke/fixture/case.json` from the [CPU quickstart](../README.md#start-on-cpu):

```bash
export DRIVING_POLICY_URL=http://127.0.0.1:8767
python -m driveverse evaluate --case-manifest output/smoke/fixture/case.json \
  --deployment configs/evaluation_http_cpu.json --check
python -m driveverse evaluate --case-manifest output/smoke/fixture/case.json \
  --deployment configs/evaluation_http_cpu.json --out output/http_cpu
```

`--check` only validates local assets and imports. The second command sends real observations to the service, executes the returned controls, and feeds back views from the [example Python world model](../examples/world_model.py). It writes `result.json` with `status: completed` and `purpose: integration_smoke`. Stop the service with Ctrl+C. This example uses recorded Actor controls and geometry, and needs no keys or weights.

## Connect a waypoint model

If your model predicts a future trajectory, your package only needs a factory and an object with `predict(request)`. The [`trajectory_planner.py`](../examples/trajectory_planner.py) example runs without weights. Replace its `predict` body with your model's preprocessing, inference and output conversion. You can initialize the model once in the factory; `reset(metadata)` and `close()` are optional for per-episode state and resource cleanup.

```json
{
  "adapter": "trajectory",
  "settings": {
    "planner_factory": "my_policy:create_planner",
    "planner_settings": {"checkpoint": "${CONFIG_DIR}/weights/policy.pt"},
    "camera_order": ["front_left", "front", "front_right"],
    "camera_history_frames": 4,
    "ego_history_samples": 16,
    "lookahead_s": 0.75
  }
}
```

`camera_order` selects and orders the model's input cameras from the existing evaluation rig. Omit it to consume all evaluation views in order. This does not change which cameras the world model renders.

The `driveverse.trajectory-request.v1` request contains:

| Field | Meaning |
| --- | --- |
| `time_s`, `observation_id`, `control_period_s` | Current simulation time, ID and action interval. |
| `camera_order`, `views` | Explicit order and metadata by camera ID: `image_path`, `time_s`, `intrinsics` and `sensor_to_ego`. Read the image from the path; preprocessing and tensor layout stay in the model. A frozen sensor also exposes `image_capture_time_s`. |
| `ego`, `navigation` | Current Ego speed, pose, route station and lateral offset; navigation points in the Ego frame. No Actor state or Director plan. |
| `camera_history`, `ego_history` | Earlier observed frames (`time_s`, `views`) and executed Ego samples (`time_s`, `ego`), oldest first. Limits are independent sample counts, both default to zero. Use timestamps to sample at the model's rate. The histories start empty at `t=0`; the adapter does not invent pre-roll. A model that needs pre-roll on the first decision must supply its recorded inputs separately or implement its warm-up in a custom adapter. |

Return `{"waypoints": [{"time_s": 0.5, "x_m": 3.0, "y_m": 0.1}, {"time_s": 1.0, "x_m": 6.0, "y_m": 0.2}]}`. Times are positive offsets from the **current** observation and strictly increasing; coordinates are finite meters in the **current Ego frame**, x forward and y left. The adapter interpolates from the origin to the configured lookahead (or uses the last waypoint if the plan is shorter). It computes acceleration from forward displacement and current speed and uses lateral displacement per second as a lateral intent. Commands are clamped to the simulator limits and apply only for the current decision interval.

The default controller is a convenience for integration. It approximates Ego-frame lateral motion as route-relative intent, so it can differ from dedicated trackers on bends or when the car is angled relative to the route. For exact paper reproduction or a model with its own controller, use the full Python adapter or HTTP action interface and keep the original preprocessing, timing and trajectory tracker.

## Load your Python adapter

Install your adapter package into the environment that runs `driveverse`. Use a factory that receives one settings dictionary.

```json
{
  "factory": "my_policy:create_policy",
  "settings": {"checkpoint": "${CONFIG_DIR}/weights/policy.pt"}
}
```

Use the same shape in `world_model` with your renderer factory. The factory can call a local library, a separate worker process or a remote model service.

| Adapter | Contract |
| --- | --- |
| Ego policy | `reset(metadata)`, `act(observation)`, `close()`. `MultiViewObservation` contains `observation_id`, `time_s`, `control_period_s`, `ego`, `navigation` and calibrated `views` keyed by camera ID. |
| World model | `reset(metadata)`, `generate(executed_states, cameras)`, `close()`. Reset metadata includes the initial bundle, case camera profile and source first frames. Generate from executed states and return a calibrated `MultiViewObservation` at the current time. |
| Temporal world model | Set `block_mode = True` and a positive `camera_period_s`. Implement `generate_block(executed_states, cameras)` and `next_control_period_s()`. Return frames in increasing time order, ending at the last executed state. The runner uses the endpoint for Ego's next decision. |

For example, put the following in `my_policy.py` at the repository root to test the Python factory interface. Replace zero acceleration and lateral speed with your model's outputs.

```python
class Policy:
    def reset(self, metadata):
        pass

    def act(self, observation):
        return {
            "schema_version": "driving.action.v1",
            "observation_id": observation.observation_id,
            "valid_for_s": observation.control_period_s,
            "acceleration_mps2": 0.0,
            "lateral_speed_mps": 0.0,
        }

    def close(self):
        pass


def create_policy(settings):
    return Policy()
```

The runner calls the renderer at time zero. Use the calibrated `source_first_frames` in `reset` metadata to initialize a learned renderer and provide its first observation. Each returned view must have a readable `image_path`, `time_s` equal to the observation time, `intrinsics` and `sensor_to_ego`. Camera IDs come from the deployment and the case profile. A renderer can implement `configure_cameras(cameras)` to update calibration when it changes resolution. Keep the renderer's history in the adapter and reset it between episodes. Mark diagnostic renderers with `generated = False`; a learned renderer can report `generated = True`. The [Python contracts](../benchmark_interfaces.py) and [factory example](../examples/world_model.py) show the expected objects.

The simulator fills Ego state and navigation independently of the renderer. Policies can optionally receive new camera frames through `observe_camera(time_s, views)` and executed Ego samples through `observe_executed_ego(time_s, ego)`. These hooks can support faster camera sampling than the policy decision clock. To reproduce a temporal deployment, also preserve the model's source-frame handling, frame spacing and block boundaries.

## Verify and run

```bash
python -m driveverse evaluate --case-manifest /path/to/case.json \
  --deployment configs/my-evaluation.json --check
python -m driveverse evaluate --case-manifest /path/to/case.json \
  --deployment configs/my-evaluation.json --out output/evaluation
```

`--check` verifies local case paths, camera calibration and first-frame paths, factory imports, explicit API settings and the standard local OpenDWM assets. Factories are imported but not called. Use a short run with `--duration-s` to verify endpoint behavior and model compatibility. Use `configs/evaluation_cpu.json` with the README's synthetic fixture for an offline integration check. Geometry runs through the profile are labelled `integration_smoke` in `result.json`.
