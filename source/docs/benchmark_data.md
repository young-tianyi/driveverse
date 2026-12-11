# Benchmark data and reference runs

The [Final90 index](../assets/benchmark/final90_index.json) fixes the ordered paper cohort. Each entry gives the stable `case_id`, Waymo segment and frame, title and event tags. The tags come from archived episode annotations and aid browsing; the design separately records the planned events. The repository contains the index and synthetic fixtures. The included designs, reference episodes and runtime assets use the layout below.

```bash
python -m driveverse cases
python -m driveverse cases --case-id 16cf578b0aba3d8ff2e1ace6
python -m driveverse cases --json --event vehicle.cross_traffic --event vehicle.hard_brake
```

The unified distribution puts designs and evaluation inputs under the same `data/cases/<case_id>/`, with the matching executed references in `data/references/`. From `source/`, pass `../data` to `--data-root`:

```bash
DATA=../data
python -m driveverse data-check --data-root "$DATA"
python -m driveverse cases --data-root "$DATA" --case-id 16cf578b0aba3d8ff2e1ace6
```

The first command verifies the design and reference files, including their checksums and the reference timeline. Add `--case-id` for a subset, or `--inputs` to also require and verify each runtime manifest, scene identity and all five calibrated first frames. `present_unchecked` means a case advertises inputs; it still needs `--inputs` to verify them.

The case directory supplies the starting scene and executable Actor setup for a new rollout. The world model generates views during evaluation using the simulated states and the five calibrated first frames. The archived Actor controls support recorded diagnostics. For online evaluation, Actors use the case's missions and respond to the tested Ego in the live simulation. To score an existing result, use `data/references/` and your saved run.

## Run a case

With `DATA=../data`, verify the local inputs on CPU:

```bash
CASE_ID=16cf578b0aba3d8ff2e1ace6
python -m driveverse evaluate --data-root "$DATA" --case-id "$CASE_ID" \
  --deployment configs/evaluation_cpu.json --check
```

Replace `--check` with `--out output/check` to run a diagnostic with recorded Actors and a geometry renderer. Use a [deployment profile with your own models](plugins.md) for a new multi-camera evaluation. If you only have the code, `python -m driveverse smoke --multiview-only --out output/smoke` generates a standalone synthetic `fixture/case.json`; pass it to `--case-manifest`.

| Path in the data bundle | Contents |
| --- | --- |
| `cases/<case_id>/case.json` | `id`, `active: true`, `source_episode`, `multiview_camera_profile`, and any recorded evaluation initialization or Ego impairment. Runtime paths are relative to the manifest. |
| `cases/<case_id>/inputs/` | Initial state, navigation, map and lane topology, calibrated camera profile, and matching first frames or their extraction locators and checksums. The five-view profile keeps native intrinsics, sensor-to-Ego transforms, image dimensions and camera order. |
| `cases/16cf578b0aba3d8ff2e1ace6/development/` | A prepared source for trying `design --check` on a real scene. See [scenario development](runtime.md#single-view-scenario-development). |
| `cases/<case_id>/design/` | `design.json` points to the initial design and its hash. There are 89 model plans and one original human design. The initial plan may come from a standalone file or a complete JSON object embedded in a run configuration. The executable Actor composition is supplied with runtime inputs. |
| `references/<case_id>/reference.json` | `driveverse.reference.v1` manifest with `case_id`, relative `episode`, `episode_sha256`, and metadata on policy, Actor protocol and acceptance. For official scoring, `paper_efficiency_binding` is `verified` and `paper_scoring` records the protocol, prescribed duration, minimum and full reference progress, and original episode SHA-256. `episode_sha256` verifies the distributed bytes; `archived_episode_sha256` records the original paper rollout checksum. |
| `references/<case_id>/episode.json` | Timestamped Ego state and actions, Actor states, control and mission records, and terminal evidence. Offline inspection reads these records directly. |

The evaluation seed episode carries relative paths to the initial bundle and Actor composition. A Waymo case with map-based background traffic also needs the source lane network and source history used by traffic initialization. An RGB visibility file may be referenced by `source_visibility_path` and `source_visibility_sha256` in the initial bundle. It preserves the annotations used by the scene without downloading a detector during evaluation. The runtime verifies scene identity using the saved hash.

The Final90 evaluation inputs and reference rollouts are hosted on Hugging Face at [`Young857/DriveVerse-Final90`](https://huggingface.co/datasets/Young857/DriveVerse-Final90) and build on scenes from the [Waymo Open Dataset](https://www.waymo.com/open/). Users must comply with the upstream [Waymo Open Dataset license terms](https://www.waymo.com/open/terms/). Scored policy results are included in `data/results/`; model checkpoints are obtained separately.

## Inspect the reference

```bash
python -m driveverse reference-progress --data-root "$DATA" --case-id "$CASE_ID" \
  --start-s 0 --end-s 4
```

The command verifies the episode checksum and returns route progress for the selected interval, along with the manifest's acceptance status and `paper_efficiency_binding`. Each manifest records the Actor protocol used for that reference rollout, and inspecting saved trajectories runs entirely offline without model endpoints or renderers.

See [offline scoring](paper_scores.md) to score your own rollouts.
