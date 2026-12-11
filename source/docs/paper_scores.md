# Offline benchmark scores

Score saved five-camera evaluations on CPU. The scorer implements the Table 1 metrics using the archived Table 2 protocol (`driveverse.paper-top90.20261115`). Evaluation writes `result.json` and `scoring_input.json`: executed Ego samples at the native simulation clock and the other participant's positions around first Ego contact. Scoring reads those files and the matching Harness reference from the data bundle. It does not load a policy, a renderer or a checkpoint.

```bash
python -m driveverse score-run --run-dir output/one_case \
  --data-root "$DATA" --policy-id my_policy --out one_case.jsonl
```

For the same policy configuration, repeat `--run-dir` to produce one JSONL file with one row for each supplied case. An unreadable run, malformed record or duplicate case fails the command before it writes the file. Run the command separately for each policy configuration. For a complete policy run on Final90, pass the resulting rows to `score` (as separate files, one combined JSONL, or a directory containing only the scored `.jsonl` files):

```bash
python -m driveverse score --final90 --policy-id my_policy --runs scores
```

The benchmark `case_id` is carried through from `evaluate` to the sidecar and the JSONL output; use the same `--data-root` for evaluation and scoring. The `success` flag in `result.json` is a runtime outcome. Read the scored row for official benchmark success and its recorded progress threshold.

Use `--index` with your own case and policy IDs to aggregate a smaller cohort. `score-run` rejects smoke and geometry diagnostics, infrastructure errors, runs with a shortened horizon, and unbound or checksum-mismatched reference episodes. A geometry run can still be useful for checking the policy interface and scene setup.

## What is measured

| Metric | Rollout rule |
| --- | --- |
| SR | No Ego contact, the prescribed horizon or explicit route completion reached, and executed route progress after policy takeover at least the case's archived minimum. |
| CR / IV | Ego contact only. IV is the magnitude of the difference between Ego and the other participant's 2D velocities on the native interval containing the first contact. If contact is exactly on a timestamp, use the preceding interval. |
| C | Differentiate executed velocity and unwrapped heading at native timestamps. Resample at 20 Hz and apply a Savitzky–Golay filter (7 samples, order 2) per complete 20-sample block. The [implementation](../closed_loop/evaluation/rollout_scoring.py) lists the six strict acceleration, angular motion and jerk bounds. Drop any incomplete block. |
| E | Divide executed route progress by paired Harness progress over the same interval and clip to [0, 1]. Interpolate between recorded timestamps. Use only the overlapping policy and reference time range; never extend the reference by extrapolation. |
| OS | Average `100 × success × (0.5 × C + 0.5 × E)` across all cases. |

The quality window starts at the recorded handoff (or the first policy receipt if no warm handoff was logged). It ends at the earliest of the prescribed horizon, the final sample and first Ego contact. Comfort excludes the sample at contact; E uses the contact time as an upper bound. If Ego contact occurs before any policy decision, the rollout counts as a pipeline collision with SR and OS contributions of zero, and C and E are unavailable. A run without a complete comfort block or without positive reference progress has the corresponding metric marked unavailable. `score` reports the available denominators and refuses to compute OS for a successful rollout missing either quality metric.

The released scoring implementation has been verified offline against all 720 Table 2 rollouts.

## Try aggregation with synthetic inputs

```bash
python -m driveverse score --index examples/fixtures/scoring/index.json \
  --runs examples/fixtures/scoring/runs.jsonl
```

The example contains one collision, one successful run and one collision-free run with insufficient progress. The expected summary is `SR=33.33…`, `CR=33.33…`, `IV=10`, `C=70`, `E=36.66…`, `OS=28.33…`.

The index (`driveverse.score-index.v1`) lists ordered, unique `case_ids` and `policy_ids`. Each JSONL line (`driveverse.scored-rollout.v1`) supplies one row per pair and the fields below.

| Field | Meaning |
| --- | --- |
| `case_id`, `policy_id`, `status` | Stable case and configuration IDs; `completed` means the run was evaluated, including early termination for contact. Keep execution errors separate. |
| `success`, `collision` | Official per-episode booleans. A collision-free run can still fail the progress criterion. |
| `start_s`, `end_s`, `progress_m` | Interval used for efficiency when available and measured route progress in meters, or `null` progress if there is no measurable efficiency interval. The controlled progress used for success is recorded separately by `score-run`. |
| `reference_progress_m` | Canonical reference progress over that same interval; use `null` if the official protocol defines this E value as unavailable. Keep the reference episode ID and checksum with your run. |
| `impact_velocity_mps` | 2D relative speed at first Ego contact; `null` for a non-collision run. Keep the contact timestamp and both velocity vectors for validation when available. |
| `comfort` | Official per-run comfortable fraction in [0, 1], or `null` if unavailable. Keep the underlying sample counts and threshold/config version for validation. |

The tool rejects missing, duplicate, unexpected and unevaluated pairs to keep the declared denominator. IV is averaged over collision rollouts; E is clipped per run before averaging. Additional fields such as the `scoring` block from `score-run` are preserved in the JSONL evidence and ignored by the aggregator.

To inspect the denominator from a saved reference episode independently of the models:

```bash
python -m driveverse reference-progress --episode /path/to/reference/episode.json \
  --start-s 0 --end-s 4
```

Use the scored run's efficiency interval and bound reference. This inspection command uses exact timestamps by default. Pass `--interpolate` for the same linear interpolation used by `score-run`.

The included `data/results/` directory contains 720 scored rows. Run `python -m driveverse score --index ../data/results/score_index.json --runs ../data/results/scored_rollouts.jsonl` to reproduce Table 2 without downloading images or checkpoints.
