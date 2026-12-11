# Final90 scored rollouts

Eight evaluated policy configurations on the same 90 cases, 720 scored records. `policy_names.json` maps IDs to the labels in the archived results. `scored_rollouts.jsonl` contains the actual per-run scoring inputs to the aggregator, not camera frames, raw model responses, or full simulator logs. Null metrics are unavailable, not zero.

From `source/`, run `python -m driveverse score --index ../data/results/score_index.json --runs ../data/results/scored_rollouts.jsonl --out table2.json`. Compare the six metrics and their denominators to the distributed `table2.json`.
