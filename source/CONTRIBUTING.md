# Contributing to DriveVerse

Use the Linux or WSL2 setup in the [README](README.md#start-on-cpu). Start with the [runtime map](docs/runtime.md) to find the relevant module. If you are integrating a policy or renderer, create a separate package and follow the [plugin guide](docs/plugins.md); the shared simulator does not need to import your model directly.

Before submitting a code change, run the relevant tests and quickstarts:

```bash
python -m unittest discover -s tests
python -m driveverse smoke --out output/smoke
python -m driveverse score --index examples/fixtures/scoring/index.json \
  --runs examples/fixtures/scoring/runs.jsonl
```

For a runtime fix, include a case ID or a small fixture, the command used, the expected outcome, and whether you tested geometry or learned rendering. For a scoring change, describe the affected metric and denominator. Do not include API credentials, weight files, videos, or private evaluation logs. Report data or replay issues with the release version, case ID and relevant manifest checksums.
