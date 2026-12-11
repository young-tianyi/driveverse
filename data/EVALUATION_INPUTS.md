# Final90 evaluation inputs

The 90 Final90 input packs (`cases/`) and reference rollouts (`references/`) are hosted on Hugging Face at [`Young857/DriveVerse-Final90`](https://huggingface.co/datasets/Young857/DriveVerse-Final90). Extract them into `data/` and pass `--data-root ../data` from `source/`. See [the data guide](../source/docs/benchmark_data.md) for the directory layout and `coverage.json` for case IDs. The 30 cases with native online Actors use `source/vendor/harnessdrive/`. Learned evaluation also requires an Ego policy, a world model and an online Actor service.

Keep `shared/native/` in place: the case manifests bind their dynamics file by path and SHA-256. Preserve the upstream Waymo Open Dataset and HarnessDrive license terms when using these inputs.
