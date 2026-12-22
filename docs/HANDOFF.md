# Handoff

Read this first, then `functional_spec.md` and `TODO.md`.

## State (22 December 2026)

<!-- STATE -->
- Increments 1–6 written: data pipeline, evaluator, popularity, Item-kNN, DAE, BPR-MF, Mult-VAE, β study, experiment suite (plots, latency, size), notebook, CLI. All required models exist.
- 35 tests pass. The notebook runs top to bottom on synthetic data on CPU; **its GPU path has not been run**. The CLI chain runs end to end on synthetic data.
- **Not yet run on real MovieLens** (GroupLens was not reachable from the development workspace), so there are no results.
- Next: run the README commands on ML-1M and check `summary.json`; then tune on validation (T10) and run the notebook or `run_experiments.py` (T11, T12). Then increment 7: documentation, report, slides.
- Speed check on random data of ML-1M size (2 CPU cores): about 1 s per epoch for DAE and BPR-MF.
- Mult-VAE on random ML-1M-sized data (1 CPU core): about 2 s training plus 2 s validation per epoch.

Known limitations:
- A movie the user rated below 4 is not a positive, so it can still be recommended.
- DAE, BPR-MF and Mult-VAE defaults are untuned.
- The beta study and comparison use one seed.
- Reusing runs compares settings, not code: retrain after code changes.
- Item-kNN builds a dense item × item matrix; check memory before using ML-10M.
<!-- /STATE -->

## How we work: one increment at a time

1. Pick the next tasks in `TODO.md`; check the matching requirement in the spec.
2. Write the code and its tests.
3. Run `pytest -q`; run the affected CLI command.
4. Tick a task only when its "Done when" condition is met.
5. Update the State section here and commit.

If code and spec disagree, fix one of them in the same commit.

## Rules that must not be broken

- Models train and take input from the train split only.
- Choose configurations on validation. Run test once, at the end.
- All models use the same split, candidate policy and metric code.
- No invented results. Synthetic-data output is never reported as a result.
- No data or checkpoints in Git.

## Environment

Python 3.12 or later; developed on 3.13. Versions are pinned in `requirements.txt`; set up with `python scripts/setup_venv.py`.
Colab uses `requirements-colab.txt`.
The commits use a placeholder author; set your own name and e-mail with `git config`.

## Repository map

| Path | Content |
|---|---|
| `configs/default.yaml` | all experimental settings |
| `src/recsys/data/` | download, parsing, filtering, split, sparse data |
| `src/recsys/models/` | popularity, Item-kNN, BPR-MF, DAE, Mult-VAE |
| `src/recsys/training/` | losses, β schedule, negative sampling, shared training loop, checkpoints |
| `src/recsys/experiments.py` | suite, run reuse, β study, latency and size |
| `src/recsys/visualization/` | figures |
| `notebooks/` | step-by-step notebook for Colab or local use |
| `src/recsys/evaluation/` | metrics and evaluator |
| `src/recsys/recommendation/` | top-N for one user |
| `scripts/` | command-line entry points |
| `tests/` | offline tests on synthetic data |
