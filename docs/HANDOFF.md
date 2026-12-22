# Handoff

Read this first, then `functional_spec.md` and `TODO.md`.

## State (22 December 2026)

<!-- STATE -->
- Increments 1–3 written: data pipeline, evaluator, popularity, Item-kNN, DAE, CLI.
- 18 tests pass. The CLI chain runs end to end on synthetic data.
- **Not yet run on real MovieLens** (GroupLens was not reachable from the development workspace), so there are no results.
- Next: run the README commands on ML-1M and check `summary.json`; then BPR-MF (T08) and Mult-VAE (T09).

Known limitations:
- A movie the user rated below 4 is not a positive, so it can still be recommended.
- The DAE's defaults (`negative_weight`, corruption, hidden size) are untuned.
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

Python 3.12 or later; developed on 3.13. Versions are pinned in `requirements.txt`.
The commits use a placeholder author; set your own name and e-mail with `git config`.

## Repository map

| Path | Content |
|---|---|
| `configs/default.yaml` | all experimental settings |
| `src/recsys/data/` | download, parsing, filtering, split, sparse data |
| `src/recsys/models/` | popularity, Item-kNN, DAE |
| `src/recsys/training/` | losses and training loop |
| `src/recsys/evaluation/` | metrics and evaluator |
| `src/recsys/recommendation/` | top-N for one user |
| `scripts/` | command-line entry points |
| `tests/` | offline tests on synthetic data |
