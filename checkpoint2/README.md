# Checkpoint 2: preliminary functional version

Course date: **22 December 2026**. Requirement: a demonstration with at least one baseline and one advanced model.

Status: slides made (7), demo script and notes written. The demo has not been run on real MovieLens.

- Slides: Preliminary-functional-version.pptx
- `demo.py`, `demo.md`: the live demo
- `speaker_notes.md`, `questions.md`

`results/` holds copies of the tables and figures from the 22 December Colab run (seed 42).

Suggested demo pair: BPR-MF (baseline) and DAE (advanced), both loadable by `scripts/recommend.py`.

| Role                                        | Checkpoint                                            |
| ------------------------------------------- | ----------------------------------------------------- |
| BPR-MF                                      | `outputs/runs/bpr_mf-20261222-232717-814210/best.pt`  |
| DAE                                         | `outputs/runs/dae-20261222-232831-803892/best.pt`     |
| Mult-VAE, default                           | `outputs/runs/multvae-20261222-232944-405797/best.pt` |
| Mult-VAE, β capped at 0.2 (validation only) | `outputs/runs/multvae-20261222-233351-584638/best.pt` |
