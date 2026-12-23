# Project 11: Denoising Autoencoder / Mult-VAE for Collaborative Filtering

Ferhat Abbas University, Sétif 1 · 4th year Ingénieur IA · Machine Learning, Recommendation Systems 2026–2027

**Group 1:** Mansouri Nour El Houda Serine (leader), Benhah Yahia

**Available now:** data pipeline, popularity (sanity check), Item-kNN, BPR-MF, DAE, Mult-VAE, β-annealing study, experiment suite with plots, latency and size, notebook (CPU or GPU), evaluation, recommendations.
**Drafted:** final report. **Not yet written:** technical documentation, slides. See [`docs/TODO.md`](docs/TODO.md).

Planning: [functional spec](docs/functional_spec.md) · [handoff](docs/HANDOFF.md) · [TODO](docs/TODO.md)

## Install

Needs Python 3.12 or later (on macOS, an Apple-silicon Mac). From the repository root:

```bash
python scripts/setup_venv.py                 # creates .venv, installs everything, adds a notebook kernel
python scripts/setup_venv.py --gpu           # Windows with an NVIDIA GPU (CUDA 13.2 build)
```

On Windows the plain PyTorch package is CPU only. On Linux it includes the GPU libraries and is a large download.
The CUDA 13 build needs a recent NVIDIA driver and does not support older cards; if the script ends with
`GPU: False`, train on Colab or on the CPU.
Then activate the environment:

```bash
source .venv/bin/activate          # Linux / macOS
.venv\Scripts\Activate.ps1         # Windows PowerShell
```

If PowerShell blocks activation, use `.venv\Scripts\python` in place of `python`.

| File | Used for |
|---|---|
| `requirements.txt` | pinned versions for scripts and tests |
| `requirements-notebook.txt` | the same plus Jupyter, for the notebook on your computer |
| `requirements-colab.txt` | lower bounds for Colab, which keeps its own PyTorch |

## Run

```bash
python scripts/download_data.py --dataset ml-1m
python scripts/prepare_data.py                       # add --force to rebuild
python scripts/train_bpr_mf.py
python scripts/train_dae.py
python scripts/train_multvae.py
python scripts/run_beta_study.py                     # four Mult-VAE runs, validation only
python scripts/evaluate.py --checkpoint outputs/runs/<bpr_mf-run>/best.pt outputs/runs/<dae-run>/best.pt outputs/runs/<multvae-run>/best.pt
python scripts/recommend.py --checkpoint outputs/runs/<any-run>/best.pt --user-id 1
```

`evaluate.py` uses the **validation** split. Add `--split test` only once, when all settings are frozen.
Every script accepts `--help`. Settings are in [`configs/default.yaml`](configs/default.yaml).

One command for training, the β study, the comparison table and the figures:

```bash
python scripts/run_experiments.py                    # add --reuse to keep finished runs
```

## Notebook

[`notebooks/project11_multvae_dae.ipynb`](notebooks/project11_multvae_dae.ipynb) goes through the project step by step.

- **Colab:** open the notebook, choose *Runtime → Change runtime type → T4 GPU*, run the cells in order
  and upload `project11-recsys.zip` when step 1 asks. Step 2 installs any missing library. Set `USE_DRIVE = True` to keep runs between sessions.
- **Local:** after `scripts/setup_venv.py`, run `python -m jupyter lab notebooks/project11_multvae_dae.ipynb` in the activated environment.

Scripts and notebook use the GPU when there is one (`device: auto`). CPU and GPU results differ slightly.

## Test

```bash
python -m pytest -q        # offline; uses small synthetic data
```

## Outputs

| Location | Content |
|---|---|
| `data/processed/` | split matrices, ID mappings, `summary.json` |
| `outputs/runs/dae-*/`, `bpr_mf-*/`, `multvae-*/` | `best.pt`, `history.csv`, `summary.json`, `config.yaml`, `environment.json` |
| `outputs/runs/beta-study-*/` | `beta_study.csv`: one row per β schedule |
| `outputs/runs/experiments-*/` | comparison table with size and latency, figures, configuration |
| `outputs/runs/evaluate-*/` | metric table (CSV) and configuration |

## How it fits together

1. `data/` turns ratings into a user × movie matrix: a 1 means the user rated the movie 4 or more.
2. Each user's latest movie is held out for test, the one before it for validation.
3. A model gets a user's training history and returns one score per movie.
4. `evaluation/` removes movies already seen, ranks the rest and checks whether the held-out movie is near the top.

The DAE hides half of a user's history at random during training and learns to rebuild all of it,
so it cannot simply copy its input.

BPR-MF learns a short list of numbers for each user and each movie. It trains on triples: a user, a movie
they liked and a random movie with no positive from them, and pushes the liked one to score higher.

Mult-VAE turns a history into a probability distribution (a mean and a variance) instead of one fixed
code, samples from it while training, and predicts a probability for every movie. Its loss has two parts:
how badly it explains the user's movies, plus β times how far the distribution is from a standard normal.
β starts at 0 and rises to 1 over 200 epochs, so the model learns to reconstruct before it is constrained.

## β study

| Condition | Schedule |
|---|---|
| E4 | linear 0 → 1 over 200 epochs |
| E5 | fixed β = 1 |
| E6 | linear over 100 epochs; linear to a cap of 0.2 over 200 epochs |

The best checkpoint may come from any epoch, so check `beta_at_best_epoch` before describing a result
as "annealed to 1". `final_ndcg@20` is the value at the last epoch. Edit `beta_study` in the config to
change the conditions. One seed only shows one run; repeat with `--seed` before trusting small gaps.

## Troubleshooting

| Message | Fix |
|---|---|
| `ratings.dat not found` | run the download script first |
| `Download failed` | download the zip in a browser and save it as `data/raw/ml-1m.zip` |
| `already holds processed data` | add `--force` |
| `different ID mappings` | the checkpoint was trained on other processed data; retrain |
| `CUDA was requested but is not available` | use `--device cpu` |
