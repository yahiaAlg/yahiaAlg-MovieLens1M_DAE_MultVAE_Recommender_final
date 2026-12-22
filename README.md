# Project 11: Denoising Autoencoder / Mult-VAE for Collaborative Filtering

Ferhat Abbas University, Sétif 1 · 4th year Ingénieur IA · Machine Learning, Recommendation Systems 2026–2027

**Group members:** _to be filled in_

**Available now:** data pipeline, popularity (sanity check), Item-kNN, DAE, evaluation, recommendations.
**Not yet written:** BPR-MF, Mult-VAE, plots. See [`docs/TODO.md`](docs/TODO.md).

Planning: [functional spec](docs/functional_spec.md) · [handoff](docs/HANDOFF.md) · [TODO](docs/TODO.md)

## Install

Needs Python 3.12 or later. Run from the repository root.

```bash
# Linux / macOS
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

```powershell
# Windows PowerShell
python -m venv .venv; .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

On Linux the default PyTorch wheel includes GPU libraries and is a large download.

## Run

```bash
python scripts/download_data.py --dataset ml-1m
python scripts/prepare_data.py                       # add --force to rebuild
python scripts/train_dae.py
python scripts/evaluate.py --checkpoint outputs/runs/<dae-run>/best.pt
python scripts/recommend.py --checkpoint outputs/runs/<dae-run>/best.pt --user-id 1
```

`evaluate.py` uses the **validation** split. Add `--split test` only once, when all settings are frozen.
Every script accepts `--help`. Settings are in [`configs/default.yaml`](configs/default.yaml).

## Test

```bash
python -m pytest -q        # offline; uses small synthetic data
```

## Outputs

| Location | Content |
|---|---|
| `data/processed/` | split matrices, ID mappings, `summary.json` |
| `outputs/runs/dae-*/` | `best.pt`, `history.csv`, `config.yaml`, `environment.json` |
| `outputs/runs/evaluate-*/` | metric table (CSV) and configuration |

## How it fits together

1. `data/` turns ratings into a user × movie matrix: a 1 means the user rated the movie 4 or more.
2. Each user's latest movie is held out for test, the one before it for validation.
3. A model gets a user's training history and returns one score per movie.
4. `evaluation/` removes movies already seen, ranks the rest and checks whether the held-out movie is near the top.

The DAE hides half of a user's history at random during training and learns to rebuild all of it,
so it cannot simply copy its input.

## Troubleshooting

| Message | Fix |
|---|---|
| `ratings.dat not found` | run the download script first |
| `Download failed` | download the zip in a browser and save it as `data/raw/ml-1m.zip` |
| `already holds processed data` | add `--force` |
| `different item mappings` | the checkpoint was trained on other processed data; retrain |
| `CUDA was requested but is not available` | use `--device cpu` |
