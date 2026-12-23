# Checkpoint 2 live demo

Do the setup the day before. Use the folder from `project11-handoff.zip`: a Git clone does not contain the checkpoints (`outputs/` is ignored).

## Setup (once, needs internet)

```bash
python scripts/setup_venv.py
source .venv/bin/activate            # Windows PowerShell: .venv\Scripts\Activate.ps1
python scripts/download_data.py --dataset ml-1m
python scripts/prepare_data.py
```

The summary printed by the last command should give 6,034 users and 3,125 movies.

## Demo

```bash
python checkpoint2/demo.py --user-id 1
```

It prints a sample of the user's liked movies, the top 10 of BPR-MF and of the DAE, and where each model ranks the movie held out for validation. Try a few user IDs beforehand and pick one whose history is easy to talk about. One user is an illustration, not evidence that a model is better; the results table is the evidence.

One model at a time:

```bash
python scripts/recommend.py --checkpoint outputs/runs/dae-20261222-232831-803892/best.pt --user-id 1
```

## If the live demo fails

Save the output when it works and show that file:

```bash
python checkpoint2/demo.py --user-id 1 > checkpoint2/demo_output.txt
```

Also keep `results/comparison.png` and `results/learning_curves.png` open.

## What has been checked

On 23 December the 35 tests passed and `demo.py` ran on CPU with stand-in data built from the checkpoints' ID lists. It has **not** been run on real MovieLens since training, so do the setup and one run before presenting.

| Error | Meaning |
|---|---|
| `No processed data` | run `prepare_data.py` |
| `different ID mappings` | the prepared data differs from the training data; check `configs/default.yaml` is unchanged |
