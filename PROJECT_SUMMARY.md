# Project 11 summary (as of 23 December 2026)

Denoising autoencoder / Mult-VAE for collaborative filtering on MovieLens 1M.
Group 1: Mansouri Nour El Houda Serine (leader), Benhah Yahia. Prof. A. Moussaoui, Ferhat Abbas University, Sétif 1.

## What exists
- Code: data pipeline, popularity, Item-kNN, BPR-MF, DAE, Mult-VAE, β study, evaluation, recommendation CLI, notebook, tests.
- Real runs on Colab GPU, 22 December, seed 42 (`outputs/runs/`).
- Final report draft in `docs/` (.docx, 15 pages when converted with LibreOffice; course range 15–20).

## Data and protocol
Ratings of 4 or more are positives; at least 5 per user and movie: 6,034 users, 3,125 movies.
Chronological leave-one-out, full-catalogue ranking.

## Test results
| Model | Recall@10 | Recall@20 | Recall@50 | nDCG@20 |
|---|---|---|---|---|
| Popularity (sanity) | 0.0393 | 0.0679 | 0.1291 | 0.0265 |
| Item-kNN | 0.0670 | 0.1180 | 0.2285 | 0.0454 |
| BPR-MF | 0.0686 | 0.1248 | 0.2377 | 0.0470 |
| Mult-VAE (default) | 0.0719 | 0.1255 | 0.2552 | 0.0486 |
| DAE | 0.0810 | 0.1430 | 0.2836 | 0.0559 |

β study (validation nDCG@20): capped at 0.2: 0.0623; linear to 1 over 200 epochs: 0.0590; fixed 1: 0.0566; linear over 100: 0.0556.

## Say these honestly
- One seed; no hyperparameter search apart from the β study.
- The capped Mult-VAE was not evaluated on test.
- Test has been looked at once; later tuning is judged on validation.

## Still open
- Run the checkpoint 2 demo on real MovieLens (materials are in `checkpoint1/`, `checkpoint2/`).
- Confirm the proposed task split.
- Technical documentation (8–12 pages).
- Defense slides (10–15) and rehearsal.
- README run from a clean environment; set the real Git author.
