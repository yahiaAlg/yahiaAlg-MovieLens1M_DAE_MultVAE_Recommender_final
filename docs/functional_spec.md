# Functional Specification: Project 11, Denoising Autoencoder / Mult-VAE

Version 0.1, 22 December 2026. Requirement source: [`source_requirements.md`](source_requirements.md) (cited as "§n").

## 1. Purpose

Recommend movies a user has not yet interacted with, using only the implicit feedback of all users (collaborative filtering, top-N). Compare neural models (DAE, Mult-VAE) with Item-kNN and BPR-MF on Recall@K and nDCG@K.

## 2. Scope

| Item | Level | Increment |
|---|---|---|
| Data pipeline, frozen split | Required | 1 |
| Evaluator, popularity (sanity only), Item-kNN | Required | 2 |
| DAE | Required | 3 |
| BPR-MF | Required | 4 |
| Mult-VAE and β-annealing study | Required | 5 |
| Experiment suite, plots, latency and size | Required | 6 |
| Technical doc, report, slides, demo | Required | 7 |
| Gaussian likelihood, genre side information, t-SNE | Optional | after 6 |

Out of scope: rating prediction (so no RMSE), online serving, cold-start users with no history.

Checkpoint 2 minimum (§10): one baseline plus one advanced model, met by increments 1 to 3.

## 3. Functional requirements

| ID | The system shall | Accepted when |
|---|---|---|
| FR-01 | download `ml-1m` or `ml-10m`, verify and extract it; skip if present unless `--force` | a corrupt or unsafe archive is rejected with a clear error |
| FR-02 | parse ratings and movie metadata and validate the schema | malformed rows raise an error naming the file |
| FR-03 | convert ratings to positives with `rating >= threshold` (default 4.0) | below, equal and above are tested |
| FR-04 | apply an iterative k-core filter (default 5 per user and per item) | every remaining user and item meets the minimum |
| FR-05 | map external IDs to contiguous indices, in both directions, and save the maps | round trip is exact |
| FR-06 | split each user chronologically: last = test, previous = validation, rest = train | no overlap; same input gives the same split |
| FR-07 | write a preprocessing summary (counts, removals, density) | `summary.json` exists |
| FR-08 | score all items through one model interface | every model runs in the same evaluator |
| FR-09 | rank the full catalogue, excluding seen items | no excluded item is ever recommended |
| FR-10 | report Recall@K and nDCG@K for K = 10, 20, 50 | hand-computed tests match |
| FR-11 | train the DAE with validation, early stopping and checkpoints | a reloaded checkpoint gives identical scores |
| FR-12 | train BPR-MF with sampled unobserved negatives | negatives are never training positives |
| FR-13 | train Mult-VAE with a logged, configurable β schedule, and with fixed β = 1 | β values appear in the history file |
| FR-14 | recommend top-N original movie IDs and titles for a user | seen movies never appear |

## 4. Non-functional requirements

- **Reproducible:** seeded; each run stores its configuration, history, metrics and environment.
- **No leakage:** validation and test events never enter training matrices or model input.
- **Memory:** interactions stay sparse; only minibatches become dense.
- **Testable offline:** tests use small synthetic data.
- **Clean code:** type hints, docstrings on every function and class, PEP 8.
- **Repository:** no dataset, processed data or checkpoints in Git.

## 5. Data and evaluation policy

1. Order: parse → threshold → k-core → split → ID maps (so users dropped by the split get no index).
2. Timestamp ties are broken by movie ID. MovieLens has many ties, so this must be fixed.
3. Users with fewer than 3 positives are excluded from the dataset and counted.
4. The catalogue is every item left after filtering.
5. All models train on **train only**, and their input history is train only, for both validation and test. This keeps models that cannot fold in new events (BPR-MF) comparable with those that can.
6. Candidates: validation excludes train; test excludes train and validation.
7. Equal scores are ordered by item index.
8. With one held-out item, Recall@K is a hit (0 or 1) and nDCG@K is `1 / log2(rank + 1)`.
9. Model selection uses validation nDCG@20. Test is run once, on the frozen configurations.

## 6. Model specifications

**Common interface:** `score(user_indices, history) -> array [batch, n_items]`, where `history` holds those users' training rows.

**Item-kNN.** Cosine similarity between binary item columns of the training matrix; keep the `k` most similar neighbours per item (default 100); a candidate's score is the sum of its similarities to the user's history.

**DAE.** `x → Bernoulli mask (training only) → L2 normalise → Linear(n, h) → tanh → Linear(h, n)`. Target: the uncorrupted `x`. Loss: binary cross-entropy on logits over all items, weight 1 for positives and `negative_weight` for unobserved items, summed over items and averaged over users. Unobserved items are not proven dislikes, which is why they get less weight.

**BPR-MF.** `score = p_u · q_i`; pairwise loss on (user, positive, sampled unobserved), with L2 regularisation. One negative per positive per epoch; the loss is a batch mean.

**Mult-VAE.** L2 normalise → dropout → `n → 600 → (μ 200, logvar 200)` → `z` → `200 → 600 → n`; tanh; multinomial negative log-likelihood + β·KL; posterior mean at inference. Dropout is standard inverted dropout (kept entries are rescaled). β = `min(beta_max, epoch / anneal_epochs)` with `epoch` starting at 0, so history row 1 has β = 0 and row 201 is the first with β = 1; `anneal_epochs: 0` means fixed β = `beta_max`. Early-stopping patience is counted from that first full-β epoch.

## 7. Decisions that resolve gaps or conflicts in the source

| # | Issue | Decision |
|---|---|---|
| D1 | §14.6 suggests dividing input by `log(1+n)` as the common setup. The reference approach is L2 normalisation. | Use L2 normalisation. |
| D2 | §22 YAML has `hidden_dims: [600, 200]` with `latent_dim: 200`, which adds an extra 200-unit layer. | `hidden_dims: [600]`, `latent_dim: 200`, matching the paper. |
| D3 | Anneal horizon 200 epochs with early stopping at patience 20 can stop while β is still small. | For Mult-VAE, early stopping starts only after annealing ends; the best checkpoint may come from any epoch. |
| D4 | The paper anneals over gradient updates and then fixes β at its best value; the course sheet says 0 → 1 over 200 epochs. | Follow the course sheet; treat a capped β as an extra ablation (E6). |
| D5 | "Count" feedback: MovieLens has at most one rating per user and movie. | Counts would equal the binary matrix, so E7 is dropped unless another dataset is used. |
| D6 | §13.3 asks for corruption, without saying whether to rescale. | No rescaling; L2 normalisation after masking keeps the input scale the same at inference. |
| D7 | The paper evaluates on unseen users; this project uses leave-one-out. | Our numbers must not be compared directly with the paper's. |
| D8 | §20 lists one config and one train script per baseline. | One `configs/default.yaml` with a section per model; Item-kNN and popularity are fitted inside `evaluate.py` because they take seconds. |

## 8. Interfaces (CLI)

| Command | Function |
|---|---|
| `scripts/download_data.py --dataset ml-1m` | FR-01 |
| `scripts/prepare_data.py` | FR-02 to FR-07 |
| `scripts/train_bpr_mf.py` | FR-12 |
| `scripts/train_multvae.py` | FR-13 |
| `scripts/run_beta_study.py` | FR-13, experiments E4 to E6 (validation only) |
| `scripts/run_experiments.py [--split] [--reuse]` | all models, β study, table with size and latency, figures |
| `notebooks/project11_multvae_dae.ipynb` | the same steps, documented cell by cell |
| `scripts/train_dae.py` | FR-11 |
| `scripts/evaluate.py --split validation\|test [--checkpoint F ...]` | FR-08 to FR-10 |
| `scripts/recommend.py --checkpoint F --user-id N` | FR-14 |

## 9. Open questions for the team

1. Group member names and who owns what.
2. Your hardware (CPU, RAM, GPU).
3. Is MovieLens 10M needed, or is 1M enough for grading?
4. Has Checkpoint 2 been presented, or has a later slot been agreed?
