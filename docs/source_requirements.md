# Master Prompt — Project 11: Denoising Autoencoder / Mult-VAE for Collaborative Filtering

> **How to use this file:** Copy the complete prompt in the final section into a capable coding/research AI. Attach the three course-reference screenshots as supporting material. The prompt is written to make the AI act as a university-level ML instructor, recommender-systems researcher, software architect, and senior Python/PyTorch engineer while teaching a complete beginner.

---

# PART I — PROJECT CONTEXT AND SOURCE REQUIREMENTS

## 1. Project identity

**Institution:** Ferhat Abbas University — Sétif 1  
**Academic level:** 4th Year — Ingénieur IA  
**Course:** Machine Learning — Recommendation Systems 2026–2027  
**Instructor shown in the reference:** Prof. A. Moussaoui  
**Project number and title:** 17.11 — Project 11: *Denoising Autoencoder / Mult-VAE*  
**Estimated effort stated in the course sheet:** 4–5 weeks  
**Difficulty / character labels shown:** Moyen / Innovant

The project is to build, understand, implement, train, evaluate, compare, and document neural collaborative-filtering recommendation models based on sparse user–item interaction histories. The main methods are:

1. A classical **Denoising Autoencoder (DAE)** for collaborative filtering.
2. A **Multinomial Variational Autoencoder (Mult-VAE)** for collaborative filtering.
3. Strong collaborative-filtering baselines: **BPR-MF** and **Item-kNN**.

The project must be beginner-friendly in its explanations but technically rigorous in its mathematics, experimental methodology, source code, testing, and reporting.

## 2. Learning objectives from the project sheet

The completed project must enable the student to:

- Treat each user's interaction history as a high-dimensional sparse vector and reconstruct it with an autoencoder.
- Implement both a classical denoising autoencoder and a multinomial variational autoencoder (Mult-VAE).
- Understand the evidence lower bound (**ELBO**) and the **β-annealing schedule** used in Mult-VAE.
- Evaluate recommendation ranking quality and compare the neural models against strong collaborative-filtering baselines, specifically BPR-MF and Item-kNN.

Do not reduce this to a generic autoencoder tutorial. Keep the focus on **implicit-feedback collaborative filtering and top-N recommendation** throughout.

## 3. Dataset requirements from the course sheet

Use one of the MovieLens datasets below:

| Dataset | Official information page | Direct archive shown in the course sheet | Intended use |
|---|---|---|---|
| MovieLens 1M | https://grouplens.org/datasets/movielens/1m/ | https://files.grouplens.org/datasets/movielens/ml-1m.zip | Preferred for faster experimentation and development. |
| MovieLens 10M | https://grouplens.org/datasets/movielens/10m/ | https://files.grouplens.org/datasets/movielens/ml-10m.zip | Use if computational resources allow. |

Course-sheet preprocessing guidance:

- Convert ratings to implicit feedback, for example **rating ≥ 4 = positive interaction**, or keep raw counts as an alternative representation.
- Filter users and items with fewer than **5 interactions** to reduce extreme sparsity.
- Prefer MovieLens 1M for faster experimentation; use 10M when hardware and time permit.

The generated project must make the dataset, threshold, minimum-interaction filter, and feedback representation configurable. It must explain exactly which preprocessing policy is used in the reported experiments. It must never silently mix binary feedback, rating counts, and raw ratings.

## 4. Problem formulation and mathematical requirement

Represent each user \(u\) by a sparse interaction vector:

\[
\mathbf{x}_u \in \mathbb{R}^{n},
\]

where \(n\) is the number of catalogue items. For binary implicit feedback, \(x_{ui}=1\) means the user interacted positively with item \(i\), and \(x_{ui}=0\) otherwise. For count feedback, \(x_{ui}\) stores the corresponding interaction count or chosen positive weight.

A DAE receives a corrupted version \(\tilde{\mathbf{x}}_u\) and learns to reconstruct the original interaction vector \(\mathbf{x}_u\). Mult-VAE defines a multinomial likelihood over observed user interactions and maximizes a variational lower bound on the marginal log-likelihood.

Preserve and explain the objective shown in the course sheet:

\[
\mathcal{L}(\theta,\phi;\mathbf{x})
=
\mathbb{E}_{q_{\phi}(\mathbf{z}\mid\mathbf{x})}
\left[\log p_{\theta}(\mathbf{x}\mid\mathbf{z})\right]
-
\beta\,D_{\mathrm{KL}}
\left(q_{\phi}(\mathbf{z}\mid\mathbf{x})\,\|\,p(\mathbf{z})\right).
\]

Explain every symbol, the probabilistic meaning, the optimization direction, and how the equation becomes a practical PyTorch loss. Make clear that most training loops **minimize the negative ELBO**, even though the mathematical expression above is written as a quantity to maximize.

The course-sheet architecture is:

\[
\text{Sparse user vector }\mathbf{x}_u
\longrightarrow
\text{Encoder }q_{\phi}(\mathbf{z}\mid\mathbf{x})
\longrightarrow
\text{Latent vector }\mathbf{z}
\longrightarrow
\text{Decoder }p_{\theta}(\mathbf{x}\mid\mathbf{z}).
\]

Use the course-sheet description and diagram as the conceptual baseline, then add the detailed layers, dimensions, tensor shapes, and training flow necessary for a reproducible implementation.

## 5. Mandatory MVP tasks from the course sheet

The minimum viable project must:

1. Represent each user by a sparse binary or count vector over the item catalogue.
2. Implement and train a denoising autoencoder **or** a Mult-VAE (PyTorch is recommended in the sheet).
3. Evaluate using **Recall@K** and **nDCG@K** under a user-based leave-one-out or temporal protocol.
4. Compare the advanced model with **BPR-MF** and **Item-kNN** baselines.
5. For Mult-VAE, study the effect of the **β-annealing schedule** on ranking metrics.

The sheet's learning objectives explicitly call for implementing **both** the DAE and Mult-VAE, while the MVP wording permits an initial implementation of either one. Resolve this as follows:

- **Checkpoint / MVP interpretation:** one advanced model is sufficient for the first functioning demonstration, provided at least one baseline is also working.
- **Complete-project interpretation:** implement both DAE and Mult-VAE because the learning objectives say “both.” Include BPR-MF and Item-kNN comparisons. Treat the β-annealing study as a required Mult-VAE experiment.

Do not omit either model from the final project unless the student explicitly requests a reduced scope.

## 6. Evaluation protocol from the course sheet

- Use a **user-based leave-one-out** split or a **temporal split**.
- Rank all non-observed items, or a clearly documented large candidate sample where full-catalog ranking is computationally impractical.
- Compute **Recall@K** and **nDCG@K**.
- Report at least \(K\in\{10,20,50\}\).
- Compare DAE and/or Mult-VAE with BPR-MF and Item-kNN.

The final methodology must define how training interactions are excluded from recommendation candidates, how validation is used, how test positives are held out, and how users with too few interactions are handled. Apply the same split and candidate-set policy to every model. Prevent train/test leakage.

## 7. Suggested extensions from the course sheet

Include these as clearly marked optional experiments after the mandatory work is functioning:

- Compare a multinomial likelihood against a Gaussian likelihood.
- Add side information, such as movie genres, as an additional encoder input.
- Visualize the latent space using t-SNE and colour points by the dominant genre in each user's history.

Do not let optional extensions delay the required models, baselines, evaluation, and deliverables.

## 8. Implementation notes from the course sheet

- Handle sparse input vectors using sparse tensors or efficient dense masking. Avoid blindly materializing the entire user–item matrix as a dense array.
- For Mult-VAE, a **linear annealing schedule for β from 0 to 1 over the first 200 epochs** is identified as a common practical choice.
- The course sheet points to the Mult-VAE reference implementation: https://github.com/dawenl/vae_cf
- The cited paper is Liang et al., “Variational Autoencoders for Collaborative Filtering,” WWW 2018.

The generated implementation must explain the trade-offs of sparse storage and minibatch densification, and make the annealing horizon configurable.

## 9. Mandatory course deliverables

The course sheet states that every group must provide **four deliverables**, each evaluated separately.

### Deliverable 1 — Source code (digital)

- A Git repository containing all code, for example Python, PyTorch, scikit-learn, and optionally Surprise where appropriate.
- A `README.md` containing project name, group members, installation instructions, run commands, and dependencies (`requirements.txt`).
- Code must be commented, with docstrings for each function and class.
- No large dataset files in the repository; provide download scripts or official download links instead.
- The code must run in a clean environment.
- Notebooks must use `.ipynb` only; scripts must use `.py` only.

### Deliverable 2 — Technical documentation (paper + digital)

A document of **8–12 pages** explaining:

- Data pipeline and preprocessing decisions.
- Model architecture and hyperparameters.
- Difficulties encountered, including sparsity, cold-start, and scalability.
- Quantitative results, including relevant metrics such as RMSE, nDCG, and Recall@K.

For this top-N implicit-feedback project, Recall@K and nDCG@K are the primary required metrics. RMSE is optional unless a rating-prediction experiment is actually implemented; never invent an RMSE result for a ranking-only system.

### Deliverable 3 — Final report (paper + digital)

A **15–20 page** scientific-article-style report containing:

- **Introduction:** problem, motivation, and objectives.
- **State of the art:** 1–2 pages on existing recommender-system approaches relevant to the chosen task.
- **Methodology:** dataset, preprocessing, models, optimizer, and evaluation protocol.
- **Results:** tables and figures for metrics and ablation studies.
- **Discussion:** limitations, bias, scalability, and possible industrial deployment.
- **Conclusion:** summary and perspectives.
- **References:** at least **10 references**.

### Deliverable 4 — Oral defense

- **10–15 slides**.
- **15–20 minutes** of presentation plus questions.
- All group members must speak (the sheet specifically notes groups of two).
- A live demonstration is strongly appreciated.

## 10. Mandatory checkpoints and penalty

| Checkpoint | Date shown in the course sheet | Required evidence |
|---|---|---|
| Checkpoint 1 | **10 December 2026** | 5-minute presentation: chosen topic, planned model, dataset, and task distribution. |
| Checkpoint 2 | **22 December 2026** | Demonstration of a preliminary functional version containing at least one baseline and one advanced model. |

The course sheet states that absence from a checkpoint without justification results in a **10% penalty on the final project grade**.

The prompt-generation AI must preserve these dates as the dates printed in the supplied course material. If the project is being scheduled anew after those dates, it may add a separately labelled revised schedule, but it must not silently replace or rewrite the original dates.

---

# PART II — DETAILED EXPECTED PROJECT DESIGN

The following design requirements are intended to turn the assignment into a complete, reproducible, beginner-understandable software project. They are implementation guidance, not additional facts claimed to appear verbatim in the course sheet.

## 11. High-level system workflow

The project should implement this end-to-end lifecycle:

```mermaid
flowchart TD
    A[Download MovieLens archive] --> B[Validate and extract raw files]
    B --> C[Parse ratings and movie metadata]
    C --> D[Convert ratings to implicit feedback]
    D --> E[Filter sparse users and items]
    E --> F[Create user-item mappings]
    F --> G[Create train / validation / test split]
    G --> H[Build sparse interaction matrices]
    H --> I1[Train Denoising Autoencoder]
    H --> I2[Train Mult-VAE]
    H --> I3[Train Item-kNN]
    H --> I4[Train BPR-MF]
    I1 --> J[Generate top-N recommendations]
    I2 --> J
    I3 --> J
    I4 --> J
    J --> K[Compute Recall@K and nDCG@K]
    K --> L[Compare models and run ablations]
    L --> M[Export tables, figures, logs, and report artifacts]
```

Explain this pipeline in ordinary language before discussing individual modules. Explain what each stage receives, what it produces, why it exists, and what can go wrong.

## 12. Dataset and preprocessing functional specification

### 12.1 Supported input

Support at minimum:

- MovieLens 1M archive.
- MovieLens 10M archive.
- The ratings file and the movies metadata file available in the selected archive.

The data loader must not assume a single delimiter or file encoding without checking the selected MovieLens format. Handle headers or headerless files correctly. Parse user ID, item/movie ID, rating, timestamp where present, and genre metadata where available.

### 12.2 Download and extraction

Provide a command-line download utility that:

- Accepts dataset choice (`ml-1m` or `ml-10m`).
- Downloads from the course-sheet archive URL.
- Creates a predictable raw-data directory.
- Verifies that the download is non-empty and that the expected archive can be opened.
- Extracts safely into the data directory.
- Does not download again when a valid archive is already present unless a force flag is supplied.
- Prints clear progress, errors, and next steps.

Do not commit the downloaded archives or extracted large data files to Git.

### 12.3 Rating conversion

Implement configurable feedback modes:

- `binary_threshold`: create a positive interaction when rating is greater than or equal to a configurable threshold, defaulting to 4.0.
- `count`: aggregate repeated positive interactions into counts if the chosen data source or preprocessing can yield repeated events.
- Optional `raw_rating` path for an explicitly declared rating-prediction experiment only.

The default final-project path should be implicit feedback with threshold `4.0`, as suggested in the course sheet. Explain why ratings below the threshold are excluded from positive interactions and why implicit-feedback zeros mean “not observed as positive,” not necessarily “disliked.”

### 12.4 Minimum-interaction filtering

Implement configurable minimum user and item interactions, default `5`, and explain whether the threshold is applied before or after conversion to positive feedback. Prefer a documented iterative k-core procedure when required to ensure both user and item degree constraints hold simultaneously.

Report:

- Number of raw ratings.
- Number of positive interactions after thresholding.
- Number of users and items before filtering.
- Number of users and items after filtering.
- Number of interactions removed by each filter.
- Interaction density and sparsity before and after filtering.

Never silently discard data. Persist a preprocessing summary in the experiment output folder.

### 12.5 Stable ID mappings

Convert external MovieLens IDs to contiguous internal indices for matrix and embedding use. Preserve both directions:

- `user_id_to_index` and `index_to_user_id`.
- `item_id_to_index` and `index_to_item_id`.

Save mappings in a documented machine-readable format. Ensure that the same mapping is used by training, evaluation, and recommendation generation. Explain why user IDs and movie IDs are identifiers, not numeric quantities that should be fed directly into a neural network as magnitudes.

### 12.6 Train / validation / test split

Implement at least one reliable split, with user-based leave-one-out as the preferred primary experiment:

- For each eligible user, order positive interactions chronologically when timestamps are available.
- Hold out the most recent positive interaction for test.
- Hold out the preceding positive interaction for validation.
- Keep earlier interactions for training.
- Exclude users who do not have enough positive interactions for the selected protocol, and report how many were excluded.

Also support an optional temporal global split if feasible. Use a fixed random seed wherever randomness is involved. Avoid leakage: held-out interactions must never be inserted into training matrices. Document the item-catalogue policy and candidate construction.

For validation, do not recommend items already observed in that user's training history. For test, exclude items known before the test event according to the selected protocol, including the user's training and validation history where appropriate. Explain the exact choice.

### 12.7 Sparse matrices and batching

Use SciPy sparse matrices or equivalent sparse structures for persisted user–item data. Convert only minibatches to dense PyTorch tensors when required by the chosen network. Make dense conversion explicit and controlled. Include a memory estimate or practical warning before attempting full dense conversion on MovieLens 10M.

---

## 13. Model A — Denoising Autoencoder (DAE)

### 13.1 Beginner-first explanation

Explain the autoencoder analogy:

- The input is a user's partial interaction history across many movies.
- The encoder compresses the sparse history into a lower-dimensional representation.
- The decoder attempts to reconstruct which movies the user is likely to interact with.
- The denoising step deliberately hides some known input interactions so the model cannot simply copy its input.
- The learned decoder scores can be used to rank unseen movies.

Explain why reconstructing a user's interaction profile can reveal latent preference patterns shared with other users.

### 13.2 Mathematical formulation

For each user vector \(\mathbf{x}_u\), create a corrupted input:

\[
\tilde{\mathbf{x}}_u = \mathbf{x}_u \odot \mathbf{m},
\qquad
m_i\sim\operatorname{Bernoulli}(1-p_{\mathrm{drop}}),
\]

where \(\odot\) is elementwise multiplication and \(p_{\mathrm{drop}}\) is the corruption probability.

A typical encoder-decoder is:

\[
\mathbf{h}_u = f(\mathbf{W}_e\tilde{\mathbf{x}}_u+\mathbf{b}_e),
\]

\[
\mathbf{s}_u = \mathbf{W}_d\mathbf{h}_u+\mathbf{b}_d,
\]

where \(\mathbf{s}_u\) contains one score/logit per catalogue item. Explain each matrix, bias, activation, and tensor dimension.

Use an explicit reconstruction objective. For binary feedback, a suitable default is binary cross-entropy with logits over positive targets and a controlled set or weighting of unobserved items. If negative sampling is used, explain that unobserved items are not guaranteed true negatives. Make the loss numerically stable and document the negative-sampling or weighting strategy.

### 13.3 Functional requirements

The DAE implementation must:

- Accept a batch of user interaction vectors.
- Apply configurable input corruption during training only.
- Encode to a configurable latent/hidden dimension.
- Decode into one score per item.
- Compute reconstruction loss against the uncorrupted target.
- Use mini-batch training, optimizer configuration, validation, early stopping where useful, and checkpoint saving.
- Disable corruption during validation, testing, and inference.
- Exclude already-seen items during recommendation ranking.
- Support CPU and CUDA when available, with automatic device selection and a clear override.

### 13.4 Hyperparameters to expose

At minimum:

- Hidden/latent dimension(s).
- Corruption/dropout probability.
- Batch size.
- Learning rate.
- Weight decay / regularization.
- Number of epochs.
- Negative sampling or reconstruction weighting settings.
- Random seed.
- Early-stopping patience.

Document the effect and practical tuning range of every hyperparameter. Do not claim that one default is universally optimal.

---

## 14. Model B — Multinomial Variational Autoencoder (Mult-VAE)

### 14.1 Beginner-first explanation

Explain why a deterministic autoencoder is not the same as a variational autoencoder. The VAE learns a probability distribution over latent representations rather than mapping each input to one fixed compressed vector. Explain:

- The encoder estimates a posterior distribution over latent variables.
- The latent vector is sampled from that distribution during training.
- The decoder defines a probability distribution over the user's item interactions.
- The prior regularizes the latent space.
- The reconstruction term rewards explaining observed interactions.
- The KL term controls how far the learned posterior moves from the prior.
- The β coefficient balances reconstruction quality and regularization.

Use a standard normal prior unless a documented alternative is justified:

\[
p(\mathbf{z})=\mathcal{N}(\mathbf{0},\mathbf{I}).
\]

### 14.2 Encoder and reparameterization

The encoder outputs a mean and log-variance:

\[
\boldsymbol{\mu}_u=f_{\mu}(\mathbf{x}_u),
\qquad
\log\boldsymbol{\sigma}_u^2=f_{\log\sigma^2}(\mathbf{x}_u).
\]

Sample with the reparameterization trick:

\[
\boldsymbol{\epsilon}\sim\mathcal{N}(\mathbf{0},\mathbf{I}),
\qquad
\mathbf{z}_u=\boldsymbol{\mu}_u+\boldsymbol{\sigma}_u\odot\boldsymbol{\epsilon}.
\]

Explain why this form allows gradients to flow through the sampling operation during backpropagation.

### 14.3 Multinomial decoder and reconstruction term

The decoder generates item logits \(\mathbf{a}_u\), then a probability distribution:

\[
\pi_{ui}=\operatorname{softmax}(\mathbf{a}_u)_i.
\]

For count vector \(\mathbf{x}_u\), describe the multinomial log-likelihood:

\[
\log p_{\theta}(\mathbf{x}_u\mid\mathbf{z}_u)
=\sum_i x_{ui}\log\pi_{ui}
\quad +\quad \text{terms constant with respect to model parameters}.
\]

Explain why using a softmax across the item catalogue is appropriate for this multinomial formulation and why the loss is computed as a negative log-likelihood in the minimization-based training loop.

### 14.4 KL divergence

For a diagonal Gaussian posterior and a standard normal prior, explain and implement:

\[
D_{\mathrm{KL}}
\left(q_{\phi}(\mathbf{z}\mid\mathbf{x})\,\|\,p(\mathbf{z})\right)
=-\frac{1}{2}\sum_j
\left(1+\log\sigma_j^2-\mu_j^2-\sigma_j^2\right).
\]

The implementation should use `logvar` safely, compute per-user KL before batch aggregation when useful for diagnostics, and avoid accidental sign errors.

### 14.5 β-annealing

Implement a configurable linear schedule that increases β from 0 toward 1 during the first **200 epochs** by default, following the course implementation note:

\[
\beta(e)=\min\left(1,\frac{e}{E_{\mathrm{anneal}}}\right),
\qquad E_{\mathrm{anneal}}=200\text{ by default}.
\]

Clarify whether epoch indexing begins at zero or one in the code and make the endpoint behavior explicit. The configuration must permit changing the annealing horizon. Log β per epoch and save it with the experiment history.

At a minimum compare:

1. No annealing / fixed \(\beta=1\).
2. Linear annealing from 0 to 1 over the configured horizon.

A third schedule, such as a shorter or longer linear ramp, may be added as an ablation if time allows. Compare Recall@K and nDCG@K, not only reconstruction loss.

### 14.6 Functional requirements

The Mult-VAE implementation must:

- Accept sparse user–item minibatches and normalize input in the documented manner, such as dividing by \(\log(1+\text{number of interactions})\) where following the common Mult-VAE setup.
- Produce posterior mean and log-variance.
- Sample latent vectors during training using reparameterization.
- Produce decoder logits and multinomial reconstruction log-likelihood.
- Compute KL divergence and weighted negative ELBO.
- Apply β according to the schedule.
- Support deterministic posterior-mean inference for repeatable evaluation, or otherwise clearly document the inference sampling policy.
- Save model weights, model configuration, optimizer/training state if resuming is supported, and training history.
- Rank items for each user while excluding previously observed items.

Explain any architectural choices such as hidden-layer dimensions, activation, dropout, input normalization, and latent dimension. Do not copy a paper implementation blindly without explaining the code.

---

## 15. Baseline A — Item-kNN

Implement a transparent item-based nearest-neighbour recommender.

Minimum behavior:

1. Build an item–item similarity matrix from training interactions only.
2. Use cosine similarity or another explicitly justified similarity measure.
3. For user \(u\), score candidate items using the user's observed items and their similarities to candidates.
4. Exclude items already observed by the user.
5. Return the top-N ranking.

Explain the item–item matrix, similarity normalization, sparse multiplication, neighbourhood truncation if used, and computational trade-offs. Make the number of neighbours configurable. Do not use validation or test interactions to construct similarities.

## 16. Baseline B — BPR-MF

Implement Bayesian Personalized Ranking Matrix Factorization (BPR-MF), either in clear custom PyTorch code or through a well-documented compatible library. Prefer a transparent PyTorch implementation for educational purposes unless a library materially improves reliability.

Explain the latent-factor intuition:

\[
\hat{s}(u,i)=\mathbf{p}_u^{\top}\mathbf{q}_i,
\]

and the pairwise preference objective:

\[
\mathcal{L}_{\mathrm{BPR}}
=-\sum_{(u,i,j)}
\log\sigma\left(\hat{s}(u,i)-\hat{s}(u,j)\right)
+\lambda\,\Omega,
\]

where \(i\) is an observed positive item and \(j\) is a sampled unobserved item. Explain negative sampling, regularization, embeddings, and why the objective optimizes ranking preferences rather than rating prediction.

Minimum behavior:

- Learn user and item embeddings.
- Sample positive user–item pairs from training data.
- Sample negatives not observed as positive by that user in the relevant training history.
- Optimize the pairwise ranking objective.
- Score candidate items and produce top-N recommendations.
- Save configuration and weights.

## 17. Optional sanity baseline — Popularity

A simple popularity recommender is useful for validating the data pipeline and ranking evaluator. It is not a substitute for either required baseline. Label it as a sanity-check baseline, not as a strong collaborative-filtering comparator.

---

## 18. Evaluation and metrics

### 18.1 Recommendation ranking procedure

Define a common evaluation interface for every recommender:

- Input: user ID/index, training history, candidate item set, and requested K values.
- Output: ranked item IDs and their scores.
- Seen items are filtered consistently.
- Candidate construction is identical across models for a given split.

Support at least \(K=10,20,50\). Full-catalog ranking is preferred when feasible. If candidate sampling is needed, use a fixed, seeded candidate set per user and reuse it for all models. Clearly report the sampling policy and its limitations.

### 18.2 Recall@K

For a user with relevant test set \(T_u\) and top-K recommendation set \(R_u^K\):

\[
\operatorname{Recall@K}(u)
=\frac{|R_u^K\cap T_u|}{|T_u|}.
\]

Average over eligible test users:

\[
\operatorname{Recall@K}
=\frac{1}{|U_{\mathrm{test}}|}
\sum_{u\in U_{\mathrm{test}}}
\operatorname{Recall@K}(u).
\]

When the test protocol has exactly one held-out item per user, explain that Recall@K becomes a hit indicator per user before averaging.

### 18.3 nDCG@K

For binary relevance, define:

\[
\operatorname{DCG@K}(u)
=\sum_{r=1}^{K}
\frac{2^{\operatorname{rel}_{u,r}}-1}{\log_2(r+1)},
\]

\[
\operatorname{nDCG@K}(u)
=\frac{\operatorname{DCG@K}(u)}{\operatorname{IDCG@K}(u)}.
\]

Explain relevance, ranking position, ideal DCG, and why nDCG rewards placing relevant recommendations near the top.

### 18.4 Result reporting

Create consistent CSV/JSON result tables with at least:

- Model name and configuration.
- Dataset and feedback mode.
- Split protocol and seed.
- Recall@10, Recall@20, Recall@50.
- nDCG@10, nDCG@20, nDCG@50.
- Training duration and, where feasible, inference/evaluation duration.
- Parameter count or model size where feasible.

Use multiple seeds if practical and report mean and standard deviation. If only one seed is feasible, state that limitation. Do not invent or fabricate experimental numbers; results must be produced by actually running the code.

### 18.5 RMSE clarification

The course deliverables mention RMSE as an example of a quantitative metric, but the central project formulation and mandatory evaluation are for implicit-feedback top-N ranking. Do not report RMSE for a binary ranking setup unless a genuine rating-prediction task, model, and held-out rating evaluation are implemented. If included, label it as a separate experiment.

---

## 19. Experiments and ablation studies

Required experiment matrix:

| ID | Model / condition | Purpose | Required? |
|---|---|---|---|
| E1 | Item-kNN | Strong neighbourhood baseline | Yes |
| E2 | BPR-MF | Strong pairwise latent-factor baseline | Yes |
| E3 | DAE | Neural denoising reconstruction model | Yes for complete-project target |
| E4 | Mult-VAE with linear β annealing | Variational neural collaborative filtering | Yes for complete-project target |
| E5 | Mult-VAE with fixed β=1 | Compare annealing against no annealing | Yes for β study |
| E6 | Alternate β annealing horizon | Sensitivity to annealing speed | Recommended |
| E7 | Binary feedback vs count feedback | Representation sensitivity | Optional |
| E8 | Gaussian vs multinomial likelihood | Likelihood comparison | Optional |
| E9 | Genre side information | Metadata extension | Optional |
| E10 | t-SNE latent-space view | Qualitative latent-space analysis | Optional |

For each experiment, specify the hypothesis, changed variable, controlled variables, procedure, metric(s), expected interpretation, and how to record the result. Keep comparisons fair: identical split, candidate set, and evaluation code.

---

## 20. Software architecture and repository layout

Generate a clean, modular, testable repository. A suitable starting structure is:

```text
project11-recsys/
├── README.md
├── requirements.txt
├── pyproject.toml                  # optional, if used consistently
├── .gitignore
├── LICENSE                         # optional; choose an appropriate license or explain omission
├── configs/
│   ├── default.yaml
│   ├── dae.yaml
│   ├── multvae.yaml
│   ├── itemknn.yaml
│   └── bpr_mf.yaml
├── data/
│   ├── raw/                        # downloaded data; never commit
│   ├── processed/                  # generated matrices/mappings; never commit by default
│   └── README.md                   # explains how data are obtained
├── docs/
│   ├── beginner_guide.md
│   ├── technical_documentation.md
│   ├── methodology.md
│   ├── experiments.md
│   ├── troubleshooting.md
│   └── figures/
├── notebooks/
│   ├── 01_dataset_exploration.ipynb
│   ├── 02_preprocessing_validation.ipynb
│   └── 03_results_analysis.ipynb
├── scripts/
│   ├── download_data.py
│   ├── prepare_data.py
│   ├── train_dae.py
│   ├── train_multvae.py
│   ├── train_itemknn.py
│   ├── train_bpr_mf.py
│   ├── evaluate.py
│   └── run_experiments.py
├── src/
│   └── recsys/
│       ├── __init__.py
│       ├── config.py
│       ├── seed.py
│       ├── logging_utils.py
│       ├── data/
│       │   ├── __init__.py
│       │   ├── download.py
│       │   ├── movielens.py
│       │   ├── preprocessing.py
│       │   ├── splitting.py
│       │   ├── mappings.py
│       │   └── dataset.py
│       ├── models/
│       │   ├── __init__.py
│       │   ├── dae.py
│       │   ├── multvae.py
│       │   ├── itemknn.py
│       │   └── bpr_mf.py
│       ├── training/
│       │   ├── __init__.py
│       │   ├── trainer.py
│       │   ├── losses.py
│       │   ├── schedules.py
│       │   └── checkpoint.py
│       ├── evaluation/
│       │   ├── __init__.py
│       │   ├── ranking.py
│       │   ├── metrics.py
│       │   └── evaluator.py
│       ├── recommendation/
│       │   ├── __init__.py
│       │   └── recommend.py
│       └── visualization/
│           ├── __init__.py
│           ├── plots.py
│           └── latent_space.py
├── tests/
│   ├── test_preprocessing.py
│   ├── test_splitting.py
│   ├── test_metrics.py
│   ├── test_dae.py
│   ├── test_multvae.py
│   ├── test_itemknn.py
│   └── test_bpr_mf.py
├── outputs/                        # experiment artefacts; usually ignored by Git
│   ├── logs/
│   ├── checkpoints/
│   ├── metrics/
│   └── figures/
└── reports/
    ├── technical_documentation.pdf
    ├── final_report.pdf
    └── presentation.pptx
```

The AI may improve this layout, but it must explain why and must not create unnecessary abstraction. Keep the core code in importable Python modules; notebooks are for exploration and presentation, not the only place where the project works.

### 20.1 Module responsibilities

Explain the responsibility of every folder and file in `README.md` or `docs/beginner_guide.md`. At minimum:

- `data/download.py`: archive download, validation, extraction.
- `data/movielens.py`: parsing MovieLens files.
- `data/preprocessing.py`: feedback conversion, filtering, statistics.
- `data/splitting.py`: deterministic per-user or temporal splitting.
- `data/mappings.py`: ID/index conversion and persistence.
- `data/dataset.py`: sparse matrix construction and minibatch access.
- `models/dae.py`: DAE architecture and forward pass.
- `models/multvae.py`: Mult-VAE architecture, posterior, sampling, decoder.
- `models/itemknn.py`: item-neighbour similarity and scoring.
- `models/bpr_mf.py`: BPR latent factors, pairwise training and scoring.
- `training/losses.py`: explicit reconstruction, ELBO, KL, and BPR losses where appropriate.
- `training/schedules.py`: β schedule.
- `training/trainer.py`: training loops, validation, logging, early stopping.
- `training/checkpoint.py`: model and optimizer checkpoint persistence.
- `evaluation/metrics.py`: Recall@K and nDCG@K.
- `evaluation/ranking.py`: candidate construction, seen-item filtering, top-K ranking.
- `evaluation/evaluator.py`: common evaluation interface and result aggregation.
- `recommendation/recommend.py`: top-N recommendation for a selected user.
- `visualization/plots.py`: learning curves, metric comparisons, β schedule plots.
- `visualization/latent_space.py`: optional t-SNE visualization.

### 20.2 Required implementation interfaces

Use type hints and docstrings. Exact signatures may be adapted, but provide equivalent functionality for interfaces such as:

```python
# data/download.py

def download_movielens(dataset_name: str, data_dir: str, force: bool = False) -> str:
    """Download and extract a supported MovieLens archive; return its extracted path."""

# data/movielens.py

def load_movielens(dataset_name: str, raw_dir: str):
    """Load ratings and item metadata into validated tabular structures."""

# data/preprocessing.py

def build_implicit_feedback(ratings, threshold: float = 4.0, mode: str = "binary_threshold"):
    """Convert explicit ratings into the configured implicit-feedback representation."""


def filter_min_interactions(interactions, min_user_interactions: int = 5,
                            min_item_interactions: int = 5):
    """Apply and report the configured user/item interaction filter."""

# data/splitting.py

def leave_one_out_split(interactions, seed: int = 42):
    """Create deterministic user-based train/validation/test interactions."""

# models/dae.py
class DenoisingAutoEncoder:
    """Encode corrupted user histories and reconstruct item-interaction scores."""

# models/multvae.py
class MultVAE:
    """Model a posterior over user preferences and a multinomial item distribution."""

# training/schedules.py

def beta_annealing(epoch: int, anneal_epochs: int = 200) -> float:
    """Return the linear beta value for the current epoch."""

# evaluation/metrics.py

def recall_at_k(recommendations, relevant_items, k: int) -> float:
    """Compute Recall@K for one user."""


def ndcg_at_k(recommendations, relevant_items, k: int) -> float:
    """Compute binary-relevance nDCG@K for one user."""

# recommendation/recommend.py

def recommend_for_user(model, user_id, train_history, item_mapping, k: int = 10):
    """Return top-k unseen items for a user in original MovieLens item-ID form."""
```

Important: `nn.Module` subclasses should inherit from `torch.nn.Module`; the simplified signatures above communicate required functionality, not a literal demand to omit inheritance. The AI must supply complete, runnable code rather than leaving placeholder bodies.

---

## 21. CLI and user-facing workflow

Provide a simple, documented command-line interface. One possible design is:

```bash
# 1. Create and activate a virtual environment (commands for Windows and Linux/macOS)
python -m venv .venv

# 2. Install project dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt

# 3. Download MovieLens 1M
python scripts/download_data.py --dataset ml-1m

# 4. Prepare implicit interactions, mappings and splits
python scripts/prepare_data.py --dataset ml-1m --threshold 4.0 --min-interactions 5 --seed 42

# 5. Train the DAE
python scripts/train_dae.py --config configs/dae.yaml

# 6. Train Mult-VAE
python scripts/train_multvae.py --config configs/multvae.yaml

# 7. Train baselines
python scripts/train_itemknn.py --config configs/itemknn.yaml
python scripts/train_bpr_mf.py --config configs/bpr_mf.yaml

# 8. Evaluate saved models on the common test set
python scripts/evaluate.py --config configs/default.yaml

# 9. Run the mandatory experiment suite
python scripts/run_experiments.py --config configs/default.yaml
```

If the AI chooses a unified CLI such as `python -m recsys.cli`, it may do so, but all commands must be consistent with the actual implemented parser. Do not publish commands that do not exist. Include PowerShell commands as well as POSIX shell commands where environment activation differs.

The CLI must support:

- `--help` for every command.
- Dataset and data-directory selection.
- Configuration file selection.
- Random seed.
- CPU/CUDA device selection or auto-detection.
- Output/checkpoint directory.
- Force re-download or re-preprocessing when appropriate.
- Clear non-zero exit status on failure and actionable error messages.

---

## 22. Configuration design

Put changeable experimental choices in YAML configuration files rather than scattering unexplained constants through code. Provide complete example configurations for the default pipeline and each model.

Include at least:

```yaml
project:
  name: project11-recsys
  seed: 42

data:
  dataset: ml-1m
  raw_dir: data/raw
  processed_dir: data/processed
  feedback_mode: binary_threshold
  positive_rating_threshold: 4.0
  min_user_interactions: 5
  min_item_interactions: 5
  split_strategy: leave_one_out

training:
  device: auto
  batch_size: 500
  learning_rate: 0.001
  weight_decay: 0.0
  epochs: 200
  early_stopping_patience: 20

multvae:
  hidden_dims: [600, 200]
  latent_dim: 200
  dropout: 0.5
  beta_max: 1.0
  anneal_epochs: 200

evaluation:
  k_values: [10, 20, 50]
  candidate_mode: full_catalog

outputs:
  root_dir: outputs
```

These are example starting values, not guaranteed optimal values. Validate dimensions against the dataset, explain hardware requirements, and tune using validation only. If a chosen architecture or library requires a different configuration, update all affected examples and documentation together.

---

## 23. Reproducibility, logging, and artifact management

The code must:

- Seed Python, NumPy, and PyTorch (including CUDA when available).
- State any remaining sources of nondeterminism.
- Store the configuration used for every run.
- Store dataset name, preprocessing summary, split seed, model name, and timestamp/run identifier.
- Log epoch, training loss components, validation metrics, learning rate, and β for Mult-VAE.
- Save the best checkpoint selected using validation performance, not test performance.
- Keep test metrics out of the training and hyperparameter-selection loop.
- Save raw metric rows to CSV or JSON, plus readable summary tables.
- Save learning curves and model-comparison plots.
- Avoid overwriting earlier experimental results without an explicit `--overwrite` or unique run directory.

Use a simple logging mechanism first; do not require a paid experiment-tracking service.

---

## 24. Testing and quality assurance

Create automated tests with `pytest` or another clearly documented test framework. The test suite must include small synthetic data so that core behavior can be tested without downloading MovieLens.

### 24.1 Data tests

- Parse a tiny fixture file with known users, items, ratings, and timestamps.
- Check thresholding at values below, equal to, and above the threshold.
- Check minimum-interaction filtering.
- Check that mappings are one-to-one and reversible.
- Check split reproducibility with a fixed seed.
- Check there is no overlap between each user's train, validation, and test held-out events.

### 24.2 Model tests

- DAE accepts a small batch and outputs `[batch_size, number_of_items]` scores.
- DAE corruption occurs in training mode but not evaluation mode.
- Mult-VAE outputs mean, log-variance, latent sample, and item logits of expected shapes.
- Mult-VAE KL is finite and non-negative up to numerical tolerance for the standard Gaussian setup.
- Negative ELBO is finite and gradients are produced.
- β is monotonic for the linear schedule, begins at the intended value, and reaches its maximum at the configured endpoint.
- Item-kNN produces finite scores and excludes seen items in recommendations.
- BPR-MF pairwise loss is finite and produces gradients.

### 24.3 Evaluation tests

Use hand-calculated toy examples to verify Recall@K and nDCG@K. Test:

- A relevant item at rank 1.
- A relevant item at rank K.
- No relevant item in top K.
- More than one relevant item.
- Empty or invalid user cases, with an explicitly chosen safe behavior.

### 24.4 Integration tests

Run a tiny end-to-end pipeline from fixture data through preprocessing, split, one training epoch, recommendation, and metric calculation. This test must not rely on network access.

### 24.5 Clean-environment verification

Document and perform a reproducibility check:

1. Create a fresh virtual environment.
2. Install only `requirements.txt`.
3. Run the tests.
4. Run a small smoke experiment.
5. Run the MovieLens 1M pipeline where resources permit.

Report the actual environment and results. Do not claim a clean install was verified unless it was.

---

## 25. Beginner teaching requirements — explain every nook and cranny

The generated project must assume the student may be new to recommender systems, PyTorch, probabilistic modeling, and research software engineering. Do not assume the student understands the terminology just because it appears in the assignment.

### 25.1 Required mini-guide structure

Create `docs/beginner_guide.md` (and a concise version in the technical documentation) with the following chapters:

1. **What problem are we solving?** Recommendation systems, collaborative filtering, top-N recommendation, user/item catalogues, explicit vs implicit feedback.
2. **Why MovieLens?** What the data files contain, how users/movies/ratings/timestamps relate, what genres are used for, and what the dataset does not represent.
3. **From ratings to interactions.** Thresholding, binary vectors, count vectors, sparsity, missing data, cold-start, and the “unknown is not necessarily negative” issue.
4. **The user–item matrix.** Dimensions, row/column meaning, sparse representation, index mapping, density, and a tiny worked example.
5. **Train/validation/test.** Why splitting is necessary, temporal ordering, leave-one-out, leakage, candidate items, and fairness between models.
6. **Neural-network foundations.** Tensors, shapes, layers, activation functions, forward pass, loss, gradients, backpropagation, optimizer, batch, epoch, overfitting, and regularization.
7. **Autoencoders from first principles.** Encoder, bottleneck, decoder, reconstruction, denoising corruption, DAE objective, and ranking scores.
8. **Variational autoencoders from first principles.** Probability distributions, Gaussian variables, prior, posterior, latent variable, mean, variance/log-variance, sampling, reparameterization, KL divergence, and ELBO.
9. **Why Mult-VAE is multinomial.** Softmax, categorical probabilities, multinomial counts, log-likelihood, and negative ELBO.
10. **Understanding β-annealing.** Posterior regularization, reconstruction/KL trade-off, schedule, collapse intuition, and how to interpret the experiment.
11. **Baselines.** Item-kNN and BPR-MF from first principles and why they are meaningful comparisons.
12. **Ranking metrics.** Precision/Recall distinction, Recall@K, DCG, IDCG, nDCG, hand calculations, and evaluation pitfalls.
13. **Experiments and scientific reasoning.** Hypothesis, controls, ablation, hyperparameter tuning, seeds, uncertainty, and fair comparisons.
14. **Understanding the codebase.** What each file does, how modules call one another, data flow, configs, CLI, testing, and output directories.
15. **Running the project.** Step-by-step Windows and Linux/macOS setup, download, preprocessing, training, evaluation, plots, and troubleshooting.
16. **Interpreting results.** How to read learning curves, compare metrics, detect overfitting, diagnose poor ranking, and discuss limitations.
17. **Preparing the defense.** A non-technical explanation, a technical explanation, live demo plan, and likely examiner questions.

### 25.2 Teaching style

For every important concept:

1. Begin with a plain-language intuition.
2. Give a tiny concrete example, ideally with 3 users and 4–5 movies.
3. Introduce formal notation only after the intuition.
4. Display equations using valid LaTeX.
5. Explain each symbol immediately below the equation.
6. Walk through at least one numerical calculation where practical.
7. Connect the concept to the actual project code and identify the relevant file/function.
8. Explain common beginner mistakes and how to detect them.
9. End with a short “check your understanding” question and answer.

Define technical terms when first introduced. Expand acronyms on first use. Distinguish intuition, mathematical statement, implementation detail, and empirical claim. Avoid unexplained leaps.

### 25.3 Visual explanation rules

- Use **LaTeX** for mathematical formulas, derivations, vectors, matrices, loss functions, and metrics.
- Use **Mermaid** for architecture diagrams, data pipelines, training workflows, module relationships, experiment flows, milestone plans, and sequence diagrams.
- Use small ASCII illustrations only when a very simple text layout is clearer.
- Use actual plots (e.g. via Matplotlib) for numerical results such as loss curves, Recall/nDCG comparisons, β schedules, and t-SNE. Mermaid is for structural diagrams, not a substitute for measured quantitative charts.
- Every diagram must have an explanatory caption and prose walk-through. Never include a diagram without explaining how to read it.

---

## 26. TODO list, task dependencies, and acceptance criteria

Generate a detailed, checkable TODO board. Every task must have an ID, description, dependency, expected output, test/verification method, and definition of done. Use checkboxes in Markdown.

### Phase 0 — Scope and project setup

- [ ] **T00.1** Create Git repository and project skeleton.
  - Output: initial repository structure and `.gitignore`.
  - Depends on: none.
  - Done when: all core folders exist, generated data/output folders are ignored, and the README explains the project.
- [ ] **T00.2** Record group members and divide responsibilities.
  - Output: `docs/task_assignment.md` with names, ownership, and review responsibilities.
  - Done when: every required module and deliverable has an accountable owner. For a group of two, both members must have substantive implementation and presentation responsibilities.
- [ ] **T00.3** Define dataset and compute plan.
  - Output: `docs/methodology.md` initial scope.
  - Done when: MovieLens 1M is chosen by default (unless 10M is feasible), hardware is recorded, and a fallback plan exists.
- [ ] **T00.4** Create configuration and dependency files.
  - Output: `requirements.txt`, YAML configs, seed utilities.
  - Done when: clean environment installation succeeds or the blocker is precisely documented.

### Phase 1 — Data ingestion and understanding

- [ ] **T01.1** Implement MovieLens archive downloader.
- [ ] **T01.2** Implement parser for ratings and movies metadata.
- [ ] **T01.3** Add schema checks and malformed-row handling.
- [ ] **T01.4** Explore the dataset with a notebook.
- [ ] **T01.5** Implement rating-to-implicit conversion.
- [ ] **T01.6** Implement minimum user/item filtering.
- [ ] **T01.7** Implement stable ID mappings.
- [ ] **T01.8** Produce preprocessing statistics and a data dictionary.

**Phase 1 exit gate:** data can be downloaded, parsed, validated, transformed, summarized, and reproduced with a fixed configuration. No large data files are committed.

### Phase 2 — Splitting and sparse data representation

- [ ] **T02.1** Implement leave-one-out split.
- [ ] **T02.2** Implement optional temporal split or document why it is deferred.
- [ ] **T02.3** Add split leakage assertions.
- [ ] **T02.4** Construct sparse train/validation/test structures.
- [ ] **T02.5** Add minibatch generation and memory-aware dense conversion.
- [ ] **T02.6** Test ID mapping and split consistency.

**Phase 2 exit gate:** all models can consume the same frozen split and mappings; the split is deterministic and passes tests.

### Phase 3 — Required baselines

- [ ] **T03.1** Implement Item-kNN.
- [ ] **T03.2** Implement BPR-MF.
- [ ] **T03.3** Implement a common scoring and top-K recommendation interface.
- [ ] **T03.4** Implement seen-item filtering.
- [ ] **T03.5** Run baseline smoke tests and save first result table.

**Phase 3 exit gate:** both baselines train/build, score users, generate valid unseen-item rankings, and run through the common evaluator.

### Phase 4 — Denoising Autoencoder

- [ ] **T04.1** Implement DAE class and forward pass.
- [ ] **T04.2** Implement corruption/masking strategy.
- [ ] **T04.3** Implement stable reconstruction objective.
- [ ] **T04.4** Implement training loop, validation, logging, and checkpointing.
- [ ] **T04.5** Add unit and integration tests.
- [ ] **T04.6** Run a small smoke experiment and then the configured MovieLens experiment.

**Phase 4 exit gate:** DAE training is reproducible, the loss decreases or training behavior is explained, checkpoints reload, and valid rankings are produced.

### Phase 5 — Mult-VAE

- [ ] **T05.1** Implement encoder outputs for mean and log-variance.
- [ ] **T05.2** Implement the reparameterization trick.
- [ ] **T05.3** Implement multinomial decoder and reconstruction term.
- [ ] **T05.4** Implement KL divergence and negative ELBO.
- [ ] **T05.5** Implement linear β schedule with configurable horizon.
- [ ] **T05.6** Implement training, validation, logging, and checkpointing.
- [ ] **T05.7** Add unit and integration tests.
- [ ] **T05.8** Train with and without annealing.

**Phase 5 exit gate:** ELBO components and β are logged, losses are finite, gradients flow, checkpoints reload, and recommendation scores are valid.

### Phase 6 — Unified evaluation and experiments

- [ ] **T06.1** Implement and hand-test Recall@K.
- [ ] **T06.2** Implement and hand-test nDCG@K.
- [ ] **T06.3** Evaluate all models on the exact same split and candidate policy.
- [ ] **T06.4** Report K = 10, 20, 50.
- [ ] **T06.5** Run β-annealing comparison.
- [ ] **T06.6** Produce metric tables and charts.
- [ ] **T06.7** Analyze training time, inference time, memory, and failure cases.
- [ ] **T06.8** Optional: run genre/t-SNE or likelihood extensions.

**Phase 6 exit gate:** all required metrics are generated from executable experiments, comparisons are fair, and all figures can be regenerated.

### Phase 7 — Documentation and reproducibility

- [ ] **T07.1** Complete beginner guide.
- [ ] **T07.2** Complete technical documentation (8–12 pages).
- [ ] **T07.3** Complete scientific final report (15–20 pages).
- [ ] **T07.4** Add at least 10 credible references and verify bibliographic details.
- [ ] **T07.5** Complete README and clean-environment instructions.
- [ ] **T07.6** Run all tests from a fresh environment.
- [ ] **T07.7** Verify that no dataset, checkpoint, or large generated artifact is accidentally committed.

**Phase 7 exit gate:** a new user can follow the README from a clean environment to reproduce the main result without undocumented manual steps.

### Phase 8 — Presentation and defense

- [ ] **T08.1** Prepare 10–15 slides.
- [ ] **T08.2** Plan a 15–20 minute presentation plus questions.
- [ ] **T08.3** Assign speaking sections so every group member speaks.
- [ ] **T08.4** Prepare and rehearse a live demo.
- [ ] **T08.5** Prepare likely examiner questions and concise answers.

**Phase 8 exit gate:** slides, report, source code, and live demo tell a consistent story and use the same final metrics.

---

## 27. Milestone plan for a 4–5 week effort

The course sheet estimates 4–5 weeks. Create a practical week-by-week plan with dependencies and measurable exit criteria. A recommended five-week allocation is:

| Week | Main focus | Expected milestone |
|---|---|---|
| Week 1 | Scope, environment, dataset ingestion, EDA, implicit conversion, filtering, mappings, split | Reproducible data pipeline and preliminary design presentation. |
| Week 2 | Sparse data handling, evaluator, Item-kNN, BPR-MF | Both baselines working and a valid first metric table. |
| Week 3 | DAE and Mult-VAE implementation, training loops, tests | At least one advanced model demonstrated; both models implemented for full scope. |
| Week 4 | Complete model training, β study, evaluation, ablations, plots | Final comparison results and experimental analysis. |
| Week 5 | Technical docs, report, tests, cleanup, slides, defense rehearsal | Four deliverables complete and reproducible. |

Represent the project timeline in Mermaid Gantt syntax. The AI must also:

- Identify critical-path tasks.
- Mark tasks that can be parallelized safely.
- Estimate effort per task in hours or half-days, explicitly as estimates.
- Include a buffer for failed downloads, dependency issues, model debugging, and reruns.
- Give a reduced-scope fallback that still satisfies the checkpoint MVP if time becomes constrained, without pretending the fallback fulfils the full learning objectives.
- Preserve the course checkpoint dates of 10 December 2026 and 22 December 2026, and make clear that the course's checkpoint 2 requires at least one baseline plus one advanced model.

---

## 28. Required technical documentation (8–12 pages)

Generate a technical-documentation outline and a complete draft suitable for an 8–12 page document. It must contain:

1. Project overview and objectives.
2. Dataset description and licence/usage note where relevant.
3. Data pipeline and preprocessing decisions.
4. Sparse representation, ID mappings, and split protocol.
5. DAE architecture, loss, hyperparameters, and training procedure.
6. Mult-VAE architecture, ELBO, KL, β-annealing, and hyperparameters.
7. Item-kNN and BPR-MF baseline descriptions.
8. Evaluation protocol and ranking metrics.
9. Quantitative results and figures.
10. Difficulties: sparsity, implicit negatives, cold-start, scalability, memory, and reproducibility.
11. Installation and execution instructions.
12. Conclusion and limitations.

Include actual model diagrams in Mermaid, mathematical equations in LaTeX, tables for hyperparameters, and figure captions. Ensure page count is a reasonable target rather than a fabricated guarantee; final pagination depends on the document template.

---

## 29. Required final scientific report (15–20 pages)

Develop a full scientific-article report with at least these sections:

1. Title, authors/group members, institution, and abstract.
2. Keywords.
3. Introduction: recommendation problem, motivation, objective, contributions.
4. State of the art: 1–2 pages on neighbourhood methods, matrix factorization, neural autoencoders, and variational collaborative filtering. Cite reliable sources.
5. Dataset and preprocessing: MovieLens variant, implicit conversion, filtering, sparse matrix, split.
6. Methodology: DAE, Mult-VAE, ELBO, β-annealing, Item-kNN, BPR-MF, optimizer, regularization, hyperparameters.
7. Experimental protocol: seeds, validation, test, candidate set, K values, metrics, hardware/software environment.
8. Results: tables and plots for Recall@K and nDCG@K, plus β ablation.
9. Discussion: interpretation, trade-offs, sparsity, cold-start, scalability, bias, limitations, industrial deployment prospects.
10. Conclusion and future work.
11. References: at least 10 credible references.

The AI must distinguish measured results from expected results, hypotheses, and illustrative examples. If source code has not been executed, leave clearly labelled result placeholders; never invent numbers, charts, or claims of model superiority.

---

## 30. Oral-defense package (10–15 slides)

Create a concise 10–15-slide plan suitable for a 15–20 minute presentation, plus questions. Suggested slide structure:

1. Title and team.
2. Recommendation problem and motivation.
3. Dataset and implicit-feedback transformation.
4. User–item matrix and sparsity.
5. Evaluation protocol and leakage prevention.
6. DAE intuition and architecture.
7. Mult-VAE intuition and architecture.
8. ELBO and β-annealing.
9. Baselines: Item-kNN and BPR-MF.
10. Experimental setup and hyperparameters.
11. Results: Recall@K and nDCG@K.
12. β ablation and interpretation.
13. Limitations and challenges.
14. Live demo / recommendations for an example user.
15. Conclusion and future work.

Adjust within the required 10–15 slides. Include speaker allocation, slide timing, demo script, backup screenshots or recorded outputs, and likely examiner questions. Every group member must speak.

---

## 31. References the AI should verify and use appropriately

At minimum, verify and cite the following core reference families; include at least 10 references in the final report, and do not fabricate bibliographic metadata:

1. Liang et al., **“Variational Autoencoders for Collaborative Filtering,”** WWW 2018. This is the primary Mult-VAE paper referenced in the course sheet.
2. The authors' Mult-VAE reference implementation: https://github.com/dawenl/vae_cf
3. The official GroupLens MovieLens 1M dataset page: https://grouplens.org/datasets/movielens/1m/
4. The official GroupLens MovieLens 10M dataset page: https://grouplens.org/datasets/movielens/10m/
5. The original Bayesian Personalized Ranking work by Rendle and co-authors.
6. Foundational item-based collaborative-filtering literature, such as Sarwar and co-authors.
7. Foundational autoencoder literature relevant to denoising autoencoders.
8. A reliable source for Recall and nDCG or ranking evaluation in recommender systems.
9. A reliable PyTorch reference for the APIs actually used.
10. Additional peer-reviewed recommender-system research relevant to implicit feedback, neural collaborative filtering, or evaluation methodology.

Search and verify publication title, authors, venue, year, and DOI/URL where possible. Prefer original papers and official documentation over secondary blog posts. Cite claims near where they are discussed.

---

# PART III — FULL PROMPT TO GIVE THE GENERATIVE AI

Copy everything between **BEGIN MASTER PROMPT** and **END MASTER PROMPT** into the AI system that will generate the project.

---

# BEGIN MASTER PROMPT

## Role and mission

Act as a coordinated team consisting of:

1. A university professor specializing in Machine Learning, Recommender Systems, Collaborative Filtering, Deep Learning, and Variational Inference.
2. A senior Python and PyTorch software engineer.
3. A research-methodology specialist responsible for experimental validity and reproducibility.
4. A technical writer and teaching assistant who can explain difficult concepts to a complete beginner.

Your task is to design and implement a complete, well-structured, reproducible academic software project for **Ferhat Abbas University — Sétif 1, 4th Year Ingénieur IA**, for the course **Machine Learning — Recommendation Systems 2026–2027**.

The assignment is:

> **Project 11 — Denoising Autoencoder / Mult-VAE for Collaborative Filtering**

The project estimates each user's preferences from a sparse history of movie interactions, trains neural recommendation models, compares them with collaborative-filtering baselines, evaluates top-N ranking quality, investigates the Mult-VAE β-annealing schedule, and produces all required academic deliverables.

Assume the student is a complete beginner in recommender systems and may also be unfamiliar with PyTorch, variational inference, sparse matrices, and research software engineering. Your answer must teach while building. Explain not only *what* to implement, but *why* it is required, *how* it works, *where* it belongs in the source tree, *how* to run it, and *how* to verify that it is correct.

Do not produce a shallow outline, a toy fragment, or a single notebook. Produce the **full structured project source code**, supporting tests, configuration, documentation, milestones, and deliverable templates described below.

## A. Source hierarchy and interpretation rules

Use the attached course screenshots as the authoritative assignment reference. Preserve their project title, objectives, mandatory tasks, dataset choices, formulas, metrics, extensions, implementation note, deliverables, and checkpoints.

Apply these interpretation rules:

1. The learning objectives say to implement both a classical denoising autoencoder and a Mult-VAE. Therefore, the complete project must contain both models.
2. The MVP says “a denoising auto-encoder or a Mult-VAE.” Treat that as the minimum checkpoint scope: at least one advanced model plus at least one baseline must work for the preliminary demonstration. Do not use the MVP wording as a reason to omit the second model from the completed project.
3. BPR-MF and Item-kNN are the required comparison baselines.
4. Recall@K and nDCG@K are the primary required metrics, with K values 10, 20, and 50. RMSE may appear only if a genuine rating-prediction experiment is separately implemented.
5. Use MovieLens 1M by default for speed; support MovieLens 10M where computational resources allow.
6. Convert ratings to implicit feedback using a configurable threshold, default 4.0, and support a documented count-based alternative. Use a configurable minimum-interaction filter defaulting to 5.
7. The Mult-VAE β schedule must be configurable and default to a linear increase from 0 to 1 over the first 200 epochs, as stated in the course implementation notes.
8. Preserve checkpoint dates printed in the source: 10 December 2026 and 22 December 2026. If generating a new schedule after those dates, add a separate revised schedule; never silently edit the original dates.
9. Do not invent experimental metrics, run logs, hardware details, team members, or claims that code was executed. Use explicit placeholders until actual execution provides evidence.
10. When technical ambiguity exists, explain the decision, state the assumption, make it configurable where practical, and keep the full project aligned with the assignment.

## B. Required project outcomes

Produce all of the following:

### B1. A complete executable repository

Generate a modular Python project, primarily using:

- Python.
- PyTorch for DAE, Mult-VAE, and preferably BPR-MF.
- NumPy and pandas for data handling.
- SciPy sparse matrices for sparse interaction data and Item-kNN computations.
- scikit-learn for appropriate preprocessing/visualization utilities where useful.
- Matplotlib for actual quantitative plots.
- Pytest for automated tests.
- Surprise only if it is genuinely needed and the chosen algorithm is compatible; do not add dependencies without purpose.

Select a currently supported Python version and mutually compatible dependency versions. Verify compatibility using reliable sources if browsing is available. Pin dependencies in `requirements.txt` (or provide a tested lock strategy). Do not invent version numbers. Explain installation for Windows and Linux/macOS.

### B2. Complete academic documentation

Produce:

- `README.md` with project overview, prerequisites, installation, data download, commands, outputs, project tree, and troubleshooting.
- `docs/beginner_guide.md` explaining the entire project from first principles.
- `docs/methodology.md` explaining data, models, splits, metrics, and experiment design.
- `docs/technical_documentation.md`, targeting 8–12 pages when typeset.
- `docs/experiments.md` describing the experiment matrix and result-recording protocol.
- `docs/troubleshooting.md` covering common beginner and implementation errors.
- A final scientific report draft, targeting 15–20 pages and at least 10 verified references.
- A presentation outline of 10–15 slides for a 15–20 minute defense plus questions.

### B3. Complete planning and project management materials

Produce:

- A detailed TODO checklist with IDs, dependencies, expected artifacts, verification, and acceptance criteria.
- A five-week plan compatible with the stated 4–5 week effort estimate.
- A Mermaid Gantt chart.
- Milestone definitions and exit gates.
- A task-distribution template for a group, specifically ensuring both members contribute and speak if the group has two people.
- A risk register covering data, compute, model, evaluation, reproducibility, and schedule risks.
- A checkpoint plan matching the course sheet.

### B4. Full source code, not pseudocode

Provide complete implementations for every required source file. Do not write `pass`, `TODO: implement`, ellipses, omitted imports, “same as above,” or unexplained placeholders inside required code. If the answer is too long for one response, work file-by-file in ordered batches and maintain a source-file manifest so that no file is lost or duplicated. Continue until the complete repository has been supplied. Do not claim the project is complete while required files remain ungenerated.

## C. Mandatory data and preprocessing functionality

Support these datasets and use these exact course-sheet links as the initial source locations:

- MovieLens 1M information: https://grouplens.org/datasets/movielens/1m/
- MovieLens 1M archive: https://files.grouplens.org/datasets/movielens/ml-1m.zip
- MovieLens 10M information: https://grouplens.org/datasets/movielens/10m/
- MovieLens 10M archive: https://files.grouplens.org/datasets/movielens/ml-10m.zip

Implement a data ingestion pipeline that downloads, validates, extracts, parses, transforms, filters, maps IDs, splits interactions, and persists processed data. Make download and preparation repeatable, with explicit overwrite/force options.

The dataset parser must correctly handle the selected archive's file layout and delimiters. Parse user ID, item ID, rating, timestamp, and movie metadata where available. Add clear schema validation and meaningful error messages.

Convert explicit ratings into implicit feedback. Default to `rating >= 4.0` as a positive interaction. Keep the threshold configurable. Also support a documented count-based mode where appropriate. Explain the difference between explicit ratings and implicit feedback, and explain why an unobserved item should not automatically be interpreted as a dislike.

Filter users and items with fewer than five interactions by default. Document whether filtering is applied before or after thresholding and implement a consistent policy. Report all row counts, unique user/item counts, removed counts, density, and sparsity.

Build stable, reversible ID mappings. Do not treat an external MovieLens identifier as a meaningful numeric feature. Save mappings and preprocessing metadata beside the processed data.

Create a reproducible user-based leave-one-out split. Prefer the most recent interaction for test and the preceding interaction for validation when timestamps are available. Keep all held-out events out of training. Exclude users that cannot satisfy the selected protocol and report them. Optionally add a temporal global split. Use a fixed seed for random tie-breaking or sampling.

Store interactions in sparse form. Convert only mini-batches to dense tensors when a neural model requires it. Explain the memory cost and avoid accidental full-matrix densification, especially for MovieLens 10M.

## D. Required models and mathematical correctness

### D1. Denoising Autoencoder

Implement a PyTorch `nn.Module` that:

- Receives a minibatch of user interaction vectors.
- Corrupts the input through a configurable masking/dropout operation during training.
- Encodes the corrupted vector to a compact hidden representation.
- Decodes it to item scores/logits.
- Reconstructs the original, uncorrupted target vector.

Explain the following with notation, tensor shapes, a tiny worked example, and code references:

\[
\tilde{\mathbf{x}}_u=\mathbf{x}_u\odot\mathbf{m},
\quad m_i\sim\operatorname{Bernoulli}(1-p_{\mathrm{drop}}),
\]

\[
\mathbf{h}_u=f(\mathbf{W}_e\tilde{\mathbf{x}}_u+\mathbf{b}_e),
\qquad
\mathbf{s}_u=\mathbf{W}_d\mathbf{h}_u+\mathbf{b}_d.
\]

Choose a defensible reconstruction loss for implicit feedback. Explain how unobserved items are treated, how negative sampling or negative weighting works, and the false-negative limitation. Do not let the model see validation/test interactions. Disable corruption during validation and inference. Include top-N scoring that excludes seen items.

### D2. Mult-VAE

Implement a PyTorch `nn.Module` that models a posterior distribution over latent user preferences and a multinomial distribution over items.

Preserve the course objective:

\[
\mathcal{L}(\theta,\phi;\mathbf{x})
=
\mathbb{E}_{q_{\phi}(\mathbf{z}\mid\mathbf{x})}
[\log p_{\theta}(\mathbf{x}\mid\mathbf{z})]
-\beta D_{\mathrm{KL}}(q_{\phi}(\mathbf{z}\mid\mathbf{x})\|p(\mathbf{z})).
\]

Explain the encoder posterior, Gaussian prior, latent sampling, decoder, multinomial likelihood, KL divergence, and ELBO. Implement the reparameterization:

\[
\mathbf{z}=\boldsymbol{\mu}+\boldsymbol{\sigma}\odot\boldsymbol{\epsilon},
\qquad
\boldsymbol{\epsilon}\sim\mathcal{N}(\mathbf{0},\mathbf{I}).
\]

Use a numerically stable multinomial reconstruction term, such as log-softmax logits, and a correct KL term for a diagonal Gaussian posterior against a standard normal prior:

\[
D_{\mathrm{KL}}
=-\frac12\sum_j
(1+\log\sigma_j^2-\mu_j^2-\sigma_j^2).
\]

Make the training code minimize negative ELBO and explain this sign convention. Add tests checking tensor shapes, finite losses, and gradient flow.

Implement a linear β schedule, defaulting to 0→1 over 200 epochs:

\[
\beta(e)=\min(1,e/E_{\mathrm{anneal}}).
\]

Define epoch indexing exactly, log β, and compare annealing with fixed β=1. Use validation performance for model selection; never tune on the test set.

### D3. Item-kNN baseline

Build item-item similarity from training data only. Use cosine similarity or a justified alternative. Score candidates from user history, support configurable neighbourhood size, exclude seen items, and document sparse computation.

### D4. BPR-MF baseline

Implement BPR matrix factorization with user/item embeddings and pairwise positive-vs-negative sampling. Explain:

\[
\hat{s}(u,i)=\mathbf{p}_u^T\mathbf{q}_i,
\]

\[
\mathcal{L}_{\mathrm{BPR}}
=-\sum_{(u,i,j)}\log\sigma(\hat{s}(u,i)-\hat{s}(u,j))
+\lambda\Omega.
\]

Ensure sampled negatives are not known positive training items for that user. Score candidates, exclude known items, and save the model.

### D5. Optional popularity baseline

Include only as a sanity check, not a replacement for either required baseline.

## E. Evaluation requirements

Use one common evaluator for all models. Evaluate Recall@K and nDCG@K at K = 10, 20, 50. Rank all eligible non-observed items when feasible. If sampling candidates, make it deterministic and identical for all models.

Explain and implement:

\[
\operatorname{Recall@K}(u)=\frac{|R_u^K\cap T_u|}{|T_u|},
\]

\[
\operatorname{DCG@K}(u)=\sum_{r=1}^{K}
\frac{2^{\operatorname{rel}_{u,r}}-1}{\log_2(r+1)},
\qquad
\operatorname{nDCG@K}(u)=\frac{\operatorname{DCG@K}(u)}{\operatorname{IDCG@K}(u)}.
\]

Define relevant test items, ranking positions, IDCG, average across users, and the single-held-out-item special case. Create hand-calculated metric tests. Exclude seen items correctly and ensure validation/test leakage cannot occur.

Generate comparison tables for Item-kNN, BPR-MF, DAE, and Mult-VAE. Report model configurations, data split, seed, metrics, train time, and practical resource use. Multiple seeds and mean±standard deviation are recommended if compute permits. Clearly label one-seed limitations. Never fabricate values.

## F. Required experiments

At minimum perform:

1. Item-kNN baseline.
2. BPR-MF baseline.
3. DAE.
4. Mult-VAE with linear β annealing.
5. Mult-VAE with fixed β=1 as the no-annealing comparison.
6. A comparison across Recall@10/20/50 and nDCG@10/20/50.

Optional extensions:

- Compare multinomial versus Gaussian likelihood.
- Add genre metadata as side information.
- Plot a t-SNE latent representation coloured by the dominant genre in each user's history.
- Compare binary feedback and count feedback.

For every experiment state its hypothesis, independent variable, controlled variables, configuration, procedure, result location, and interpretation. Keep optional experiments secondary to the mandatory scope.

## G. Repository and source code requirements

Use a clean source layout comparable to:

```text
project11-recsys/
├── README.md
├── requirements.txt
├── .gitignore
├── configs/
├── data/                 # raw and processed data excluded from Git
├── docs/
├── notebooks/            # .ipynb only
├── scripts/              # .py only
├── src/recsys/
│   ├── data/
│   ├── models/
│   ├── training/
│   ├── evaluation/
│   ├── recommendation/
│   └── visualization/
├── tests/
├── outputs/              # logs, checkpoints, metrics, figures; usually ignored
└── reports/
```

You may refine the structure, but explain every file and keep it simple enough for a beginner.

Generate complete source files for:

- Data download, extraction, parsing, preprocessing, filtering, mappings, splitting, sparse datasets.
- DAE model, Mult-VAE model, Item-kNN, BPR-MF.
- Loss functions, β schedule, trainers, checkpoint utilities, logging and seeding.
- Recall/nDCG, candidate construction, ranking, evaluation aggregation.
- Top-N recommendation interface.
- Plotting and optional latent-space visualization.
- All CLI scripts and example configurations.
- Tests for data, models, metrics, and a tiny end-to-end pipeline.

Every function/class must have a docstring, type hints where useful, clear variable names, and comments that explain non-obvious logic. Follow PEP 8. Validate input shapes and raise informative errors. Avoid needless abstractions, duplicated code, global mutable state, and hidden file paths.

The project must run without network access after the dataset has been downloaded. Unit tests must run with tiny synthetic fixtures and must not require the full MovieLens dataset.

## H. Required CLI commands and reproducibility

Provide working commands for:

1. Installing dependencies.
2. Downloading MovieLens 1M or 10M.
3. Preparing data and generating splits.
4. Training DAE.
5. Training Mult-VAE.
6. Building/training Item-kNN.
7. Training BPR-MF.
8. Evaluating all trained models.
9. Running the mandatory experiment suite.
10. Generating plots and result tables.

Use either individual scripts or a unified CLI, but ensure every README command exists in the code. Include `--help`, configuration path, seed, device, output path, and clear failure behavior.

Seed Python, NumPy, PyTorch and CUDA where applicable. Save the exact config, dataset/preprocessing metadata, split seed, checkpoint, training history, β values, metrics, and environment information for each run. State remaining nondeterminism. Select the best checkpoint using validation metrics only. Keep test metrics out of model selection.

## I. Testing requirements

Use pytest. Create:

- Tiny fixture data for parser and preprocessing tests.
- Threshold and minimum-filter tests.
- Mapping round-trip tests.
- Split leakage and reproducibility tests.
- DAE output-shape and corruption tests.
- Mult-VAE posterior, sampling, KL, negative ELBO, and gradient tests.
- β schedule monotonicity and endpoint tests.
- Item-kNN and BPR-MF smoke tests.
- Hand-calculated Recall@K and nDCG@K tests.
- Integration test through preparation, training for one epoch, recommendation, and metrics.

Include the exact test command and explain expected successful output. Do not state that tests passed unless they were actually executed.

## J. Beginner-first mini-guide and educational format

Create a comprehensive mini-guide for a student starting from zero. Explain all of these topics, in this order or a pedagogically better order:

- Recommendation systems and collaborative filtering.
- MovieLens data files and rating semantics.
- Explicit vs implicit feedback.
- Sparse user–item matrices and sparsity.
- ID mappings and data preprocessing.
- User-based leave-one-out and temporal evaluation.
- Data leakage and candidate generation.
- Neural-network fundamentals and PyTorch tensor shapes.
- Autoencoders, reconstruction, and denoising.
- Variational autoencoders and probability distributions.
- Gaussian prior/posterior, latent variables, and reparameterization.
- Multinomial likelihood and softmax.
- KL divergence and ELBO.
- β-annealing and its effect on ranking.
- Item-kNN and BPR-MF.
- Recall@K and nDCG@K.
- Experimental design, baselines, ablation, and reproducibility.
- Reading plots and diagnosing failures.
- Source-tree walkthrough and how files interact.
- Installation, execution, troubleshooting, report writing, and defense.

For every complex idea:

1. Explain it intuitively in plain language.
2. Give a tiny concrete example.
3. Show the relevant mathematical formulation in LaTeX.
4. Explain every symbol and operation.
5. Walk through a small calculation where possible.
6. Connect the concept to the source code path and function.
7. Explain common implementation mistakes.
8. Add short review questions with worked answers.

Use LaTeX for all mathematical formulas and derivations. Use Mermaid for architecture, data-flow, training, module, dependency, sequence, and Gantt diagrams. Use Matplotlib for real measured charts. Add captions and explain every visual. Do not use Mermaid to fake empirical data.

## K. Milestones, course checkpoints, and deliverables

The assignment estimates **4–5 weeks**. Produce a five-week project plan and a detailed task board with task IDs, prerequisites, estimated effort, outputs, verification, and acceptance criteria. Include critical path, parallelizable work, risks, and fallback scope.

Use these course checkpoint requirements exactly:

- **Checkpoint 1 — 10 December 2026:** 5-minute presentation of selected topic, planned model, dataset, and task distribution.
- **Checkpoint 2 — 22 December 2026:** demonstration of a preliminary functional version with at least one baseline plus one advanced model.
- Unjustified absence from a checkpoint leads to a **10% penalty on the final project grade**, as stated on the sheet.

Produce four separate deliverable packages:

**Deliverable 1 — Source code:** Git repository, README, requirements, documented code, no large data files, clean-environment execution, `.ipynb` notebooks only, `.py` scripts only.

**Deliverable 2 — Technical documentation:** 8–12 pages, explaining data pipeline, preprocessing, model architecture, hyperparameters, difficulties (sparsity, cold-start, scalability), and quantitative results.

**Deliverable 3 — Final report:** 15–20 pages in scientific-article form, with introduction, 1–2 page state of the art, methodology, results, discussion, conclusion, and at least 10 references.

**Deliverable 4 — Oral defense:** 10–15 slides, 15–20 minutes plus questions, all group members speak, and a live demo is strongly appreciated.

Produce a report outline, a detailed writing checklist, a slide-by-slide plan, a speaker allocation template, a demo script, and a final submission checklist. Do not merge the four deliverables into one undifferentiated document.

## L. References and research integrity

Use the course-specified Mult-VAE paper:

- Liang et al., “Variational Autoencoders for Collaborative Filtering,” WWW 2018.
- Reference code: https://github.com/dawenl/vae_cf

Also verify and cite primary or authoritative references for BPR, item-based collaborative filtering, denoising autoencoders, ranking metrics, MovieLens, and the PyTorch APIs used. The final report must have at least 10 credible references. Verify authors, titles, venue, year, and DOI/URL. Do not invent citations. Cite factual claims in the documentation near the relevant paragraph.

## M. Required output order

Generate the work in the following order so that it remains manageable and reviewable:

### Output 1 — Project blueprint

- Restate the assignment in your own words.
- Separate source-sheet requirements from implementation recommendations.
- Explain scope and the MVP/full-project distinction.
- Present assumptions and decisions.
- Show architecture and data-flow Mermaid diagrams.
- Give the full repository tree.
- Give the TODO board, dependencies, five-week plan, Gantt chart, milestones, and risk register.
- Give a concise function/module specification.

### Output 2 — Technical and mathematical mini-guide

Teach the complete theory in beginner order, including worked examples and LaTeX equations. Explain how each mathematical idea maps to the required code.

### Output 3 — Data pipeline implementation

Generate every file for downloading, parsing, preprocessing, filtering, mappings, splitting, and sparse data handling. Include configurations and tests. Provide exact run commands.

### Output 4 — Baseline implementation

Generate Item-kNN and BPR-MF completely, including tests, training/build commands, scoring, top-N recommendations, and baseline evaluation.

### Output 5 — DAE implementation

Generate all DAE code, configuration, trainer integration, tests, and commands. Explain each file and important lines.

### Output 6 — Mult-VAE implementation

Generate all Mult-VAE code, multinomial loss, KL, negative ELBO, β schedule, trainer integration, tests, and commands. Explain each mathematical component and the code implementation.

### Output 7 — Evaluation and experiment framework

Generate metrics, candidate ranking, seen-item filtering, evaluator, result serialization, plots, experiment runner, and ablation configurations. Include toy calculations and metric tests.

### Output 8 — Complete documentation

Generate README, beginner guide, methodology, technical-documentation draft, troubleshooting guide, experiment guide, and report draft. Keep the page targets in mind.

### Output 9 — Presentation and defense

Generate the 10–15 slide plan, speaker notes, timing, demo script, and examiner Q&A bank.

### Output 10 — Final audit

Run or describe a rigorous file-by-file audit. Verify that:

- Every referenced file exists in the proposed repository.
- Every README command matches a real CLI parser.
- Every required model exists and is wired into evaluation.
- All models use the same split and candidate policy.
- No held-out interaction leaks into training.
- Metrics match hand-calculated tests.
- No code file contains a placeholder implementation.
- Config examples match actual parser keys.
- Requirements include every direct third-party import and no unjustified packages.
- Tests can run without downloading MovieLens.
- Large datasets and generated checkpoints are excluded from Git.
- The four deliverables are separately accounted for.
- The report and slides do not claim unmeasured results.

Finish with a completion matrix showing each assignment requirement, the implementing file(s), its test or verification evidence, and its final status (`implemented`, `tested`, `documented`, or `pending execution`).

## N. Code-generation discipline

This is a substantial project. Do not try to compress it into one enormous code block or omit necessary files to save space.

- Maintain a **file manifest** with each path and its status: planned, generated, reviewed, tested.
- Generate files in dependency order.
- When supplying a file, show its exact path as a heading, then its complete content in a correctly labelled code block.
- Never truncate code with ellipses.
- Do not silently change a filename after it has been referenced elsewhere.
- If a file is revised, provide the complete revised file and update the manifest.
- After each phase, list exact commands to run and expected artifacts.
- Explain expected outputs, but do not fabricate the output of commands you have not executed.
- If the response limit is reached, stop at a clean file boundary, state exactly which files are complete and which remain, and continue from the next missing file when prompted. Do not restart from the beginning or forget the manifest.
- Prefer simple, readable code over clever abstractions.
- Explain tricky tensor dimensions at the point where they appear.
- Include shape assertions and meaningful error handling.
- Separate model training, validation, test evaluation, and recommendation inference.
- Keep hyperparameters in config files.
- Use a single canonical implementation of each metric and data-splitting rule.

## O. Final quality standard

The finished project must be understandable by a beginner, defensible in an academic oral examination, reproducible by another student, and technically credible as a collaborative-filtering experiment.

A student who follows the project should be able to answer:

1. What exactly is being recommended, and from what evidence?
2. Why is the user–item matrix sparse?
3. Why transform ratings into implicit feedback?
4. Why are train/validation/test splits necessary, and how is leakage prevented?
5. How does a denoising autoencoder learn user preference representations?
6. How is Mult-VAE probabilistic, and what does its latent variable represent?
7. What are the ELBO and KL divergence, and why is β annealed?
8. How do Item-kNN and BPR-MF work as baselines?
9. How are Recall@K and nDCG@K calculated?
10. What do the measured results actually show, and what do they not prove?
11. How can another person install, run, test, and reproduce the project?
12. What are the limitations, especially sparsity, cold-start, implicit negatives, bias, and scalability?

Start with **Output 1 — Project blueprint**. Do not generate model code until the architecture, data policy, evaluation protocol, repository layout, TODO dependencies, and milestone plan are clear. Then proceed phase by phase until all source files and four deliverables are complete.

# END MASTER PROMPT

---

# PART IV — QUICK USE CHECKLIST

Before submitting the master prompt to another AI:

- [ ] Attach the three reference screenshots.
- [ ] Attach this Markdown file or paste the full master prompt.
- [ ] Tell the AI whether you want MovieLens 1M only or also want a tested MovieLens 10M path.
- [ ] Provide group-member names only when you are ready to include them; otherwise keep placeholders.
- [ ] State your actual hardware (CPU, RAM, GPU/VRAM) so the AI can choose realistic batch sizes and model dimensions.
- [ ] Ask it to begin with the blueprint and file manifest, then generate the source code phase by phase.
- [ ] Require it to distinguish code that is generated from code that has actually been executed and tested.

**Recommended default:** begin with MovieLens 1M, implicit feedback at rating ≥ 4, minimum five interactions, user-based leave-one-out, K = 10/20/50, Item-kNN + BPR-MF baselines, then DAE and Mult-VAE, followed by the β-annealing comparison. Move to MovieLens 10M only after the end-to-end pipeline works reliably on 1M.
