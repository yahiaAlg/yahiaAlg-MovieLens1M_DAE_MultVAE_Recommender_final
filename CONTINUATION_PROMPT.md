# Continuation prompt

**Done on 23 December 2026:** the work below has been carried out. Kept for reference.

Attach `project11-handoff.zip` to a new chat, turn on the Gamma connector, and paste everything below.

---

I'm attaching `project11-handoff.zip`, our Recommendation Systems project (Project 11: DAE / Mult-VAE on MovieLens 1M). Group 1: Mansouri Nour El Houda Serine (leader), Benhah Yahia.

Please build the materials for our two course checkpoints from this codebase and its results.

**Read first:** `PROJECT_SUMMARY.md`, `docs/HANDOFF.md`, `checkpoint1/README.md`, `checkpoint2/README.md`, then the report in `docs/`. Course requirements are in `docs/source_requirements.md`.

**Task distribution** (edit before sending, or leave blank and propose one, clearly marked as a proposal for us to confirm):
- Serine: ______
- Yahia: ______

**Checkpoint 1** (course date 10 December 2026), into `checkpoint1/`:
- A 5-minute presentation, 5–6 slides: topic and problem, planned models (baselines Item-kNN and BPR-MF; DAE and Mult-VAE), dataset and preprocessing, evaluation protocol, task distribution.
- It presents the plan, so no results.
- Speaker notes split between both of us.

**Checkpoint 2** (course date 22 December 2026), into `checkpoint2/`:
- A short deck, 6–8 slides: goal, pipeline, BPR-MF as baseline, DAE and Mult-VAE, results, limitations, next steps.
- `demo.md`: exact commands from a fresh clone, showing recommendations for the same user from BPR-MF and DAE with `scripts/recommend.py`, plus a fallback if the live demo fails.
- Check that the saved checkpoints load against freshly prepared data. If you can't download MovieLens, say so and give me the command to run.

**Slides:** build them with the Gamma connector. Give it our text to keep as written, with a plain academic theme and no generated images or charts of data. Result tables must match the CSV files in `checkpoint2/results/`. Export to PowerPoint into the matching folder; if the file can't be downloaded into your workspace, give me the links. Show me the slide text before generating, so we don't spend credits twice.

**Rules:**
- Use only numbers from the result files. Don't retrain, tune or rerun test.
- State that there is one seed, the models are untuned, and the β = 0.2 result is validation only.
- Keep it simple enough for both of us to explain, and add 8–10 likely questions with short answers.

**Finish** by updating `docs/HANDOFF.md`, committing (no checkpoints or data in Git) and giving me the updated zip.
