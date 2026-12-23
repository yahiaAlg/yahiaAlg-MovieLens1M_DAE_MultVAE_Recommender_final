# Checkpoint 2 speaker notes

Slide ownership is a proposal.

1. **Serine.** "This is our preliminary functional version."
2. **Serine.** "The same data, split and evaluator serve every model, so the comparison is fair. The split is chronological for each user."
3. **Yahia.** "Item-kNN and BPR-MF are the baselines. The DAE and the Mult-VAE are the advanced models."
4. **Serine.** "On test, the DAE is best: it finds the held-out movie in the top 20 for 14.3% of users, against 12.5% for BPR-MF. These are one-seed results with untuned models."
5. **Yahia.** "On validation, a weaker KL penalty helped. Capping β at 0.2 gave 0.0623, against 0.0590 for the default. We did not run that model on test."
6. **Yahia runs the demo, Serine explains the output.** See `demo.md`.
7. **Serine.** "Next we tune all models on validation, repeat with more seeds and write the documentation."
