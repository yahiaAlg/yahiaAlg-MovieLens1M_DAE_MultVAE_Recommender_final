# Likely questions

**Why remove movies already seen?** We recommend new movies; seen ones would take up places in the top K.

**DAE or Mult-VAE: what is the difference?** The DAE maps a corrupted history to one fixed code. The Mult-VAE maps a history to a distribution, samples from it in training, and adds a KL penalty.

**Why anneal β?** So the model first learns to reconstruct and is constrained gradually. Our best default checkpoint was saved at β = 0.645, not at 1.

**Why did the DAE beat Mult-VAE?** Our experiments do not settle it. The DAE uses a different loss, β = 1 was not Mult-VAE's best setting, and neither model was tuned.

**What does Recall@K mean with one held-out movie?** 1 if it is in the top K, else 0, averaged over users: a hit rate.

**How is nDCG@K computed here?** 1 / log2(rank + 1) if the rank is at most K, else 0, averaged over users.

**Are the differences significant?** DAE against the others on Recall@20 is about 0.018, larger than the rough sampling error. Mult-VAE and BPR-MF cannot be told apart. This ignores variation between seeds, and no paired test was run.

**Why are test scores lower than validation scores?** The test movie is later in time and the validation movie is not part of the input. That is the likely reason; we did not test it separately.

**What about a new user or a new movie?** A new movie has no interactions, so these models cannot rank it usefully. A new user with a few likes works with Item-kNN, DAE and Mult-VAE; BPR-MF needs retraining.

**Why rank all movies and not a sample?** Sampled ranking can change which model looks better.
