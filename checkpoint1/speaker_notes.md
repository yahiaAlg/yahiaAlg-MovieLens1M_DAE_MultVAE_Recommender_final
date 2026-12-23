# Checkpoint 1 speaker notes (10 slides, about 5 minutes)

The task split is a proposal. Change it on slide 10 if you divided the work differently. Rehearse with a timer; if you run long, shorten slides 5 and 8.

**1. Title. Serine (15 s).** "Good morning. We are Group 1, Serine and Yahia. Our project is number 11: a denoising autoencoder and a Mult-VAE for collaborative filtering."

**2. Topic and problem. Serine (35 s).** "A platform has thousands of movies, and a user has seen only a few. We want to suggest the ones they are likely to want next. We use only behaviour: people with similar histories tend to like similar things. An autoencoder takes a user's history, rebuilds it, and the rebuilt values give a score to every movie. Our question is whether this ranks better than classical methods."

**3. User vector. Serine (30 s).** "Here is a made-up example with five movies. A was rated 5 and B was rated 4, so both become 1. C was rated 2, so it is 0, like D and E, which were never rated. So a 0 does not mean the user dislikes the movie. It only means we have no positive signal."

**4. Planned models. Yahia (20 s).** "We plan two baselines, Item-kNN and BPR-MF, and two neural models, the denoising autoencoder and the Mult-VAE. Popularity is there to check that the pipeline works."

**5. Baselines. Yahia (35 s).** "Item-kNN takes the movies you liked and finds others that the same people tend to like. It adds up the similarities and ranks them. BPR-MF learns a short list of numbers for each user and each movie. Their dot product is the score, and training pushes a liked movie above one with no positive signal."

**6. DAE. Yahia (35 s).** "The denoising autoencoder gets a damaged input: about half of the liked movies are hidden. It compresses what is left into 200 numbers and then must rebuild the full vector. Because it cannot simply copy the input, it has to learn which movies go together."

**7. Mult-VAE. Yahia (45 s).** "In the Mult-VAE, the encoder does not give one code. It gives a mean and a variance, which describe a range of likely codes. We sample one and decode it into a probability for every movie, so movies compete with each other. The loss has two parts: how badly we explain the user's movies, and β times the distance from a standard normal. β starts at 0 and rises to 1, so the model first learns to reconstruct."

**8. Dataset and evaluation. Serine (35 s).** "We use MovieLens 1M, with about one million ratings. We keep ratings of 4 or more, and users and movies with at least 5 of them. We rank all movies and check where the held-out one lands. Recall@K asks if it is in the top K. nDCG@K also rewards a higher position."

**9. Split. Serine (25 s).** "We respect time. For each user, the latest liked movie is for test, the one before it for validation, and all earlier ones for training. We choose settings on validation and use test at the end."

**10. Tasks and next steps. Serine (20 s).** "This is how we share the work. Our next step is a working pipeline with at least one baseline and one advanced model. Thank you."
