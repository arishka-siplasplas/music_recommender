# Two-Stage Music Recommendation and Learning-to-Rank Pipeline

This repository contains a reproducible experimental notebook on music recommendation from implicit listening histories. The project compares several recommendation strategies — memory-based collaborative filtering, latent factor models, sparse matrix optimisation, and a two-stage learning-to-rank pipeline — under the same chronological evaluation protocol.

The central research question is:

> Can fast collaborative-filtering models be used as candidate generators and then improved by a stronger supervised ranking model?

The notebook shows that simple recommendation baselines provide useful but limited ranking quality, while a CatBoost-based second-stage model substantially improves MAP@20 on the candidate set.


## Table of Contents

- [Repository Structure](#repository-structure)
- [Project Overview](#project-overview)
- [Dataset](#dataset)
- [Evaluation Protocol](#evaluation-protocol)
- [Metric: MAP@k](#metric-mapk)
- [Part 1 — User-to-User Collaborative Filtering](#part-1--user-to-user-collaborative-filtering)
- [Part 2 — Latent Factor Models](#part-2--latent-factor-models)
- [Part 3 — Two-Stage Candidate Generation and Re-Ranking](#part-3--two-stage-candidate-generation-and-re-ranking)
- [Results Summary](#results-summary)
- [Key Findings](#key-findings)
- [Limitations](#limitations)
- [Dependencies](#dependencies)
- [How to Run](#how-to-run)
- [AI Disclosure](#ai-disclosure)

## Repository Structure

```text
two-stage-music-recommender/
│
├── music_recommendation_pipeline.ipynb   # Main experimental notebook
├── README.md                             # Project description
│
├── music_dataset.csv                     # User-track listening history; expected input file
└── tracks_info.csv                       # Track metadata; expected input file
```


The CSV files are required to reproduce the experiments. They are treated as input data and should be placed in the repository root unless the notebook paths are changed.

## Project Overview

The project investigates recommendation algorithms for a music-listening dataset where interactions are represented as implicit positive feedback: a row indicates that a user listened to a track. The task is to recommend tracks that are likely to appear in the user's future listening history.

The experimental pipeline consists of three stages:

1. **Memory-based collaborative filtering** using User-to-User similarity with the Jaccard coefficient.
2. **Latent factor modelling** using matrix factorisation trained with SGD, ALS, and iALS.
3. **Second-stage re-ranking** where fast recommender models generate candidate tracks, and CatBoost models rank these candidates using engineered user-item features.

The notebook is implemented in Python with NumPy, pandas, SciPy, scikit-learn, and CatBoost.

## Dataset

The project uses two tabular files:

| File | Description |
| --- | --- |
| `music_dataset.csv` | User-track interaction table with columns `userId` and `trackId`. Each row corresponds to one observed listening event. |
| `tracks_info.csv` | Track metadata table with columns `id`, `name`, and `artists`. Used for qualitative inspection of recommendations and latent nearest neighbours. |

The interaction matrix is binary: an observed user-track pair is encoded as `1`, and all unobserved pairs are treated as missing rather than explicit negative feedback.

## Evaluation Protocol

The notebook uses a chronological hold-out split at the user level:

1. For every user, the last 50 listened tracks are assigned to the test period.
2. The remaining interactions are used for training.
3. Test tracks that never appear in the training item vocabulary are removed from the test set.
4. Track IDs are re-encoded after filtering so that matrix-based models can operate on compact integer indices.
5. All recommendation models are evaluated on the same test users and the same relevance lists.

This protocol is more realistic than a random interaction split because it evaluates whether the model can predict later user behaviour from earlier listening history.

## Metric: MAP@k

Recommendation quality is measured with mean average precision at `k`:

```text
MAP@k = mean over users of AP@k
```

For each user, average precision rewards relevant tracks that appear earlier in the recommendation list. The notebook reports results mainly at `k = 20`, while also comparing MAP@k for several values of `k`.

## Part 1 — User-to-User Collaborative Filtering

### Method

The first model is a memory-based recommender. For a target user, it:

1. Computes similarity between the target user and all other users.
2. Selects neighbours whose similarity exceeds a threshold.
3. Aggregates neighbours' listened tracks weighted by similarity.
4. Removes tracks already seen in the training history.
5. Returns the top-ranked unseen tracks.

User similarity is computed with the Jaccard coefficient:

```text
s(u, v) = |I_u ∩ I_v| / |I_u ∪ I_v|
```

where `I_u` and `I_v` are the sets of tracks listened to by users `u` and `v`.

### Baselines

The User-to-User model is compared with two simple baselines:

| Baseline | Description |
| --- | --- |
| Random | Recommends a random permutation of tracks. |
| Popular | Recommends globally most listened tracks. |

### Sparse Matrix Optimisation

The notebook also implements a sparse version of the User-to-User recommender using `scipy.sparse.csr_matrix`. This addresses the fact that the user-item interaction matrix is highly sparse.

Observed efficiency improvement:

| Representation | Runtime | Matrix memory |
| --- | ---: | ---: |
| Dense matrix | 4.39 s | 123.8 MB |
| Sparse CSR matrix | 1.20 s | 1.5 MB |

The sparse implementation preserves the same MAP@20 while reducing memory use and improving runtime.

## Part 2 — Latent Factor Models

### Objective

The second part studies matrix factorisation models. Each user and each track are represented by latent vectors:

```text
r_hat_ui = <p_u, q_i>
```

where:

- `p_u` is the latent vector of user `u`;
- `q_i` is the latent vector of item `i`;
- the score is the dot product between user and item embeddings.

The model is trained with a squared-error objective and L2 regularisation over observed interactions.

### Optimisation Methods

Three optimisation strategies are implemented and compared:

| Method | Description |
| --- | --- |
| SGD | Updates user and item vectors from individual observed interactions. |
| ALS | Alternates between solving for all user vectors with fixed item vectors and all item vectors with fixed user vectors. |
| iALS | Uses an implicit-feedback formulation with confidence weighting controlled by `alpha`. |

### Hyperparameter Search

The notebook compares latent dimensions and iteration counts:

- dimensions: `16`, `32`, `64`;
- iterations: `3`, `5`, `10`, `15`;
- regularisation: `lambda = 0.01`;
- best ALS configuration in the notebook: `dim = 32`, `15` iterations;
- best iALS configuration in the notebook: `dim = 16`, `alpha = 10`.

### Qualitative Check

After training the latent factor model, the notebook inspects nearest neighbours in the learned item embedding space for a selected track. This gives a qualitative sanity check: if training is meaningful, tracks with similar listening patterns should appear close to each other in the latent space.

## Part 3 — Two-Stage Candidate Generation and Re-Ranking

The final part builds a two-stage recommendation pipeline.

### Stage 1: Candidate Generation

Two fast models generate candidate tracks for each user:

1. Latent factor model trained with ALS.
2. User-to-User collaborative filtering.

For every user, the pipeline takes the top 100 recommendations from each model and forms their union. This produces a smaller candidate set that can be processed by a stronger ranking model.

The average number of candidates per user is approximately determined by the union of these two top-100 lists.

### Stage 2: Feature Construction

For each `(user, track)` candidate pair, the notebook constructs a supervised ranking dataset with the following features:

| Feature | Description |
| --- | --- |
| `userId` | Encoded user identifier. |
| `trackId` | Encoded track identifier. |
| `cosine_sim` | Cosine similarity between ALS user and item embeddings. |
| `mean_jaccard` | Mean Jaccard similarity between the user and other users. |
| `track_popularity` | Fraction of users who listened to the track in the training set. |
| `user_n_tracks` | Number of tracks listened to by the user in the training set. |

The target is binary:

```text
1 if the candidate track appears in the user's held-out last-50 tracks,
0 otherwise
```

The resulting ranking dataset contains:

| Property | Value |
| --- | ---: |
| Number of candidate pairs | 45,355 |
| Number of features | 6 |
| Positive rate | 0.0043 |
| Train size | 27,213 |
| Test size | 18,142 |

The low positive rate reflects the difficulty of the recommendation task: only a small fraction of candidate tracks are actually present in the held-out listening period.

### CatBoost Classifier

The first re-ranking model is `CatBoostClassifier` with:

| Parameter | Value |
| --- | --- |
| Iterations | 500 |
| Depth | 6 |
| Learning rate | 0.05 |
| Random seed | 42 |

The model predicts the probability that a candidate item is relevant and ranks candidate tracks by this probability.

### CatBoost Ranker

The second re-ranking model uses CatBoost with the `YetiRank` loss. It is trained on the same feature matrix with user-level group IDs.

The ranking model is evaluated with the same MAP@20 procedure as the classifier and the baseline recommenders.

## Results Summary

| Method | Evaluation setup | MAP@20 |
| --- | --- | ---: |
| Random baseline | Full item recommendation | 0.0000 |
| Popular baseline | Full item recommendation | 0.0008 |
| User-to-User, Jaccard | Full item recommendation | 0.0012 |
| Best SGD latent factor model | Full item recommendation | 0.0003 |
| Best ALS latent factor model | Full item recommendation | 0.0016 |
| Best iALS model | Full item recommendation | 0.0016 |
| User-to-User, fair candidate-set comparison | Candidate-set re-ranking evaluation | 0.0009 |
| ALS latent factor model, fair candidate-set comparison | Candidate-set re-ranking evaluation | 0.0016 |
| CatBoostClassifier re-ranker | Candidate-set re-ranking evaluation | 0.0079 |
| CatBoost YetiRank re-ranker | Candidate-set re-ranking evaluation | 0.0078 |

## Key Findings

1. **Personalised collaborative filtering outperforms non-personalised baselines.**  
   User-to-User recommendation with Jaccard similarity achieves higher MAP@20 than random and popularity-based recommendation.

2. **Sparse matrix representation is important for recommender systems.**  
   The sparse implementation gives the same recommendation quality as the dense version while reducing memory usage from 123.8 MB to 1.5 MB and improving runtime from 4.39 s to 1.20 s.

3. **ALS is more reliable than SGD in this setting.**  
   ALS reaches the strongest latent-factor result in the notebook, while SGD remains sensitive to iteration count and produces lower MAP@20.

4. **iALS is competitive with ALS.**  
   The best iALS configuration reaches MAP@20 comparable to the best ALS model, suggesting that an implicit-feedback formulation is appropriate for this type of data.

5. **Second-stage ranking improves recommendation quality.**  
   CatBoost re-ranking substantially improves MAP@20 compared with the fast candidate generators evaluated on the same candidate set.

6. **A ranking loss did not outperform classification in this experiment.**  
   CatBoost with YetiRank achieves MAP@20 close to the classifier but does not improve over it in the reported run.

## Limitations

- The dataset contains implicit positive interactions only; unobserved user-item pairs are missing feedback, not reliable negative labels.
- The ranking dataset is highly imbalanced, with a positive rate of only 0.0043.
- The evaluation uses a single chronological hold-out split rather than repeated temporal validation.
- The reported models are intentionally lightweight and implemented in a notebook format, not as a production recommender system.
- Candidate generation is limited to User-to-User and ALS models; approximate nearest neighbour retrieval or larger candidate pools were not explored.
- Absolute MAP@20 values are low, so the main result should be interpreted as a relative comparison between methods under the same protocol.

## Possible Extensions

Several follow-up directions could make this project stronger:

- Add negative sampling strategies for implicit feedback.
- Compare additional ranking objectives, such as pairwise or listwise losses.
- Tune CatBoost hyperparameters under group-aware validation.
- Add item-content features from track metadata.
- Evaluate diversity and novelty in addition to MAP@k.
- Package the pipeline into reusable modules instead of a single notebook.
- Add an approximate nearest-neighbour index for scalable candidate retrieval.

## Dependencies

Install the required Python packages:

```bash
pip install pandas numpy scipy scikit-learn matplotlib seaborn tqdm catboost
```

Recommended environment:

```text
Python 3.10+
Jupyter Notebook or JupyterLab
```

## How to Run

1. Clone the repository.
2. Place `music_dataset.csv` and `tracks_info.csv` in the repository root.
3. Open `music_recommendation_pipeline.ipynb`.
4. Run the notebook cells in order.
5. Inspect MAP@k plots, sparse/dense efficiency comparison, latent factor results, and CatBoost re-ranking metrics.

## AI Disclosure

AI assistance was used to formalise the repository README and improve the presentation of the project. The experimental setup, code structure, and reported metric values are taken from the provided notebook outputs.
