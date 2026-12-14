# Recommending music from listening history

Can a learned ranker beat a list built from similar listeners? On these 241 users, the simplest personalized method won.

| Scoring method | MAP@20 |
| --- | ---: |
| Jaccard neighbours | **0.01741** |
| CatBoost classifier | 0.01253 |
| Popularity | 0.00940 |
| CatBoost YetiRank | 0.00813 |
| Implicit ALS | 0.00431 |

The [notebook](music_recommendation_pipeline.ipynb) hides 50 random tracks per listener. Rows are sorted by track ID and have no timestamp, so this measures recovery of missing listens. It cannot tell us what someone will play next.

I pool the top 100 unseen tracks from each of three generators. Every method scores this same shortlist. The rankers learn from 144 users, use 48 for early stopping and see 49 at evaluation. All users contribute their visible history to the generators.

**Retrieval is the bottleneck.** Only 200 of the 2,450 hidden test tracks appeared in the shortlists. Even a perfect ranker would miss the rest. I'd test broader candidate sets before adding ranking features.

## Reproduce the comparison

Both CSVs are included. The experiment uses `music_dataset.csv`. Track names and artists are in `tracks_info.csv`.

```bash
python -m pip install -r requirements.txt
jupyter lab music_recommendation_pipeline.ipynb
```

The [earlier coursework notebook](https://github.com/arishka-siplasplas/music_recommender/blob/0fb8700bf689e7a2915233646d9cc40bd568d7ad/music_recommendation_pipeline.ipynb) includes the dense and sparse implementations and SGD experiments. Its ranking comparison used different candidate pools and is superseded by this evaluation.
