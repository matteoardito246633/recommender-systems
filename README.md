# TikTok-style recommender: retrieval → ranking → reordering

Elective *Recommender Systems*. A feed recommender for the synthetic TikTok-style dataset that answers
**"which videos should appear at the top of a user's feed?"**, evaluated with NDCG@10 and Recall@10 on a
temporal split, compared with a popularity baseline and with a sequential transformer (SASRec).

## Folder structure

```
elective recommender system/
├── project_data/               users.csv, videos.csv, interactions.csv   (not in git)
├── self_study/                 practice notebooks
├── src/
│   ├── config.py               paths, split dates, all hyper-parameters
│   ├── data.py                 loading, graded relevance, temporal split, ground truth, Catalog
│   ├── content.py              video content vectors (category + TF-IDF hashtags)
│   ├── als.py                  implicit ALS (Hu, Koren & Volinsky 2008), NumPy
│   ├── features.py             item state, per-user features, candidate generation
│   ├── ranker.py               LightGBM LambdaRank ranking model
│   ├── rerank.py               category cap and MMR reordering
│   ├── sasrec.py               SASRec comparison model (Kang & McAuley 2018), PyTorch
│   ├── metrics.py              NDCG, Recall, coverage, novelty, ILS, bootstrap CIs
│   ├── tuning.py               validation experiments used in the notebook
│   └── pipeline.py             end-to-end run + live_recommend() for the demo
├── recommender_project.ipynb   main notebook: data, method, results, discussion
├── build_notebook.py           regenerates the notebook from source
├── app.py                      Streamlit demo
├── models/                     trained artefacts for the demo (generated, not in git)
└── requirements.txt
```

## How to run

```bash
pip install -r requirements.txt

# 1. train + evaluate everything (~1 minute), prints the results, saves models/artifacts.pkl
python -m src.pipeline

# 2. or run the full notebook (includes validation experiments, ~5 minutes)
jupyter notebook recommender_project.ipynb

# 3. interactive demo (after step 1 or 2)
streamlit run app.py
```

Run all commands from the project root.

## The system

| Stage | Implementation |
|---|---|
| **Relevance** | graded gain from implicit signals: 3 = shared/commented, 2 = liked, 1 = watched ≥ 80%, 0 = otherwise |
| **Split** | temporal. A = Jan–Aug: fit retrieval models · B = Sep–Oct: ranker labels and validation · C = Nov–Dec: test (refit on A+B) |
| **Retrieval** | union of five sources (~150 of ~900 videos per user): implicit-ALS embeddings, content similarity, recent-session similarity, popular in stated preferred categories, global popularity |
| **Ranking** | LightGBM LambdaRank over 26 features (retrieval scores, item statistics, user × category / creator affinity, user context) |
| **Reordering** | at most 3 videos per category in the top 10 (MMR available as an alternative) |
| **Comparison** | SASRec: causal self-attention over the sequence of engaged videos |

Hyper-parameters were chosen without touching the test window: the ranker by user-grouped cross-validation on A→B,
SASRec on the A→B validation window, the category cap fixed in advance.

## Results (test window, 256 users)

| Model | NDCG@10 | Recall@10 | Coverage | ILS ↓ | Categories in top 10 |
|---|---|---|---|---|---|
| Popularity | 0.011 | 0.015 | 0.03 | 0.33 | 3.2 |
| Random from stated preferred categories | 0.041 | 0.050 | 0.83 | 0.31 | 3.0 |
| Implicit ALS | 0.048 | 0.064 | 0.68 | 0.34 | 3.0 |
| Content-based | 0.050 | 0.057 | 0.84 | 0.82 | 1.3 |
| Hybrid (no reorder) | 0.041 | 0.051 | 0.36 | 0.36 | 2.8 |
| **Hybrid + category cap** | 0.040 | 0.046 | 0.34 | **0.18** | **4.3** |
| SASRec | 0.040 | 0.062 | 0.62 | 0.58 | 2.0 |

Candidate recall of the retrieval stage: 0.67 at ~150 candidates.

**Key findings**

* Every personalised model clearly beats popularity (paired bootstrap intervals exclude zero).
* The personalised models are statistically indistinguishable from each other and from a random pick within the
  user's preferred categories. The synthetic generator encodes *category-level* taste, but videos have no lasting
  quality (a video's engagement rate Jan–Aug vs Nov–Dec: r ≈ 0.08), so nothing beyond the category can be learned.
* The category cap halves intra-list similarity and lifts the feed from ~2.8 to ~4.3 categories at an accuracy cost
  within the noise.
* SASRec matches the others on accuracy but produces the least diverse feeds after content-based filtering.

## Demo

Pick a user, see their history and feed (hits from the test window are marked), switch the reordering
(category cap / MMR / none), compare models, and **simulate a new interest**: liking a few cooking videos
recomputes the user's ALS vector and profiles instantly (a small version of Monolith's online learning). Raise
the *session-interest boost* to see the feed adapt; switch reordering off to see it collapse into one category.

## Notes

* Results describe methodology on synthetic data, not performance on a real platform.
* `models/` and `project_data/` are git-ignored; regenerate the artefacts with `python -m src.pipeline`.
