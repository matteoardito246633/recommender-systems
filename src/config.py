"""Project-wide settings. Every other module imports from here."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "project_data"
MODEL_DIR = ROOT / "models"          # git-ignored: trained artefacts for the demo

SEED = 42
K = 10                                # feed length that is evaluated (NDCG@10, Recall@10)

# Temporal split (Day 5, Section 4): never train on the future.
#   A  = history         2025-01-01 .. 2025-08-31  -> fit retrieval models
#   B  = ranker labels   2025-09-01 .. 2025-10-31  -> train the LightGBM ranker on A's candidates
#   C  = test            2025-11-01 .. 2025-12-31  -> refit on A+B, evaluate on C
VAL_START = pd.Timestamp("2025-09-01")
TEST_START = pd.Timestamp("2025-11-01")

# Candidate generation: number of videos taken from each retrieval source.
N_CAND = {"als": 75, "content": 75, "recent": 25, "pref_pop": 50, "pop": 25}

# Implicit ALS (Hu, Koren & Volinsky 2008)
ALS_PARAMS = dict(factors=32, reg=0.5, alpha=10.0, iters=15)

# LightGBM LambdaRank, chosen by 5-fold user-grouped cross-validation on the ranker training set
RANKER_PARAMS = dict(n_estimators=60, num_leaves=4, min_child_samples=200, learning_rate=0.05)

# Session-interest boost (reordering): final = z(ranker) + SESSION_BOOST * z(similarity to the last
# 20 engaged videos). 0 for the offline evaluation; the demo lets you raise it.
SESSION_BOOST = 0.0

# Reordering
MAX_PER_CATEGORY = 3                  # category cap in the top-10
MMR_LAMBDA = 0.7                      # 1.0 = pure relevance, 0.0 = pure diversity

# SASRec (Kang & McAuley 2018)
# Chosen on the validation window (fit on A, evaluate on B); see the notebook.
SASREC_PARAMS = dict(dim=64, n_blocks=2, n_heads=2, max_len=50, dropout=0.2, init_std=0.02,
                     epochs=30, batch_size=64, lr=1e-3)
