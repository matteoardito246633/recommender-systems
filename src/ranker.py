"""Ranking stage: LightGBM LambdaRank over engagement features (a feature-level hybrid)."""
import numpy as np
from lightgbm import LGBMRanker

from .features import FEATURES, candidates, feature_matrix, user_features


def build_training_set(st, get_hist, truth, n_cand):
    """Candidates from models fitted on the history window, labelled with the
    graded relevance observed in the next window. Users whose candidates contain
    no relevant video carry no ranking signal and are skipped.
    get_hist(uid) returns the user's interactions in the history window."""
    Xs, ys, groups = [], [], []
    for uid, gains in truth.items():
        f, seen = user_features(st, uid, get_hist(uid))
        idx, _ = candidates(f, seen, n_cand)
        y = np.array([gains.get(st.catalog.vids[i], 0) for i in idx])
        if y.sum() == 0:
            continue
        Xs.append(feature_matrix(f, idx)); ys.append(y); groups.append(len(idx))
    return np.vstack(Xs), np.concatenate(ys), np.array(groups)


class Ranker:
    def __init__(self, seed=42, **params):
        defaults = dict(objective="lambdarank", n_estimators=300, learning_rate=0.05, num_leaves=31,
                        min_child_samples=20, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                        random_state=seed, verbose=-1)
        defaults.update(params)
        self.model = LGBMRanker(**defaults)

    def fit(self, X, y, groups):
        self.model.fit(X, y, group=groups)
        return self

    def score(self, X):
        return self.model.predict(X)

    def importance(self):
        imp = self.model.booster_.feature_importance("gain")
        return dict(sorted(zip(FEATURES, imp / imp.sum()), key=lambda t: -t[1]))
