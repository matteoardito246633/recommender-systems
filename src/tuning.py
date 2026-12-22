"""Validation experiments and analyses used by the notebook.

Hyper-parameters are chosen WITHOUT looking at the test window:
  * SASRec: fit on A, evaluate on B.
  * Ranker: 5-fold cross-validation grouped by user on the ranker training set (A -> B).
The reordering sweep runs on the test window, but only to *describe* the
accuracy/diversity trade-off; the cap of 3 per category was fixed beforehand.
"""
import numpy as np
import pandas as pd

from .config import ALS_PARAMS, K, N_CAND, SEED, TEST_START, VAL_START
from .content import build_item_matrix
from .data import Catalog, ground_truth, load_data, temporal_split
from .features import FEATURES, ItemState, top_unseen
from .metrics import evaluate, per_user
from .ranker import Ranker, build_training_set
from .rerank import category_cap, mmr
from .sasrec import SASRec, build_sequences


def _setup():
    users, videos, inter = load_data()
    cat = Catalog(users, videos)
    return users, videos, inter, cat, build_item_matrix(cat)


def tune_sasrec(configs):
    users, videos, inter, cat, X = _setup()
    A, B, _ = temporal_split(inter, VAL_START, TEST_START)
    truth = ground_truth(A, B)
    seqs = build_sequences(A, cat)
    avail = (videos.upload_date < VAL_START).to_numpy()
    seen = {u: np.isin(np.arange(cat.n_items), A[A.user_id == u].video_id.map(cat.vidx)) | ~avail
            for u in truth}
    pop = np.bincount(A.video_id.map(cat.vidx), minlength=cat.n_items)
    rows = []
    for cfg in configs:
        m = SASRec(cat.n_items, seed=SEED, **cfg).fit(seqs, verbose=False)
        rec = {u: [cat.vids[j] for j in top_unseen(m.score(seqs.get(u, [])), seen[u], K)] for u in truth}
        r = evaluate(rec, truth, cat, X, pop, cat.n_users, K)
        rows.append({**cfg, "val NDCG@10": r["NDCG@10"], "val Recall@10": r["Recall@10"]})
    return pd.DataFrame(rows)


def tune_ranker(configs, n_folds=5):
    from .pipeline import hist_getter
    users, videos, inter, cat, X = _setup()
    A, B, _ = temporal_split(inter, VAL_START, TEST_START)
    st = ItemState(A, cat, X, VAL_START, ALS_PARAMS, SEED)
    Xtr, y, g = build_training_set(st, hist_getter(A), ground_truth(A, B), N_CAND)
    off = np.r_[0, np.cumsum(g)]
    folds = np.random.default_rng(0).integers(0, n_folds, len(g))

    def ndcg_groups(scores, groups):
        out = []
        for j in groups:
            s, yy = scores[off[j]:off[j + 1]], y[off[j]:off[j + 1]]
            order = np.argsort(-s)[:K]
            dcg = sum(yy[o] / np.log2(r + 2) for r, o in enumerate(order))
            idcg = sum(x / np.log2(r + 2) for r, x in enumerate(sorted(yy, reverse=True)[:K]))
            out.append(dcg / idcg)
        return float(np.mean(out))

    rows = []
    for name in ["als_score", "content_score", "in_pref", "user_cat_share"]:
        rows.append({"model": f"single feature: {name}",
                     "CV NDCG@10 (within candidates)": ndcg_groups(Xtr[:, FEATURES.index(name)], range(len(g)))})
    for name, params in configs.items():
        res = []
        for f in range(n_folds):
            tr, te = np.flatnonzero(folds != f), np.flatnonzero(folds == f)
            r_tr = np.concatenate([np.arange(off[j], off[j + 1]) for j in tr])
            r_te = np.concatenate([np.arange(off[j], off[j + 1]) for j in te])
            model = Ranker(SEED, **params).fit(Xtr[r_tr], y[r_tr], g[tr])
            sc = np.zeros(len(y)); sc[r_te] = model.score(Xtr[r_te])
            res.append(ndcg_groups(sc, te))
        rows.append({"model": f"LightGBM {name}", "CV NDCG@10 (within candidates)": float(np.mean(res))})
    return pd.DataFrame(rows)


def reorder_sweep(res, caps=(1, 2, 3, 4, 5, 10), lambdas=(1.0, 0.9, 0.7, 0.5, 0.3)):
    cat, X, truth, st = res["catalog"], res["X"], res["truth"], res["state"]
    rows = []
    for method, values in [("category cap", caps), ("MMR", lambdas)]:
        for val in values:
            recs = {}
            for u, (ranked, scores, _) in res["hybrid_full"].items():
                top = (category_cap(ranked, cat.item_cat, K, val) if method == "category cap"
                       else mmr(ranked[:50], scores[:50], X, K, val))
                recs[u] = [cat.vids[i] for i in top]
            r = evaluate(recs, truth, cat, X, st.pop_users, cat.n_users, K)
            rows.append({"method": method, "setting": val, **r})
    return pd.DataFrame(rows)


def session_boost_sweep(res, betas=(0.0, 0.5, 1.0, 2.0)):
    """Offline effect of blending in short-term interest (then category cap of 3)."""
    cat, X, truth, st = res["catalog"], res["X"], res["truth"], res["state"]
    z = lambda x: (x - x.mean()) / (x.std() + 1e-9)
    rows = []
    for b in betas:
        recs = {}
        for u, (ranked, scores, recent) in res["hybrid_full"].items():
            s = z(scores) + b * z(recent)
            order = np.argsort(-s, kind="stable")
            recs[u] = [cat.vids[i] for i in category_cap(ranked[order], cat.item_cat, K, 3)]
        rows.append({"session boost": b, **evaluate(recs, truth, cat, X, st.pop_users, cat.n_users, K)})
    return pd.DataFrame(rows)


def item_persistence(inter, min_n=20):
    """Does a video's engagement rate in one period predict it in a later one?"""
    A, _, C = temporal_split(inter, VAL_START, TEST_START)
    a = A.groupby("video_id").relevant.agg(["mean", "size"])
    c = C.groupby("video_id").relevant.mean()
    df = a[a["size"] >= min_n].join(c.rename("later"), how="inner")
    return float(df["mean"].corr(df["later"])), len(df)
