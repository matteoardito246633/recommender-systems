"""End-to-end run: split -> retrieval -> ranking -> reordering -> evaluation.

    python -m src.pipeline          (from the project root)

trains everything, prints the results table and saves the artefacts the
Streamlit demo needs to models/artifacts.pkl.
"""
import pickle
import time

import numpy as np
import pandas as pd

from .config import (ALS_PARAMS, K, RANKER_PARAMS, SESSION_BOOST, MAX_PER_CATEGORY, MMR_LAMBDA, MODEL_DIR, N_CAND, SASREC_PARAMS,
                     SEED, TEST_START, VAL_START)
from .content import build_item_matrix
from .data import Catalog, ground_truth, load_data, temporal_split
from .features import ItemState, candidates, feature_matrix, retrieval_scores, top_unseen, user_features
from .metrics import bootstrap_ci, candidate_recall, evaluate, per_user
from .ranker import Ranker, build_training_set
from .rerank import category_cap, mmr
from .sasrec import SASRec, build_sequences

MODELS = ["Random (stated prefs)", "Popularity", "Stated-preference popularity", "Content-based", "Implicit ALS",
          "Hybrid (no reorder)", "Hybrid + category cap", "Hybrid + MMR", "SASRec"]


def hist_getter(df):
    groups = {u: g for u, g in df.groupby("user_id", sort=False)}
    empty = df.iloc[:0]
    return lambda uid: groups.get(uid, empty)


def _z(x):
    return (x - x.mean()) / (x.std() + 1e-9)


def hybrid_rank(ranker, f, seen, session_boost=SESSION_BOOST):
    """Retrieval -> ranking for one user. Returns candidate indices sorted by score.

    With session_boost > 0 the ranker score is blended with the similarity to the
    user's most recent engaged videos, so a new interest surfaces immediately."""
    idx, src = candidates(f, seen, N_CAND)
    s = ranker.score(feature_matrix(f, idx))
    if session_boost:
        s = _z(s) + session_boost * _z(f["recent_score"][idx])
    order = np.argsort(-s, kind="stable")
    return idx[order], s[order], src


def reorder(ranked, scores, catalog, X, method="cap", max_per_cat=MAX_PER_CATEGORY, lam=MMR_LAMBDA, k=K):
    if method == "cap":
        return category_cap(ranked, catalog.item_cat, k, max_per_cat)
    if method == "mmr":
        return mmr(ranked[:50], scores[:50], X, k, lam)
    return list(ranked[:k])


def run(train_sasrec=True, save=True, verbose=True):
    t0 = time.time()
    log = print if verbose else (lambda *a, **k: None)
    users, videos, inter = load_data()
    cat = Catalog(users, videos)
    X = build_item_matrix(cat)
    A, B, C = temporal_split(inter, VAL_START, TEST_START)
    AB = pd.concat([A, B])
    log(f"split  A={len(A)}  B={len(B)}  C={len(C)} interactions")

    # ---- 1. train the ranker: retrieval models fitted on A, labels from B -------------
    st_A = ItemState(A, cat, X, VAL_START, ALS_PARAMS, SEED)
    truth_B = ground_truth(A, B)
    Xtr, ytr, gtr = build_training_set(st_A, hist_getter(A), truth_B, N_CAND)
    ranker = Ranker(SEED, **RANKER_PARAMS).fit(Xtr, ytr, gtr)
    log(f"ranker trained on {len(gtr)} users / {len(ytr)} candidate rows ({(ytr > 0).mean():.1%} positive)")

    # ---- 2. refit retrieval on A+B and evaluate on C ------------------------------------
    st = ItemState(AB, cat, X, TEST_START, ALS_PARAMS, SEED)
    truth = ground_truth(AB, C)
    get = hist_getter(AB)
    ids = lambda ix: [cat.vids[i] for i in ix]
    recs = {m: {} for m in MODELS}
    cands, src_cands, seen_by_user, hybrid_full = {}, {s: {} for s in N_CAND}, {}, {}
    rng = np.random.default_rng(SEED)
    for uid in truth:
        f, seen = user_features(st, uid, get(uid))
        seen_by_user[uid] = seen
        rs = retrieval_scores(f)
        # reference point: 10 random unseen videos from the user's stated preferred categories
        pool = np.flatnonzero((f["in_pref"] > 0) & ~seen)
        recs["Random (stated prefs)"][uid] = ids(rng.choice(pool, min(K, len(pool)), replace=False))
        for name, key in [("Popularity", "pop"), ("Stated-preference popularity", "pref_pop"),
                          ("Content-based", "content"), ("Implicit ALS", "als")]:
            recs[name][uid] = ids(top_unseen(rs[key], seen, K))
        ranked, scores, src = hybrid_rank(ranker, f, seen)
        cands[uid] = ids(ranked)
        for s_name, s_idx in src.items():
            src_cands[s_name][uid] = ids(s_idx)
        hybrid_full[uid] = (ranked, scores, f["recent_score"][ranked])
        recs["Hybrid (no reorder)"][uid] = ids(ranked[:K])
        recs["Hybrid + category cap"][uid] = ids(reorder(ranked, scores, cat, X, "cap"))
        recs["Hybrid + MMR"][uid] = ids(reorder(ranked, scores, cat, X, "mmr"))
    log(f"evaluating {len(truth)} test users with {np.mean([len(g) for g in truth.values()]):.1f} "
        f"relevant new videos each on average")

    # ---- 3. comparison architecture: SASRec -------------------------------------------
    sas = None
    if train_sasrec:
        seqs = build_sequences(AB, cat)
        sas = SASRec(cat.n_items, seed=SEED, **SASREC_PARAMS).fit(seqs, verbose=verbose)
        for uid in truth:
            recs["SASRec"][uid] = ids(top_unseen(sas.score(seqs.get(uid, [])), seen_by_user[uid], K))
    else:
        recs.pop("SASRec")

    # ---- 4. evaluation ------------------------------------------------------------------
    results = pd.DataFrame({m: evaluate(r, truth, cat, X, st.pop_users, cat.n_users, K)
                            for m, r in recs.items()}).T
    # uncertainty: bootstrap over test users, and paired differences against popularity
    pu = {m: per_user(r, truth, K) for m, r in recs.items()}
    base = pu["Popularity"]
    rows = {}
    for m, (nd, rc) in pu.items():
        lo, hi = bootstrap_ci(nd)
        dlo, dhi = bootstrap_ci(nd - base[0])
        rlo, rhi = bootstrap_ci(rc)
        rows[m] = {"NDCG@10": nd.mean(), "NDCG 95% CI": f"[{lo:.3f}, {hi:.3f}]",
                   "Recall@10": rc.mean(), "Recall 95% CI": f"[{rlo:.3f}, {rhi:.3f}]",
                   "NDCG gain vs popularity (95% CI)": f"[{dlo:+.3f}, {dhi:+.3f}]"}
    uncertainty = pd.DataFrame(rows).T
    retrieval = pd.DataFrame({
        "candidates per user": [np.mean([len(v) for v in d.values()]) for d in [*src_cands.values(), cands]],
        "candidate recall": [candidate_recall(d, truth) for d in [*src_cands.values(), cands]],
    }, index=[f"{s} (top {N_CAND[s]})" for s in N_CAND] + ["union = candidate set"])
    log(f"done in {time.time() - t0:.0f}s")

    out = dict(catalog=cat, X=X, state=st, ranker=ranker, truth=truth, recs=recs, results=results,
               uncertainty=uncertainty, per_user=pu,
               retrieval=retrieval, history=AB, test=C, hybrid_full=hybrid_full,
               importance=ranker.importance(), split=dict(A=A, B=B, C=C))
    if save:
        MODEL_DIR.mkdir(exist_ok=True)
        keep = {k: v for k, v in out.items() if k not in ("split", "hybrid_full")}
        with open(MODEL_DIR / "artifacts.pkl", "wb") as fh:
            pickle.dump(keep, fh)
        log(f"saved artefacts to {MODEL_DIR / 'artifacts.pkl'}")
    out["sasrec"] = sas
    return out


def live_recommend(art, uid, extra=None, method="cap", max_per_cat=MAX_PER_CATEGORY, lam=MMR_LAMBDA, k=K,
                   session_boost=SESSION_BOOST):
    """Recommend for one user from the saved artefacts, optionally after appending
    simulated interactions (`extra`, same columns as the interactions table).
    The user's ALS vector and profiles are recomputed from the new history, so the
    feed reacts immediately (cf. Monolith's online training, Day 4 §5)."""
    hist = art["history"]
    uh = hist[hist.user_id == uid]
    if extra is not None and len(extra):
        uh = pd.concat([uh, extra])
    f, seen = user_features(art["state"], uid, uh)
    ranked, scores, _ = hybrid_rank(art["ranker"], f, seen, session_boost)
    top = reorder(ranked, scores, art["catalog"], art["X"], method, max_per_cat, lam, k)
    pos = {i: r for r, i in enumerate(ranked)}
    return [(art["catalog"].vids[i], float(scores[pos[i]])) for i in top]


if __name__ == "__main__":
    res = run()
    pd.set_option("display.width", 160)
    print("\nRetrieval stage\n", res["retrieval"].round(3))
    print("\nResults on the test window (Nov-Dec 2025)\n", res["results"].round(3).to_string())
    print("\nUncertainty\n", res["uncertainty"].to_string())
