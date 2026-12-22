"""Ranking metrics (Day 5 §2) and properties beyond accuracy (Day 5 §3)."""
import numpy as np


def ndcg_at_k(ranked, gains, k=10):
    """Graded NDCG@k. ranked: list of video ids; gains: {video_id: gain}."""
    dcg = sum(gains.get(v, 0) / np.log2(r + 2) for r, v in enumerate(ranked[:k]))
    ideal = sorted(gains.values(), reverse=True)[:k]
    idcg = sum(g / np.log2(r + 2) for r, g in enumerate(ideal))
    return dcg / idcg if idcg > 0 else 0.0


def recall_at_k(ranked, gains, k=10):
    """Fraction of the user's relevant videos that appear in the top-k."""
    return len(set(ranked[:k]) & set(gains)) / len(gains) if gains else 0.0


def intra_list_similarity(item_idx, X):
    """Mean pairwise cosine similarity of a list (Day 3). Higher = less diverse."""
    if len(item_idx) < 2:
        return 0.0
    S = X[item_idx] @ X[item_idx].T
    n = len(item_idx)
    return float((S.sum() - np.trace(S)) / (n * (n - 1)))


def per_user(recs, truth, k=10):
    """Per-user NDCG@k and Recall@k (same user order as `truth`), for confidence intervals."""
    users = list(truth)
    nd = np.array([ndcg_at_k(list(recs.get(u, []))[:k], truth[u], k) for u in users])
    rc = np.array([recall_at_k(list(recs.get(u, []))[:k], truth[u], k) for u in users])
    return nd, rc


def bootstrap_ci(values, n_boot=2000, seed=0, alpha=0.05):
    """Percentile bootstrap CI of the mean over users."""
    rng = np.random.default_rng(seed)
    v = np.asarray(values)
    means = v[rng.integers(0, len(v), (n_boot, len(v)))].mean(axis=1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def evaluate(recs, truth, catalog, X, pop_users, n_users, k=10):
    """Evaluate {user_id: [video_id, ...]} against {user_id: {video_id: gain}}.

    Returns accuracy (NDCG@k, Recall@k) and beyond-accuracy properties:
      coverage     share of the catalogue that appears in anybody's top-k
      novelty      mean -log2 p(i), p(i) = share of users who engaged with i in training
      ILS          mean intra-list similarity of the top-k (content vectors)
      categories   mean number of distinct categories in the top-k
    """
    nd, rc, ils, ncat, nov = [], [], [], [], []
    shown = set()
    p = np.maximum(pop_users, 1) / n_users                     # smoothed popularity
    for u, gains in truth.items():
        ranked = list(recs.get(u, []))[:k]
        nd.append(ndcg_at_k(ranked, gains, k))
        rc.append(recall_at_k(ranked, gains, k))
        idx = [catalog.vidx[v] for v in ranked]
        shown.update(ranked)
        ils.append(intra_list_similarity(idx, X))
        ncat.append(len(set(catalog.item_cat[idx])))
        nov.append(float(np.mean(-np.log2(p[idx]))) if idx else 0.0)
    return {f"NDCG@{k}": np.mean(nd), f"Recall@{k}": np.mean(rc),
            "Coverage": len(shown) / catalog.n_items, "Novelty": np.mean(nov),
            "ILS": np.mean(ils), "Categories": np.mean(ncat)}


def candidate_recall(cands, truth):
    """Recall of the retrieval stage: share of relevant videos inside the candidate set."""
    return float(np.mean([len(set(cands.get(u, [])) & set(g)) / len(g) for u, g in truth.items()]))
