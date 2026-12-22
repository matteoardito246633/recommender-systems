"""Reordering stage (Day 4 §2): adjust the ranked list for diversity."""
import numpy as np


def category_cap(ranked, item_cat, k=10, max_per_cat=3):
    """Walk down the ranked list and allow at most `max_per_cat` videos per
    category in the top-k. If the cap leaves the list short, fill it with the
    best remaining videos so the feed is never shorter than k."""
    out, counts = [], {}
    for i in ranked:
        c = item_cat[i]
        if counts.get(c, 0) < max_per_cat:
            out.append(i); counts[c] = counts.get(c, 0) + 1
        if len(out) == k:
            return out
    return out + [i for i in ranked if i not in out][: k - len(out)]


def mmr(ranked, scores, X, k=10, lam=0.7):
    """Maximal Marginal Relevance: trade relevance (min-max scaled ranker score)
    against the maximum content similarity to videos already chosen."""
    ranked = list(ranked)
    s = np.asarray(scores, float)
    s = (s - s.min()) / (s.max() - s.min() + 1e-12)
    rel = dict(zip(ranked, s))
    out = []
    while ranked and len(out) < k:
        if out:
            sim = (X[ranked] @ X[out].T).max(axis=1)
        else:
            sim = np.zeros(len(ranked))
        val = [lam * rel[i] - (1 - lam) * sm for i, sm in zip(ranked, sim)]
        best = ranked[int(np.argmax(val))]
        out.append(best); ranked.remove(best)
    return out
