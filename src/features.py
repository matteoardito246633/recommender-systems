"""Item state (fitted on a history window) and per-user features over all videos.

The same functions serve three purposes:
  * training the ranker   (history = A, labels from B)
  * evaluating            (history = A+B, test on C)
  * the interactive demo  (history = A+B plus simulated new interactions)
"""
import numpy as np

from .als import ImplicitALS, pair_signals
from .content import cosine_to_profile
from .data import ACTIVITY

FEATURES = [
    # retrieval scores (collaborative + content-based)
    "als_score", "als_rank", "content_score", "content_rank", "recent_score",
    # item engagement statistics from the history window
    "pop", "pop_recent", "item_pos_rate", "item_completion", "item_skip_rate", "item_n",
    # item metadata
    "video_length", "video_age_days", "log_views", "log_likes",
    # user x item-category / creator affinity
    "in_pref", "user_cat_share", "user_cat_completion", "user_cat_skip", "user_cat_n", "user_creator_pos",
    # user context
    "user_n", "user_pos_rate", "user_activity", "user_age", "n_pref",
]


class ItemState:
    """Everything learned from a history window that does not depend on one user."""

    def __init__(self, history, catalog, X, cutoff, als_params, seed=42):
        self.catalog, self.X, self.cutoff = catalog, X, cutoff
        self.alpha = als_params["alpha"]
        P, C = pair_signals(history, catalog, self.alpha)
        self.als = ImplicitALS(seed=seed, **als_params).fit(P, C)

        vid = history.video_id.map(catalog.vidx)
        n = catalog.n_items

        def per_item(values, how="sum"):
            out = np.bincount(vid, weights=values, minlength=n)
            if how == "mean":
                cnt = np.bincount(vid, minlength=n)
                out = np.divide(out, cnt, out=np.zeros(n), where=cnt > 0)
            return out

        rel = history[history.relevant]
        self.pop = np.zeros(n)                       # distinct users with a relevant interaction
        s = rel.groupby("video_id").user_id.nunique()
        self.pop[[catalog.vidx[v] for v in s.index]] = s.values
        recent = rel[rel.interaction_timestamp >= cutoff - np.timedelta64(30, "D")]
        self.pop_recent = np.zeros(n)
        s = recent.groupby("video_id").user_id.nunique()
        self.pop_recent[[catalog.vidx[v] for v in s.index]] = s.values
        self.item_n = np.bincount(vid, minlength=n).astype(float)
        self.item_pos_rate = per_item(history.relevant.astype(float), "mean")
        self.item_completion = per_item(history.completion_rate.to_numpy(), "mean")
        self.item_skip_rate = per_item(history.interaction_type.eq("skip").astype(float), "mean")
        # popularity among users, for the novelty metric (any interaction)
        self.pop_users = np.zeros(n)
        s = history.groupby("video_id").user_id.nunique()
        self.pop_users[[catalog.vidx[v] for v in s.index]] = s.values

        v = catalog.videos
        # Only videos uploaded before the cutoff exist when the feed is built; recommending
        # a video uploaded during the evaluation window would use future knowledge.
        self.available = (v.upload_date < cutoff).to_numpy()
        self.video_length = v.video_length.to_numpy(float)
        self.video_age_days = (cutoff - v.upload_date).dt.days.to_numpy(float)
        self.log_views = np.log1p(v.views.to_numpy(float))
        self.log_likes = np.log1p(v.likes.to_numpy(float))


def _rank(scores):
    r = np.empty(len(scores))
    r[np.argsort(-scores, kind="stable")] = np.arange(len(scores))
    return r


def user_features(st, uid, uhist, recent_n=20):
    """Feature arrays over ALL videos for one user, plus the set of seen videos."""
    cat = st.catalog
    n = cat.n_items
    idx = uhist.video_id.map(cat.vidx).to_numpy(dtype=np.int64)   # int even when the history is empty
    f = {}

    # collaborative: fold the user's history into the fitted ALS item space
    if len(uhist):
        P, C = pair_signals(uhist, cat, st.alpha, user_rows={uid: 0})
        u_vec = st.als.fold_in(P[0], C[0])
    else:
        u_vec = np.zeros(st.als.factors)
    f["als_score"] = st.als.V @ u_vec

    # content-based: mean-centred, engagement-weighted profile (Day 3)
    if len(uhist):
        e = uhist.eng_score.to_numpy()
        prof = (e - e.mean()) @ st.X[idx]
        eng = uhist[uhist.engaged].tail(recent_n)
        rprof = eng.eng_score.to_numpy() @ st.X[eng.video_id.map(cat.vidx).to_numpy(dtype=np.int64)] if len(eng) else 0 * prof
    else:
        prof = rprof = np.zeros(st.X.shape[1])
    f["content_score"] = cosine_to_profile(st.X, prof)
    f["recent_score"] = cosine_to_profile(st.X, rprof)       # short-term (session) interest
    f["als_rank"], f["content_rank"] = _rank(f["als_score"]), _rank(f["content_score"])

    for name in ["pop", "pop_recent", "item_pos_rate", "item_completion", "item_skip_rate", "item_n",
                 "video_length", "video_age_days", "log_views", "log_likes"]:
        f[name] = getattr(st, name)

    # user x category and user x creator affinities
    pref = cat.pref_mask(uid)
    f["in_pref"] = pref[cat.item_cat].astype(float)
    cats = cat.item_cat[idx]
    rel = uhist.relevant.to_numpy().astype(float)
    n_cat = np.bincount(cats, minlength=cat.n_cats).astype(float)
    rel_cat = np.bincount(cats, weights=rel, minlength=cat.n_cats)
    comp_cat = np.bincount(cats, weights=uhist.completion_rate.to_numpy(), minlength=cat.n_cats)
    skip_cat = np.bincount(cats, weights=uhist.interaction_type.eq("skip").to_numpy(float),
                           minlength=cat.n_cats)
    safe = np.maximum(n_cat, 1)
    f["user_cat_share"] = (rel_cat / max(rel.sum(), 1))[cat.item_cat]
    f["user_cat_completion"] = np.where(n_cat > 0, comp_cat / safe, -1)[cat.item_cat]
    f["user_cat_skip"] = np.where(n_cat > 0, skip_cat / safe, -1)[cat.item_cat]
    f["user_cat_n"] = n_cat[cat.item_cat]
    creators = np.bincount(cat.item_creator[idx], weights=rel, minlength=cat.n_creators)
    f["user_creator_pos"] = creators[cat.item_creator]

    u = cat.users.loc[uid]
    const = {"user_n": len(uhist), "user_pos_rate": rel.mean() if len(rel) else 0.0,
             "user_activity": ACTIVITY.get(u.activity_level, 1), "user_age": u.age,
             "n_pref": pref.sum()}
    for k, val in const.items():
        f[k] = np.full(n, float(val))
    seen = ~st.available.copy()          # "not recommendable": already watched, or not yet uploaded
    seen[idx] = True
    return f, seen


def retrieval_scores(f):
    """Scores of the four candidate sources (and of the single-model baselines)."""
    return {
        "als": f["als_score"],
        "content": f["content_score"],
        "recent": f["recent_score"],                                      # short-term / session interest
        "pref_pop": f["in_pref"] * (1 + f["pop"]) + 1e-3 * f["pop"],   # popular within stated preferences
        "pop": f["pop"],
    }


def top_unseen(scores, seen, n):
    s = np.where(seen, -np.inf, scores)
    top = np.argsort(-s, kind="stable")[:n]
    return top[np.isfinite(s[top])]


def candidates(f, seen, n_cand):
    """Candidate generation: union of the top videos from each source (a mixed hybrid)."""
    out, src = [], {}
    for name, s in retrieval_scores(f).items():
        top = top_unseen(s, seen, n_cand[name])
        src[name] = top
        out.extend(top)
    return np.array(list(dict.fromkeys(out))), src


def feature_matrix(f, idx):
    return np.column_stack([f[name][idx] for name in FEATURES])
