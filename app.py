"""Interactive demo of the recommender.

    streamlit run app.py          (from the project root, after running the pipeline once)

Pick a user, see their history and their feed, change the reordering, compare
models, and simulate a sudden new interest to watch the feed adapt.
"""
import pickle

import numpy as np
import pandas as pd
import streamlit as st

from src.config import MAX_PER_CATEGORY, MMR_LAMBDA, MODEL_DIR, SESSION_BOOST, TEST_START
from src.metrics import ndcg_at_k, recall_at_k
from src.pipeline import live_recommend

st.set_page_config(page_title="TikTok-style recommender", layout="wide")


@st.cache_resource
def load():
    path = MODEL_DIR / "artifacts.pkl"
    if not path.exists():
        st.error("No trained model found. Run `python -m src.pipeline` (or the notebook) first.")
        st.stop()
    with open(path, "rb") as fh:
        return pickle.load(fh)


art = load()
cat, truth, recs, hist = art["catalog"], art["truth"], art["recs"], art["history"]
videos = cat.videos.set_index("video_id")

# ---------------- sidebar --------------------------------------------------------------
st.sidebar.header("User")
test_users = sorted(truth)
only_test = st.sidebar.checkbox("Only users with test-window activity", value=True,
                                help="For these users we know which videos they engaged with in Nov-Dec, "
                                     "so hits can be marked and NDCG/Recall computed.")
pool = test_users if only_test else sorted(cat.uids)
uid = st.sidebar.selectbox("User", pool)

st.sidebar.header("Reordering")
method = st.sidebar.radio("Method", ["cap", "mmr", "none"], index=0,
                          format_func={"cap": "Max videos per category", "mmr": "MMR (content diversity)",
                                       "none": "None (ranker order)"}.get)
max_per_cat = st.sidebar.slider("Max videos per category", 1, 10, MAX_PER_CATEGORY, disabled=method != "cap")
lam = st.sidebar.slider("MMR λ (1 = relevance only)", 0.0, 1.0, MMR_LAMBDA, 0.1, disabled=method != "mmr")
boost = st.sidebar.slider("Session-interest boost", 0.0, 3.0, float(SESSION_BOOST), 0.5,
                          help="Blends the ranker score with similarity to the user's last 20 engaged videos. "
                               "0 = the evaluated model. Raise it to let a new interest take over the feed.")

# simulated interactions live in the session, per user
if "extra" not in st.session_state:
    st.session_state.extra = {}
extra = st.session_state.extra.get(uid)

# ---------------- user profile ---------------------------------------------------------
u = cat.users.loc[uid]
st.title("TikTok-style recommender")
st.caption("Retrieval (implicit ALS + content + preferred-category popularity) → LightGBM ranker → reordering. "
           f"Feeds are built as of {TEST_START:%d %b %Y}; hits are videos the user engaged with afterwards.")

c1, c2 = st.columns([1, 2])
with c1:
    st.subheader(f"User {uid}")
    st.markdown(f"**Stated preferences:** {', '.join(u.pref_list)}  \n"
                f"**Activity:** {u.activity_level} · **Age:** {u.age} · **Country:** {u.country}")
    uh = hist[hist.user_id == uid]
    st.markdown(f"**History (Jan–Oct 2025):** {len(uh)} interactions, {int(uh.relevant.sum())} relevant")
with c2:
    h = uh.merge(cat.videos[["video_id", "category"]], on="video_id")
    if extra is not None:
        h = pd.concat([h, extra.merge(cat.videos[["video_id", "category"]], on="video_id")])
    if len(h):
        dist = h[h.engaged].category.value_counts().rename("engaged videos")
        st.bar_chart(dist, horizontal=True, height=220)
    else:
        st.info("No history: this is a cold-start user. The feed relies on stated preferences.")

# ---------------- the feed -------------------------------------------------------------
feed = live_recommend(art, uid, extra, method, max_per_cat, lam, session_boost=boost)
gains = truth.get(uid, {})
rows = [{"rank": r, "video": v, "category": videos.at[v, "category"], "creator": videos.at[v, "creator_id"],
         "hashtags": videos.at[v, "hashtags"], "length (s)": videos.at[v, "video_length"],
         "ranker score": round(s, 3), "hit": "yes" if v in gains else ""}
        for r, (v, s) in enumerate(feed, 1)]
st.subheader("Feed" + (" (after simulated interest)" if extra is not None else ""))
m1, m2, m3, m4 = st.columns(4)
ranked = [v for v, _ in feed]
m1.metric("Distinct categories", len({videos.at[v, "category"] for v in ranked}))
m2.metric("In stated preferences", f"{np.mean([videos.at[v, 'category'] in u.pref_list for v in ranked]):.0%}")
if gains:
    m3.metric("NDCG@10", f"{ndcg_at_k(ranked, gains):.3f}")
    m4.metric("Recall@10", f"{recall_at_k(ranked, gains):.3f}")
st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

# ---------------- simulate a new interest ------------------------------------------------
st.subheader("Simulate a sudden new interest")
st.caption("Adds liked, fully watched videos of one category to the user's history. The user's ALS vector and "
           "profiles are recomputed immediately (no retraining): a small version of Monolith's online learning. "
           "With the session-interest boost at 0 the evaluated ranker barely reacts, because in this synthetic data "
           "interests never drift; raise the boost in the sidebar to see the feed adapt.")
s1, s2, s3 = st.columns([2, 1, 1])
new_cat = s1.selectbox("Category", cat.categories,
                       index=cat.categories.index("Cooking") if "Cooking" in cat.categories else 0)
n_new = s2.slider("Videos", 3, 20, 8)
if s3.button("Watch them", type="primary"):
    seen = set(uh.video_id) | (set(extra.video_id) if extra is not None else set())
    st_ = art["state"]
    order = np.argsort(-st_.pop)
    picks = [cat.vids[i] for i in order if cat.videos.category[i] == new_cat
             and cat.vids[i] not in seen and st_.available[i]][:n_new]
    t = TEST_START - pd.Timedelta(hours=1)
    new = pd.DataFrame({"user_id": uid, "video_id": picks, "interaction_timestamp": t,
                        "completion_rate": 1.0, "watch_time": [videos.at[v, "video_length"] for v in picks],
                        "interaction_type": "like", "liked": 1, "shared": 0, "commented": 0,
                        "gain": 2, "relevant": True, "engaged": True, "eng_score": 3.0})
    st.session_state.extra[uid] = new if extra is None else pd.concat([extra, new])
    st.rerun()
if extra is not None:
    st.write(f"Simulated: {len(extra)} videos ({', '.join(extra.merge(cat.videos, on='video_id').category.unique())}).")
    if st.button("Reset simulation"):
        st.session_state.extra.pop(uid, None)
        st.rerun()

# ---------------- model comparison -------------------------------------------------------
with st.expander("Compare models for this user (precomputed, default settings)", expanded=False):
    if uid in truth:
        cols = {m: [f"{videos.at[v, 'category']}{' ✓' if v in gains else ''}" for v in r[uid]]
                for m, r in recs.items()}
        st.dataframe(pd.DataFrame(cols, index=range(1, 11)), width="stretch")
        st.caption("✓ = the user engaged with this video in the test window.")
    else:
        st.write("Only available for users with test-window activity.")

with st.expander("Overall test results (all test users)", expanded=False):
    st.dataframe(art["results"].round(3), width="stretch")
    st.dataframe(art["retrieval"].round(3), width="stretch")
