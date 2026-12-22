"""Loading, implicit-feedback labelling, temporal split and ground truth."""
import numpy as np
import pandas as pd

from .config import DATA_DIR

ACTIVITY = {"low": 0, "medium": 1, "high": 2}


def load_data(data_dir=DATA_DIR):
    users = pd.read_csv(data_dir / "users.csv")
    videos = pd.read_csv(data_dir / "videos.csv", parse_dates=["upload_date"])
    inter = pd.read_csv(data_dir / "interactions.csv", parse_dates=["interaction_timestamp"])
    inter = inter.sort_values(["interaction_timestamp", "interaction_id"]).reset_index(drop=True)
    users["pref_list"] = users.preferred_categories.fillna("").str.split("|")
    return users, videos, add_engagement(inter)


def add_engagement(inter):
    """Turn raw implicit signals into graded relevance (one-class feedback, Day 1 §3).

    gain 3 = shared or commented (strongest, deliberate action)
    gain 2 = liked
    gain 1 = watched >= 80% and not skipped
    gain 0 = everything else (partial views, skips)

    `relevant` (gain > 0) is the positive class used for evaluation.
    `engaged` is a looser notion (relevant, or >= 50% watched) used as the
    preference signal for ALS and as the item sequence for SASRec.
    """
    inter = inter.copy()
    skip = inter.interaction_type.eq("skip")
    complete = (inter.completion_rate >= 0.8) & ~skip
    gain = np.where(inter.shared.eq(1) | inter.commented.eq(1), 3,
                    np.where(inter.liked.eq(1), 2, np.where(complete, 1, 0)))
    inter["gain"] = gain
    inter["relevant"] = gain > 0
    inter["engaged"] = inter.relevant | ((inter.completion_rate >= 0.5) & ~skip)
    inter["eng_score"] = inter.completion_rate + gain      # continuous strength, 0.05 .. 4
    return inter


def temporal_split(inter, val_start, test_start):
    t = inter.interaction_timestamp
    return (inter[t < val_start], inter[(t >= val_start) & (t < test_start)], inter[t >= test_start])


def ground_truth(history, future):
    """user_id -> {video_id: max gain} for relevant future interactions.

    Videos the user already interacted with in `history` are excluded: the feed
    should surface videos that are new to the user, and every model filters out
    seen videos, so re-watches could never be predicted anyway.
    """
    seen = set(zip(history.user_id, history.video_id))
    f = future[future.relevant]
    f = f[[(u, v) not in seen for u, v in zip(f.user_id, f.video_id)]]
    truth = {}
    for (u, v), g in f.groupby(["user_id", "video_id"]).gain.max().items():
        truth.setdefault(u, {})[v] = int(g)
    return truth


class Catalog:
    """Index of users and videos shared by every model (ids <-> row numbers)."""

    def __init__(self, users, videos):
        self.users = users.set_index("user_id")
        self.videos = videos.reset_index(drop=True)
        self.vids = self.videos.video_id.to_numpy()
        self.vidx = {v: i for i, v in enumerate(self.vids)}
        self.uids = self.users.index.to_numpy()
        self.uidx = {u: i for i, u in enumerate(self.uids)}
        self.categories = sorted(self.videos.category.unique())
        self.cat_idx = {c: i for i, c in enumerate(self.categories)}
        self.item_cat = self.videos.category.map(self.cat_idx).to_numpy()
        creators = sorted(self.videos.creator_id.unique())
        self.creator_idx = {c: i for i, c in enumerate(creators)}
        self.item_creator = self.videos.creator_id.map(self.creator_idx).to_numpy()
        self.n_items, self.n_users = len(self.vids), len(self.uids)
        self.n_cats, self.n_creators = len(self.categories), len(creators)

    def pref_mask(self, uid):
        """Boolean mask over categories: the user's stated preferred categories."""
        m = np.zeros(self.n_cats, bool)
        for c in self.users.at[uid, "pref_list"]:
            if c in self.cat_idx:
                m[self.cat_idx[c]] = True
        return m
