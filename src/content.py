"""Content features of videos (Day 3): category one-hot + TF-IDF hashtags."""
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


def build_item_matrix(catalog, hashtag_weight=0.5):
    """Dense, L2-normalised content vector per video (rows in catalog order)."""
    v = catalog.videos
    cat = np.zeros((catalog.n_items, catalog.n_cats))
    cat[np.arange(catalog.n_items), catalog.item_cat] = 1.0
    tfidf = TfidfVectorizer(tokenizer=lambda s: [t for t in s.split("|") if t],
                            lowercase=False, token_pattern=None)
    tags = tfidf.fit_transform(v.hashtags.fillna("")).toarray() * hashtag_weight
    X = np.hstack([cat, tags])
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)


def cosine_to_profile(X, profile):
    """Cosine between a user profile and every video (X rows are unit length)."""
    n = np.linalg.norm(profile)
    return X @ profile / n if n > 0 else np.zeros(len(X))
