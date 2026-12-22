"""Implicit-feedback matrix factorisation (Hu, Koren & Volinsky 2008), in NumPy.

Every (user, video) cell gets
  preference p_ui in {0, 1}   did the user engage with the video?
  confidence c_ui >= 1        how sure are we about that preference?
Unobserved cells keep p = 0 with the minimum confidence 1, so they are weak,
not absent, evidence (the one-class setting of Day 2 §5). Engaged pairs get
c = 1 + alpha * engagement strength; pairs that were seen but skipped get
p = 0 with c = 1 + alpha * (1 - completion), i.e. a confident negative.
"""
import numpy as np


def pair_signals(df, catalog, alpha, user_rows=None):
    """Aggregate interactions into dense P (preference) and C (confidence) matrices."""
    users = user_rows if user_rows is not None else catalog.uidx
    n_u = len(users)
    P = np.zeros((n_u, catalog.n_items))
    C = np.ones((n_u, catalog.n_items))
    if len(df) == 0:
        return P, C
    g = df.groupby(["user_id", "video_id"]).agg(engaged=("engaged", "any"), eng=("eng_score", "sum"),
                                               compl=("completion_rate", "max"))
    r = np.array([users[u] for u in g.index.get_level_values(0)])
    c = np.array([catalog.vidx[v] for v in g.index.get_level_values(1)])
    e = g.engaged.to_numpy()
    P[r, c] = e.astype(float)
    C[r, c] = 1 + alpha * np.where(e, g.eng.to_numpy(), 1 - g.compl.to_numpy())
    return P, C


def _solve_rows(Y, P, C, reg):
    """Closed-form least squares for every row given the other side's factors Y."""
    YtY = Y.T @ Y
    out = np.zeros((P.shape[0], Y.shape[1]))
    eye = reg * np.eye(Y.shape[1])
    for r in range(P.shape[0]):
        cu = C[r]
        A = YtY + (Y.T * (cu - 1)) @ Y + eye
        b = (Y.T * cu) @ P[r]
        out[r] = np.linalg.solve(A, b)
    return out


class ImplicitALS:
    def __init__(self, factors=32, reg=0.5, alpha=10.0, iters=15, seed=42):
        self.factors, self.reg, self.alpha, self.iters, self.seed = factors, reg, alpha, iters, seed

    def fit(self, P, C):
        rng = np.random.default_rng(self.seed)
        self.U = rng.normal(0, 0.01, (P.shape[0], self.factors))
        self.V = rng.normal(0, 0.01, (P.shape[1], self.factors))
        for _ in range(self.iters):
            self.U = _solve_rows(self.V, P, C, self.reg)
            self.V = _solve_rows(self.U, P.T, C.T, self.reg)
        return self

    def fold_in(self, p_row, c_row):
        """User vector for (possibly updated) history with item factors fixed.

        This is the same closed-form step used in training, so it can be run
        for a single user in milliseconds: a small-scale version of the
        "learn from fresh engagement immediately" idea behind Monolith.
        """
        return _solve_rows(self.V, p_row[None, :], c_row[None, :], self.reg)[0]
