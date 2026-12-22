"""SASRec: Self-Attentive Sequential Recommendation (Kang & McAuley, 2018).

The comparison architecture. Instead of a static user profile it reads the
user's sequence of engaged videos with causal self-attention and predicts the
next one. Training follows the paper: at every position the next video is a
positive, a random video the user never engaged with is a negative, and the
loss is binary cross-entropy on their dot-product scores with the output of
the transformer. Item 0 is padding.
"""
import numpy as np
import torch
import torch.nn as nn


class SASRecModel(nn.Module):
    def __init__(self, n_items, dim=64, n_blocks=2, n_heads=2, max_len=50, dropout=0.2, init_std=0.02):
        super().__init__()
        self.item_emb = nn.Embedding(n_items + 1, dim, padding_idx=0)
        self.pos_emb = nn.Embedding(max_len, dim)
        self.drop = nn.Dropout(dropout)
        layer = nn.TransformerEncoderLayer(dim, n_heads, dim_feedforward=dim, dropout=dropout,
                                           batch_first=True, norm_first=True, activation="gelu")
        self.encoder = nn.TransformerEncoder(layer, n_blocks, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(dim)
        self.max_len, self.n_heads = max_len, n_heads
        # Small initialisation matters: PyTorch's default N(0, 1) embeddings, scaled by
        # sqrt(dim), saturate the dot-product scores and the model never learns taste.
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
        nn.init.normal_(self.item_emb.weight, std=init_std)
        nn.init.normal_(self.pos_emb.weight, std=init_std)
        with torch.no_grad():
            self.item_emb.weight[0].zero_()

    def forward(self, seq):                                       # seq: (B, L) item ids, 0 = pad
        L = seq.size(1)
        pos = torch.arange(L, device=seq.device).unsqueeze(0)
        h = self.item_emb(seq) * self.item_emb.embedding_dim ** 0.5 + self.pos_emb(pos)
        pad = seq == 0
        h = self.drop(h) * (~pad).unsqueeze(-1)
        # causal mask + "don't attend to padding"; every position may attend to itself,
        # so no attention row is fully masked (which would produce NaNs)
        eye = torch.eye(L, dtype=torch.bool, device=seq.device)
        causal = torch.triu(torch.ones(L, L, dtype=torch.bool, device=seq.device), 1)
        mask = causal.unsqueeze(0) | (pad.unsqueeze(1) & ~eye)
        mask = mask.repeat_interleave(self.n_heads, 0)
        h = self.encoder(h, mask=mask)
        return self.norm(h) * (~pad).unsqueeze(-1)                # (B, L, dim)


def build_sequences(history, catalog):
    """user_id -> chronological list of engaged item ids (1-based)."""
    eng = history[history.engaged]
    return {u: (g.video_id.map(catalog.vidx).to_numpy() + 1).tolist()
            for u, g in eng.groupby("user_id", sort=False)}


def _windows(seqs, max_len, step):
    """Sliding windows over long histories so every interaction is used in training."""
    out = []
    for s in seqs.values():
        if len(s) < 2:
            continue
        ends = list(range(len(s), 1, -step)) if len(s) > max_len + 1 else [len(s)]
        for e in ends:
            out.append(s[max(0, e - max_len - 1):e])
    return out


def _pad_left(seq, L):
    seq = seq[-L:]
    return [0] * (L - len(seq)) + list(seq)


class SASRec:
    def __init__(self, n_items, dim=64, n_blocks=2, n_heads=2, max_len=50, dropout=0.2, init_std=0.02,
                 epochs=60, batch_size=64, lr=1e-3, seed=42):
        torch.manual_seed(seed); np.random.seed(seed)
        self.rng = np.random.default_rng(seed)
        self.n_items, self.max_len = n_items, max_len
        self.epochs, self.batch_size, self.lr = epochs, batch_size, lr
        self.model = SASRecModel(n_items, dim, n_blocks, n_heads, max_len, dropout, init_std)

    def fit(self, seqs, verbose=True):
        windows = _windows(seqs, self.max_len, step=self.max_len // 2)
        user_items = [set(w) for w in windows]
        inp = torch.tensor([_pad_left(w[:-1], self.max_len) for w in windows])
        pos = torch.tensor([_pad_left(w[1:], self.max_len) for w in windows])
        opt = torch.optim.Adam(self.model.parameters(), lr=self.lr, betas=(0.9, 0.98))
        bce = nn.BCEWithLogitsLoss(reduction="none")
        n = len(windows)
        for ep in range(self.epochs):
            self.model.train()
            neg = np.zeros(pos.shape, dtype=np.int64)              # one negative per position
            for r in range(n):
                cand = self.rng.integers(1, self.n_items + 1, self.max_len)
                bad = np.isin(cand, list(user_items[r]))
                while bad.any():
                    cand[bad] = self.rng.integers(1, self.n_items + 1, bad.sum())
                    bad = np.isin(cand, list(user_items[r]))
                neg[r] = cand
            neg = torch.tensor(neg)
            perm = torch.randperm(n)
            total = 0.0
            for b in range(0, n, self.batch_size):
                ix = perm[b:b + self.batch_size]
                h = self.model(inp[ix])
                pe, ne = self.model.item_emb(pos[ix]), self.model.item_emb(neg[ix])
                pl, nl = (h * pe).sum(-1), (h * ne).sum(-1)
                m = (pos[ix] > 0).float()
                loss = ((bce(pl, torch.ones_like(pl)) + bce(nl, torch.zeros_like(nl))) * m).sum() / m.sum()
                opt.zero_grad(); loss.backward(); opt.step()
                total += loss.item() * len(ix)
            if verbose and (ep % 10 == 0 or ep == self.epochs - 1):
                print(f"  SASRec epoch {ep:3d}  loss {total / n:.4f}")
        return self

    @torch.no_grad()
    def score(self, seq):
        """Scores over all videos (catalog order, 0-based) for the next position."""
        self.model.eval()
        if not seq:
            return np.zeros(self.n_items)
        h = self.model(torch.tensor([_pad_left(seq, self.max_len)]))[0, -1]
        return (self.model.item_emb.weight[1:] @ h).numpy()
