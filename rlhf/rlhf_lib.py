"""Preference-based reward learning on top of the hybrid recommender.

Setup
-----
- Base policy: the tuned hybrid (CF, Audio, LSTM, CNN) from evaluation/eval_lib.py, with no feedback.
- Simulated users: each user's later listens (their test songs from Music4All-Onion) are split at
  random into two halves.
    * half A is what the user liked: used to answer feedback questions.
    * half B is held out: NDCG@10 is measured on B only, so feedback can never leak the answer.
  A liked song's utility is log(1 + number of times the user played it); everything else is 0.
- Reward model: r(u, s) = w . phi(u, s), where phi holds the song's z-scored component scores
  (CF, audio, CNN, sequence, popularity, optionally a few audio-embedding dimensions) among the user's
  top candidates. w starts at 0 and is learned per user from that user's own feedback.
- Policy step: re-rank the hybrid's top `pool_size` songs by  base_score + beta * r(u, s).
  beta is tuned on the validation stage.

Feedback conditions (compared at the same number of user interactions)
---------------------------------------------------------------------
- "pointwise":        like / skip on one shown song (noisy)   -> logistic regression on phi
- "pairwise":         "A or B?" on two shown songs (noisy)    -> Bradley-Terry on phi(A) - phi(B)
- "pairwise-active":  like pairwise, but asks the pair the current model is least sure about
Pairs of equally-valued songs (e.g. both unheard) carry no information; they use up an
interaction but give no training pair.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "evaluation"))
import eval_lib as ev  # noqa: E402

K = 10
CONDITIONS = ("pointwise", "pairwise", "pairwise-active")


# --------------------------------------------------------------------------- context

@dataclass
class Context:
    data: ev.Dataset
    stage: str
    histories: list[list[int]]
    targets: list[set[int]]
    base: np.ndarray                 # (users, items) hybrid score, min-max normalised per user
    comps: dict[str, np.ndarray]     # component score matrices, same shape
    pop: np.ndarray                  # (items,) log popularity, min-max normalised
    emb: np.ndarray | None           # (items, d) reduced audio embedding, or None
    plays: list[dict[int, int]]      # per user: item -> number of plays
    n_users: int = field(init=False)

    def __post_init__(self):
        self.n_users = len(self.histories)


def build_context(data: ev.Dataset, fits: dict[str, ev.Fit], weights: dict[str, float],
                  stage: str, item_emb: np.ndarray | None = None, n_emb: int = 16,
                  seed: int = 0, n_listen_users: int = 4000) -> Context:
    """Score matrices, hybrid base scores and play counts for one stage ('val' or 'test')."""
    histories, targets = data.stage(stage)
    comps = ev.component_matrices(fits, data, stage)
    base = sum(w * comps[n] for n, w in weights.items() if w > 0)

    counts = ev._interaction_matrix(histories, data.n_items).sum(axis=0)
    pop = np.log1p(counts)
    pop = (pop - pop.min()) / (pop.max() - pop.min() + 1e-9)

    emb = None
    if item_emb is not None:
        centred = item_emb - item_emb.mean(axis=0)
        _, _, vt = np.linalg.svd(centred, full_matrices=False)
        emb = (centred @ vt[:n_emb].T).astype(np.float32)

    listens = ev.load_listens(seed, n_listen_users)
    item_index = {t: i for i, t in enumerate(data.items)}
    listens = listens[listens["user_id"].isin(set(data.users)) & listens["track_id"].isin(item_index)]
    size = listens.groupby(["user_id", "track_id"]).size()
    by_user: dict[int, dict[int, int]] = {u: {} for u in data.users}
    for (u, t), n in size.items():
        by_user[u][item_index[t]] = int(n)
    plays = [by_user[u] for u in data.users]
    return Context(data, stage, histories, targets, base.astype(np.float32), comps, pop, emb, plays)


# --------------------------------------------------------------------------- one user

@dataclass
class UserProblem:
    pool: np.ndarray        # candidate item ids (hybrid top-N, history excluded)
    base: np.ndarray        # hybrid score per pool item
    phi: np.ndarray         # (pool, d) z-scored features
    util: np.ndarray        # true utility per pool item (hidden from the model)
    heldout: set[int]       # half B: what we evaluate on


def make_problem(ctx: Context, u: int, rng: np.random.Generator, pool_size: int = 100,
                 use_emb: bool = False) -> UserProblem | None:
    """Split the user's test songs into feedback half A and held-out half B; build the candidate pool."""
    tgt = np.array(sorted(ctx.targets[u]))
    if len(tgt) < 2:
        return None
    tgt = rng.permutation(tgt)
    half = len(tgt) // 2
    liked, heldout = tgt[:half], set(int(i) for i in tgt[half:])

    score = ctx.base[u].copy()
    score[ctx.histories[u]] = -np.inf
    pool = np.argpartition(-score, pool_size)[:pool_size]
    pool = pool[np.argsort(-score[pool])]

    cols = [m[u, pool] for m in ctx.comps.values()] + [ctx.pop[pool]]
    phi = np.column_stack(cols)
    if use_emb and ctx.emb is not None:
        phi = np.column_stack([phi, ctx.emb[pool]])
    phi = (phi - phi.mean(axis=0)) / (phi.std(axis=0) + 1e-8)

    pos = {int(i): j for j, i in enumerate(pool)}
    util = np.zeros(len(pool))
    for i in liked:
        if int(i) in pos:
            util[pos[int(i)]] = np.log1p(ctx.plays[u].get(int(i), 1))
    return UserProblem(pool, score[pool], phi, util, heldout)


def _ndcg(recs: np.ndarray, relevant: set[int], k: int = K) -> float:
    disc = 1 / np.log2(np.arange(2, k + 2))
    hits = np.array([r in relevant for r in recs[:k]], dtype=float)
    ideal = disc[: min(len(relevant), k)].sum()
    return float((hits * disc).sum() / ideal) if ideal > 0 else 0.0


def ceiling(p: UserProblem, k: int = K) -> float:
    """Best NDCG@k reachable by re-ranking this pool."""
    in_pool = [i for i in p.pool if int(i) in p.heldout]
    return _ndcg(np.array(in_pool + [-1] * k), p.heldout, k)


def fit_pointwise_reward(features: np.ndarray, labels: np.ndarray, C: float = 0.1) -> np.ndarray:
    """Fit the pointwise reward weights used by feedback-based rerankers."""
    features = np.asarray(features, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int32)
    if features.ndim != 2 or labels.ndim != 1 or len(features) != len(labels):
        raise ValueError("features must be 2-D and labels must match its row count")
    if not len(labels) or len(np.unique(labels)) < 2:
        return np.zeros(features.shape[1], dtype=np.float64)
    return LogisticRegression(C=C, max_iter=200).fit(features, labels).coef_[0]


def _fit(kind: str, X_pairs: list, y_points: list, phi: np.ndarray, C: float) -> np.ndarray:
    d = phi.shape[1]
    if kind == "pointwise":
        if not y_points:
            return np.zeros(d)
        idx = [i for i, _ in y_points]
        y = [lab for _, lab in y_points]
        return fit_pointwise_reward(phi[idx], np.asarray(y), C)
    if not X_pairs:
        return np.zeros(d)
    diff = np.array([phi[a] - phi[b] for a, b in X_pairs])
    X = np.vstack([diff, -diff])
    y = np.r_[np.ones(len(diff)), np.zeros(len(diff))]
    return LogisticRegression(C=C, fit_intercept=False, max_iter=200).fit(X, y).coef_[0]


def simulate_user(p: UserProblem, condition: str, beta: float, rng: np.random.Generator,
                  rounds: int = 16, per_round: int = 5, show: int = 30,
                  gamma: float = 3.0, flip: float = 0.1, C: float = 0.1) -> tuple[np.ndarray, float]:
    """Interactive feedback loop for one simulated user.

    Returns (NDCG@10 on the held-out half after each round, index 0 = before any feedback;
    reward-model AUC for liked vs. other songs at the end, nan if nothing was learned).
    """
    w = np.zeros(p.phi.shape[1])
    pairs, points, seen = [], [], set()
    curve = []

    def order() -> np.ndarray:
        return np.argsort(-(p.base + beta * (p.phi @ w)), kind="stable")

    for r in range(rounds + 1):
        o = order()
        curve.append(_ndcg(p.pool[o[:K]], p.heldout))
        if r == rounds:
            break
        top = o[:show]
        for _ in range(per_round):
            if condition == "pointwise":
                fresh = [i for i in top if i not in seen]
                if not fresh:
                    continue
                i = int(rng.choice(fresh))
                seen.add(i)
                label = int(p.util[i] > 0)
                points.append((i, label ^ int(rng.random() < flip)))
            else:
                if condition == "pairwise":
                    a, b = rng.choice(top, 2, replace=False)
                else:   # active: of 20 random pairs, ask the one the model is least sure about
                    cand = [rng.choice(top, 2, replace=False) for _ in range(20)]
                    a, b = min(cand, key=lambda ab: abs((p.phi[ab[0]] - p.phi[ab[1]]) @ w))
                du = p.util[a] - p.util[b]
                if du == 0:
                    continue                      # tie: no information
                a_wins = rng.random() < 1 / (1 + np.exp(-gamma * du))
                pairs.append((a, b) if a_wins else (b, a))
        w = _fit("pointwise" if condition == "pointwise" else "pairwise", pairs, points, p.phi, C)

    liked, other = p.util > 0, p.util == 0
    if not np.any(w) or not liked.any() or not other.any():
        auc = np.nan
    else:
        reward = p.phi @ w
        auc = float((reward[liked][:, None] > reward[other][None, :]).mean())
    return np.array(curve), auc


# --------------------------------------------------------------------------- experiments

def run_condition(ctx: Context, condition: str, beta: float, users: list[int], seed: int = 0,
                  pool_size: int = 100, use_emb: bool = False, **kw) -> tuple[pd.DataFrame, pd.Series]:
    """Run a condition for many users. Returns (users x rounds NDCG@10, per-user reward AUC)."""
    rows, aucs, ids = [], [], []
    for u in users:
        rng = np.random.default_rng([seed, u])
        p = make_problem(ctx, u, rng, pool_size, use_emb)
        if p is None:
            continue
        curve, auc = simulate_user(p, condition, beta, rng, **kw)
        rows.append(curve); aucs.append(auc); ids.append(u)
    return pd.DataFrame(rows, index=ids), pd.Series(aucs, index=ids, name="reward_auc")


def tune_beta(ctx: Context, condition: str, users: list[int], betas=(0.02, 0.05, 0.1, 0.2),
              at_round: int = 8, seed: int = 0, **kw) -> tuple[float, pd.Series]:
    """Pick beta by held-out NDCG@10 at `at_round` rounds of feedback (use a validation-stage context)."""
    scores = {b: run_condition(ctx, condition, b, users, seed, **kw)[0].iloc[:, at_round].mean()
              for b in betas}
    s = pd.Series(scores, name="NDCG@10")
    return float(s.idxmax()), s


def pool_ceiling(ctx: Context, users: list[int], seed: int = 0, pool_size: int = 100) -> float:
    vals = []
    for u in users:
        p = make_problem(ctx, u, np.random.default_rng([seed, u]), pool_size)
        if p is not None:
            vals.append(ceiling(p))
    return float(np.mean(vals))
