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

Reward heads
------------
- linear (default): w . phi, with w learned per user from scratch.
- neural (`net=RewardNet`): a small MLP is pretrained on pooled pairwise feedback from *other*
  (validation-stage) users. It turns phi into richer features [phi, hidden units, net score]; each
  user still fits only a small linear head on those features from their own feedback. w starts at
  0, so with no feedback the ranking is still exactly the hybrid's.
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
                  seed: int = 0, n_listen_users: int | None = None) -> Context:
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

    # Rows are the scored users of this stage. A user-split dataset scores different users in each
    # stage (data.eval_users); a timeline-split dataset scores everyone (data.users).
    row_users = getattr(data, "eval_users", {}).get(stage) or data.users
    if n_listen_users is None:
        n_listen_users = data.config.get("n_users", 4000)
    listens = ev.load_listens(seed, n_listen_users)
    item_index = {t: i for i, t in enumerate(data.items)}
    listens = listens[listens["user_id"].isin(set(row_users)) & listens["track_id"].isin(item_index)]
    size = listens.groupby(["user_id", "track_id"]).size()
    by_user: dict[int, dict[int, int]] = {u: {} for u in row_users}
    for (u, t), n in size.items():
        by_user[u][item_index[t]] = int(n)
    plays = [by_user[u] for u in row_users]
    return Context(data, stage, histories, targets, base.astype(np.float32), comps, pop, emb, plays)


# --------------------------------------------------------------------------- neural reward net

def _zscore(x: np.ndarray) -> np.ndarray:
    return (x - x.mean(axis=0)) / (x.std(axis=0) + 1e-8)


class RewardNet:
    """Small MLP  s(phi) = v . tanh(phi W + b), trained with the Bradley-Terry pairwise loss (numpy, Adam).

    Pretrained once on pooled feedback from many users, then frozen. `features(phi)` returns
    [phi, hidden units, s], z-scored within the user's candidate pool, for the per-user linear head.
    """

    def __init__(self, d: int, hidden: int = 16, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.p = {"W": rng.normal(0, 1 / np.sqrt(d), (d, hidden)), "b": np.zeros(hidden),
                  "v": rng.normal(0, 1 / np.sqrt(hidden), hidden)}
        self.d, self.hidden = d, hidden

    def _hidden(self, x: np.ndarray) -> np.ndarray:
        return np.tanh(x @ self.p["W"] + self.p["b"])

    def score(self, x: np.ndarray) -> np.ndarray:
        return self._hidden(x) @ self.p["v"]

    def features(self, phi: np.ndarray) -> np.ndarray:
        h = self._hidden(phi)
        return np.column_stack([phi, _zscore(h), _zscore(h @ self.p["v"])])

    def fit(self, win: np.ndarray, lose: np.ndarray, epochs: int = 40, lr: float = 3e-3,
            wd: float = 1e-3, batch: int = 512, seed: int = 0) -> list[float]:
        """Minimise -log sigmoid(s(win) - s(lose)) + wd * |params|^2. Returns the loss per epoch."""
        rng = np.random.default_rng(seed)
        m = {k: np.zeros_like(v) for k, v in self.p.items()}
        v2 = {k: np.zeros_like(v) for k, v in self.p.items()}
        t, history = 0, []
        for _ in range(epochs):
            order = rng.permutation(len(win))
            total = 0.0
            for i in range(0, len(order), batch):
                idx = order[i:i + batch]
                xa, xb = win[idx], lose[idx]
                ha, hb = self._hidden(xa), self._hidden(xb)
                margin = (ha - hb) @ self.p["v"]
                total += float(np.logaddexp(0, -margin).sum())
                g = -1 / (1 + np.exp(margin)) / len(idx)          # d loss / d margin
                dv = (ha - hb).T @ g
                da = (g[:, None] * self.p["v"]) * (1 - ha ** 2)
                db = -(g[:, None] * self.p["v"]) * (1 - hb ** 2)
                grad = {"v": dv, "W": xa.T @ da + xb.T @ db, "b": (da + db).sum(axis=0)}
                t += 1
                for k in self.p:
                    gk = grad[k] + wd * self.p[k]
                    m[k] = 0.9 * m[k] + 0.1 * gk
                    v2[k] = 0.999 * v2[k] + 0.001 * gk ** 2
                    self.p[k] -= lr * (m[k] / (1 - 0.9 ** t)) / (np.sqrt(v2[k] / (1 - 0.999 ** t)) + 1e-8)
            history.append(total / len(win))
        return history


def pretrain_reward_net(ctx: Context, users: list[int], seed: int = 0, pool_size: int = 100,
                        use_emb: bool = False, hidden: int = 16, gamma: float = 3.0,
                        per_liked: int = 10, **fit_kw) -> RewardNet:
    """Pretrain a RewardNet on pooled noisy pairwise feedback from `users` (use validation-stage users).

    For each user, every liked pool song is paired with up to `per_liked` unheard pool songs; the
    winner is drawn from the same noisy Bradley-Terry answer model the simulated user uses.
    """
    win, lose = [], []
    for u in users:
        rng = np.random.default_rng([seed, 7919, u])
        p = make_problem(ctx, u, rng, pool_size, use_emb)
        if p is None:
            continue
        liked, other = np.flatnonzero(p.util > 0), np.flatnonzero(p.util == 0)
        if not len(liked) or not len(other):
            continue
        for i in liked:
            for j in rng.choice(other, min(per_liked, len(other)), replace=False):
                du = p.util[i] - p.util[j]
                a_wins = rng.random() < 1 / (1 + np.exp(-gamma * du))
                win.append(p.phi[i] if a_wins else p.phi[j])
                lose.append(p.phi[j] if a_wins else p.phi[i])
    if not win:
        raise ValueError("no training pairs: the pretraining users have no liked songs in their pools")
    net = RewardNet(np.asarray(win).shape[1], hidden, seed)
    net.fit(np.asarray(win), np.asarray(lose), seed=seed, **fit_kw)
    return net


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
                  gamma: float = 3.0, flip: float = 0.1, C: float = 0.1,
                  net: RewardNet | None = None, policy_factory=None) -> tuple[np.ndarray, float]:
    """Interactive feedback loop for one simulated user.

    Returns (NDCG@10 on the held-out half after each round, index 0 = before any feedback;
    reward-model AUC for liked vs. other songs at the end, nan if nothing was learned).
    `net` switches the reward head from linear-in-phi to the pretrained neural features.
    `policy_factory(base, F)` (e.g. `policy_gradient.PGConfig(...).make`) replaces the fixed re-ranking
    rule `base + beta * F @ w` with a policy trained by policy gradient against the reward model;
    `beta` is then unused.
    """
    F = p.phi if net is None else net.features(p.phi)
    w = np.zeros(F.shape[1])
    pairs, points, seen = [], [], set()
    curve = []

    policy = policy_factory(p.base, F) if policy_factory else None

    def order() -> np.ndarray:
        if policy is not None:
            return np.argsort(-policy.score(), kind="stable")
        return np.argsort(-(p.base + beta * (F @ w)), kind="stable")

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
                    a, b = min(cand, key=lambda ab: abs((F[ab[0]] - F[ab[1]]) @ w))
                du = p.util[a] - p.util[b]
                if du == 0:
                    continue                      # tie: no information
                a_wins = rng.random() < 1 / (1 + np.exp(-gamma * du))
                pairs.append((a, b) if a_wins else (b, a))
        w = _fit("pointwise" if condition == "pointwise" else "pairwise", pairs, points, F, C)
        if policy is not None:
            policy.improve(w, rng)

    liked, other = p.util > 0, p.util == 0
    if not np.any(w) or not liked.any() or not other.any():
        auc = np.nan
    else:
        reward = F @ w if policy is None else policy.score()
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


def compare_heads(ctx_val: Context, ctx_test: Context, seed: int, report_users: list[int],
                  heads=("linear", "neural"), conditions=CONDITIONS, n_tune: int = 100,
                  n_pretrain: int = 1500, rounds: int = 16, per_round: int = 5,
                  **net_kw) -> dict[tuple[str, str], dict]:
    """Linear vs. neural reward head on identical users, with beta tuned per (head, condition).

    Validation-stage users are split three ways with no overlap with the test users: `n_tune` pick
    beta, up to `n_pretrain` pretrain the RewardNet, and the test users in `report_users` are scored.
    Returns {(head, condition): {"curves": users x rounds NDCG@10, "auc": Series, "beta": float}}.
    """
    perm = list(np.random.default_rng([seed, 31]).permutation(ctx_val.n_users))
    tune_users, pre_users = perm[:n_tune], perm[n_tune:n_tune + n_pretrain]
    net = pretrain_reward_net(ctx_val, pre_users, seed=seed, **net_kw) if "neural" in heads else None
    out = {}
    for head in heads:
        h = net if head == "neural" else None
        for cond in conditions:
            beta, _ = tune_beta(ctx_val, cond, tune_users, seed=seed, rounds=rounds, per_round=per_round, net=h)
            c, a = run_condition(ctx_test, cond, beta, report_users, seed, rounds=rounds, per_round=per_round, net=h)
            out[(head, cond)] = {"curves": c, "auc": a, "beta": beta}
    return out
