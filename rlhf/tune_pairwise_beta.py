"""Tune the feedback strength (beta) of the demo's "A or B?" mode offline, on the hybrid_model.py protocol.

Run from the repo root:  python rlhf/tune_pairwise_beta.py

Protocol (mirrors HybridSystem.ipynb / rlhf_lib.simulate_user):
- Same data and validation-tuned CF/CNN/LSTM blend as the demo (personalize.py).
- Each user's later listens are split at random into two halves. Half A is what the user "likes" and answers
  the A-or-B questions; half B is held out and NDCG@10 is measured on it only.
- 8 rounds x 5 questions. Each question is a random unseen pair from the current top 30; the winner is the
  liked song, chosen with probability sigmoid(3 * utility difference). Pairs with equal utility give no signal.
- Validation stage (fit on train, targets = validation listens) picks beta; the test stage (fit on
  train + validation, targets = test listens) is reported once.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import hybrid_model as H  # noqa: E402
import personalize as P  # noqa: E402
from evaluation import eval_lib as ev  # noqa: E402

BETAS = (0.0, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0)
ROUNDS, PER_ROUND, GAMMA = 8, 5, 3.0
SEED = P.SEED


def stage_profiles(data, embeddings, stage, weights=None):
    fits = {
        "CF": H.cf_fit,
        "CNN": ev.audio_fit(embeddings),
        "LSTM": lambda h, n: H.lstm_fit(h, n, max_len=P.MAX_LEN, epochs=P.LSTM_EPOCHS, seed=SEED,
                                        embedding_dim=embeddings.shape[1], item_embeddings=embeddings),
    }
    histories, targets = data.stage(stage)
    mats = ev.component_matrices(fits, data, stage)
    if weights is None:
        if stage != "val":
            raise ValueError("weights must be tuned on validation before building test profiles")
        weight_targets, _, _ = H._partition_validation(data.val, SEED)
        weights, _ = H._tune_weights(mats, histories, weight_targets)
    feats = H._feature_tensor(mats, histories, data.n_items)
    profiles = []
    for u, history in enumerate(histories):
        base = sum(w * mats[n][u] for n, w in weights.items() if w > 0).astype(np.float32)
        base[history] = -np.inf
        profiles.append(P.Profile(list(history), base, {n: m[u] for n, m in mats.items()}, feats[u],
                                  np.argsort(-base, kind="stable")))
    return histories, targets, profiles, weights


def split_targets(targets, seed):
    liked, heldout = [], []
    for u, t in enumerate(targets):
        items = np.random.default_rng([seed, u]).permutation(sorted(t)).tolist()
        half = max(1, len(items) // 2)
        liked.append(set(items[:half]))
        heldout.append(set(items[half:]))
    return liked, heldout


def simulate(profile, liked, beta, rng):
    order, pairs, asked = profile.order, [], set()
    if beta == 0:
        return order
    for _ in range(ROUNDS):
        for _ in range(PER_ROUND):
            pair = P.pick_pair(order, asked, rng)
            if pair is None:
                continue
            a, b = pair
            asked.add((min(a, b), max(a, b)))
            gap = (a in liked) - (b in liked)
            if gap == 0:
                continue
            a_wins = rng.random() < 1 / (1 + np.exp(-GAMMA * gap))
            pairs.append((a, b) if a_wins else (b, a))
        order, _ = P.rerank_pairs(profile, pairs, beta)
    return order


def evaluate(profiles, histories, liked, heldout, beta):
    recs, keep = [], []
    for u, p in enumerate(profiles):
        if not heldout[u]:
            continue
        order = simulate(p, liked[u], beta, np.random.default_rng([SEED, u]))
        skip = set(histories[u]) | liked[u]
        recs.append([int(i) for i in order if int(i) not in skip][:10])
        keep.append(u)
    return ev.ranking_metrics(np.array(recs), [heldout[u] for u in keep], (10,))["NDCG@10"]


def run(data, embeddings, stage, betas, weights=None):
    histories, targets, profiles, weights = stage_profiles(data, embeddings, stage, weights)
    liked, heldout = split_targets(targets, SEED)
    scores = {b: evaluate(profiles, histories, liked, heldout, b) for b in betas}
    return scores, weights


def table(scores):
    base = scores[0.0]
    rows = []
    for beta, s in scores.items():
        d = ev.paired_test(pd.DataFrame({"NDCG@10": s}), pd.DataFrame({"NDCG@10": base})) if beta else None
        rows.append({"beta": beta, "NDCG@10": s.mean(),
                     "gain_vs_no_feedback": 0.0 if d is None else d["diff"],
                     "ci_low": np.nan if d is None else d["ci_low"],
                     "ci_high": np.nan if d is None else d["ci_high"],
                     "p": np.nan if d is None else d["p_wilcoxon"]})
    return pd.DataFrame(rows).round(4)


if __name__ == "__main__":
    data = H.load_dataset(n_users=P.N_USERS, n_items=P.N_ITEMS, min_unique=P.MIN_UNIQUE,
                          min_val_targets=P.MIN_VAL_TARGETS, seed=SEED)
    embeddings = ev.load_cnn(data.items)

    val_scores, weights = run(data, embeddings, "val", BETAS)
    val = table(val_scores)
    print("Validation stage (choose beta here):\n", val.to_string(index=False))
    best = float(val.loc[val[val.beta > 0]["NDCG@10"].idxmax(), "beta"])
    print(f"\nBest beta on validation: {best}")

    test_scores, _ = run(data, embeddings, "test", (0.0, best, P.BETA_PAIRS, P.BETA), weights)
    test = table(test_scores)
    print("\nTest stage (reported once):\n", test.drop_duplicates("beta").to_string(index=False))
    out = ROOT / "rlhf" / "pairwise_beta_tuning.csv"
    pd.concat([val.assign(stage="val"), test.assign(stage="test")]).to_csv(out, index=False)
    print(f"\nSaved {out}")
