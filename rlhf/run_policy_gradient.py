"""Evaluate the policy-gradient RLHF stage (REINFORCE, PPO) against the fixed re-ranking rule.

    python rlhf/run_policy_gradient.py            # 3 seeds, 1000 test users each (~20-30 min)
    python rlhf/run_policy_gradient.py --quick    # 1 seed, 200 test users

Same protocol as rlhf_feedback_learning.ipynb: simulated users, pairwise feedback, 16 rounds x 5
questions, hyperparameters (beta or kl_coef) tuned on validation users, scores on test users.
Writes rlhf/policy_gradient_results.csv and rlhf/learning_curve_policy_gradient.png.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
import rlhf_lib as R
from policy_gradient import PGConfig

ev = R.ev
ap = argparse.ArgumentParser()
ap.add_argument("--quick", action="store_true")
ap.add_argument("--condition", default="pairwise", choices=R.CONDITIONS)
args = ap.parse_args()
SEEDS, N_TUNE, N_REPORT = ([0], 100, 200) if args.quick else ([0, 1, 2], 300, 1000)
ROUNDS, PER_ROUND, KLS = 16, 5, (1.0, 2.0, 4.0, 8.0)
cond = args.condition
METHODS = ["direct re-rank", "REINFORCE", "PPO"]

curves = {m: [] for m in METHODS}
for seed in SEEDS:
    data = ev.build_dataset(seed=seed)
    fits, emb = ev.standard_components(data)
    w, _ = ev.tune_weights(ev.component_matrices(fits, data, "val"), data)
    cv = R.build_context(data, fits, w, "val", emb, seed=seed)
    ct = R.build_context(data, fits, w, "test", emb, seed=seed)
    rng = np.random.default_rng(seed)
    tune = list(rng.choice(cv.n_users, N_TUNE, replace=False))
    report = list(rng.permutation(ct.n_users)[:N_REPORT])
    kw = dict(rounds=ROUNDS, per_round=PER_ROUND)

    beta, _ = R.tune_beta(cv, cond, tune, seed=seed, **kw)
    runs = {"direct re-rank": dict(beta=beta)}
    for name, algo in [("REINFORCE", "reinforce"), ("PPO", "ppo")]:
        val = {kl: R.run_condition(cv, cond, 0, tune, seed, policy_factory=PGConfig(algo=algo, kl_coef=kl).make, **kw)[0]
                   .iloc[:, 8].mean() for kl in KLS}
        kl = max(val, key=val.get)
        runs[name] = dict(beta=0, policy_factory=PGConfig(algo=algo, kl_coef=kl).make)
        print(f"seed {seed} {name}: val NDCG@10 by kl_coef {val} -> {kl}", flush=True)
    for m, a in runs.items():
        c, _ = R.run_condition(ct, cond, a.pop("beta"), report, seed, **a, **kw)
        c.index = pd.MultiIndex.from_product([[seed], c.index])
        curves[m].append(c)
curves = {m: pd.concat(v) for m, v in curves.items()}

base = curves["direct re-rank"].iloc[:, 0]
rows = []
for m in METHODS:
    for n in (10, 20, 40, 80):
        r = n // PER_ROUND
        t = ev.paired_test(pd.DataFrame({"NDCG@10": curves[m][r]}), pd.DataFrame({"NDCG@10": base}))
        rows.append({"method": m, "interactions": n, "NDCG@10": curves[m][r].mean(), "gain_vs_hybrid": t["diff"],
                     "ci_low": t["ci_low"], "ci_high": t["ci_high"], "rel_gain_%": 100 * t["diff"] / base.mean(),
                     "p": t["p_wilcoxon"]})
out = pd.DataFrame(rows).round(4)
out.to_csv(HERE / "policy_gradient_results.csv", index=False)
print(f"hybrid, no feedback: {base.mean():.4f}\n{out.to_string(index=False)}")
for a in ("REINFORCE", "PPO"):
    t = ev.paired_test(pd.DataFrame({"NDCG@10": curves[a][ROUNDS]}), pd.DataFrame({"NDCG@10": curves["direct re-rank"][ROUNDS]}))
    print(f"{a} minus direct re-rank @80: {t['diff']:+.4f}  CI [{t['ci_low']:+.4f}, {t['ci_high']:+.4f}]  p={t['p_wilcoxon']:.3f}")

fig, ax = plt.subplots(figsize=(8.5, 5))
ax.axhline(base.mean(), color="gray", linestyle="--", label="hybrid, no feedback")
x = np.arange(ROUNDS + 1) * PER_ROUND
for m in METHODS:
    sm = curves[m].groupby(level=0).mean()
    ax.plot(x, sm.mean(), marker="o", label=m)
    ax.fill_between(x, sm.mean() - sm.std().fillna(0), sm.mean() + sm.std().fillna(0), alpha=0.15)
ax.set_xlabel("user interactions"); ax.set_ylabel("NDCG@10 on held-out songs"); ax.set_title(f"Policy gradient vs fixed re-ranking ({cond})")
ax.legend(); plt.tight_layout(); fig.savefig(HERE / "learning_curve_policy_gradient.png", dpi=150)
