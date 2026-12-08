"""Personalised recommendations: taste profile (hybrid) + preference feedback (RLHF re-ranking).

Pure logic, no Streamlit, so it can be tested on its own. Mirrors evaluation/eval_lib.py and
rlhf/rlhf_lib.py: same data split, same components, same reward model.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "evaluation"))
sys.path.insert(0, str(ROOT / "rlhf"))
import eval_lib as ev  # noqa: E402
import rlhf_lib as R  # noqa: E402

# Hybrid weights tuned on the validation split (seed 0) in rlhf/rlhf_feedback_learning.ipynb.
# Audio and CNN got zero weight in the tuned hybrid, but they are still features the
# feedback reward model can learn to use.
WEIGHTS = {"CF": 0.2, "Audio": 0.0, "Seq": 0.8, "CNN": 0.0}
# Feedback strength tuned per condition on validation users (seed 0) in the same notebook.
BETA = {"pointwise": 0.1, "pairwise": 0.02}
POOL_SIZE = 100
SHOW = 30        # feedback questions are drawn from the current top-SHOW songs
C = 0.1          # reward-model regularisation, as in rlhf_lib.simulate_user


@dataclass
class Model:
    names: list[str]                       # display name per item
    ids: list[str]                         # Music4All track id per item (audio file name)
    scorers: dict                          # component name -> scorer(history) -> (n_items,)
    pop: np.ndarray                        # (n_items,) normalised log popularity

    @property
    def n_items(self) -> int:
        return len(self.names)


def load_model(seed: int = 0) -> Model:
    data = ev.build_dataset(seed=seed)
    fits, _ = ev.standard_components(data)
    histories, _ = data.stage("test")      # train + val, as in the evaluation's test stage
    scorers = {k: f(histories, data.n_items) for k, f in fits.items()}
    pop = np.log1p(ev._interaction_matrix(histories, data.n_items).sum(axis=0))
    pop = (pop - pop.min()) / (pop.max() - pop.min() + 1e-9)
    return Model(ev.load_names(data.items), list(data.items), scorers, pop)


@dataclass
class Profile:
    pool: np.ndarray          # item ids of the top-POOL_SIZE candidates (history excluded)
    base: np.ndarray          # hybrid score per pool item
    comps: dict               # component name -> normalised score per pool item
    phi: np.ndarray           # (pool, features) z-scored reward-model features


def build_profile(model: Model, picks: list[int]) -> Profile:
    """Score every song for a taste profile (the picked songs, in order) and keep the top pool."""
    comps_all = {}
    for name, scorer in model.scorers.items():
        s = np.asarray(scorer(list(picks)), dtype=np.float32)[None]
        comps_all[name] = ev._minmax_rows(s)[0]
    score = sum(w * comps_all[n] for n, w in WEIGHTS.items() if w > 0)
    score = np.asarray(score, dtype=np.float64).copy()
    score[picks] = -np.inf

    pool = np.argpartition(-score, POOL_SIZE)[:POOL_SIZE]
    pool = pool[np.argsort(-score[pool])]

    cols = [comps_all[n][pool] for n in model.scorers] + [model.pop[pool]]
    phi = np.column_stack(cols)
    phi = (phi - phi.mean(axis=0)) / (phi.std(axis=0) + 1e-8)
    return Profile(pool, score[pool], {n: c[pool] for n, c in comps_all.items()}, phi)


def reward_weights(profile: Profile, condition: str, points: list, pairs: list) -> np.ndarray:
    """Fit the reward model w from feedback (pool indices): likes/skips or (winner, loser) pairs."""
    return R._fit(condition, pairs, points, profile.phi, C)


def rerank(profile: Profile, w: np.ndarray, beta: float) -> tuple[np.ndarray, np.ndarray]:
    """Order of pool indices by base + beta * reward, and the reward term per pool item."""
    reward = profile.phi @ w
    order = np.argsort(-(profile.base + beta * reward), kind="stable")
    return order, reward


def pick_pair(order: np.ndarray, asked: set, rng: np.random.Generator) -> tuple[int, int] | None:
    """A random pair from the current top-SHOW that has not been asked yet."""
    top = order[:SHOW]
    for _ in range(50):
        a, b = (int(x) for x in rng.choice(top, 2, replace=False))
        if (min(a, b), max(a, b)) not in asked:
            return a, b
    return None
