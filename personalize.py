"""Personalised recommendations for the demo, built on the team's hybrid_model.py.

Same protocol as HybridSystem.ipynb: Music4All-Onion listening history (the shared user split, eval_lib.SHARED_DATA:
4,000 users, 3,000 train-user-selected songs, seed 0), CNN audio embeddings, and a next-song LSTM initialised with the CNN vectors, fit on
train + validation users' histories.

Two kinds of feedback re-rank the blended scores:
- "like":     the team's pointwise reward model (hybrid_model.feedback_rerank): liked songs are positives,
              unlabelled top candidates are implicit negatives.
- "pairwise": "A or B?" answers fit with rlhf_lib's Bradley-Terry reward model on the same features.

Pure logic, no Streamlit.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

import hybrid_model as H
from evaluation import eval_lib as ev
from rlhf import rlhf_lib as R

SEED = 42                      # model seed (LSTM init)
DATA_SEED = 0                  # shared user-split data; sizes live in eval_lib.SHARED_DATA
LSTM_EPOCHS, MAX_LEN = 3, 50
LSTM_PATH = Path(__file__).resolve().parent / "models" / "demo_lstm.keras"  # trained once, reused on restart

# Validation-tuned values printed by run_experiment in HybridSystem.ipynb.
# The tuned blend is LSTM only (CNN weight 0); the CNN still feeds the feedback reward models.
WEIGHTS = {"CNN": 0.0, "LSTM": 1.0}
BETA = 0.5          # feedback strength for "like", tuned on validation users in HybridSystem.ipynb
BETA_PAIRS = 0.02   # for "A or B?": best of (0, .02, .05, .1, .2, .5, 1) on validation users, see
                    # rlhf/tune_pairwise_beta.py. Above 0.2 it hurt ranking quality on validation users.
POOL_SIZE = 100     # pairwise features are z-scored over the top-POOL_SIZE candidates
SHOW = 30           # A/B questions are drawn from the current top-SHOW songs
C = 0.1             # reward-model regularisation, as in rlhf_lib


@dataclass
class Model:
    names: list[str]            # "Artist - Song" per catalog item
    ids: list[str]              # Music4All track id per item (audio file name)
    scorers: dict               # component name -> scorer(history) -> (n_items,)
    histories: list[list[int]]  # train + validation histories (popularity feature)

    @property
    def n_items(self) -> int:
        return len(self.names)


def load_model() -> Model:
    data = H.load_user_split_dataset(seed=DATA_SEED)
    embeddings = ev.load_cnn(data.items)
    histories = data.fit_stage("test")   # train + val users' full histories
    scorers = {
        "CNN": ev.audio_fit(embeddings)(histories, data.n_items),
        "LSTM": H.lstm_fit(
            histories, data.n_items, max_len=MAX_LEN, epochs=LSTM_EPOCHS, seed=SEED,
            embedding_dim=embeddings.shape[1], item_embeddings=embeddings, model_path=LSTM_PATH,
        ),
    }
    return Model(H.load_track_names(data.items), list(data.items), scorers, histories)


@dataclass
class Profile:
    picks: list[int]
    base: np.ndarray       # (n_items,) blended score, picked songs masked to -inf
    comps: dict            # component name -> normalised score per item
    features: np.ndarray   # (n_items, n_components + 1) reward-model features (components + popularity)
    order: np.ndarray      # item ids by base score, best first


def build_profile(model: Model, picks: list[int]) -> Profile:
    """Score every song for a taste profile (the picked songs, in listening order)."""
    comps = {
        name: ev._minmax_rows(np.asarray(scorer(list(picks)), dtype=np.float32)[None])[0]
        for name, scorer in model.scorers.items()
    }
    base = np.zeros(model.n_items, dtype=np.float32)
    for name, weight in WEIGHTS.items():
        if weight > 0:
            base += weight * comps[name]
    base[picks] = -np.inf
    features = H._feature_tensor({n: c[None] for n, c in comps.items()}, model.histories, model.n_items)[0]
    return Profile(list(picks), base, comps, features, np.argsort(-base, kind="stable"))


def _finish(profile: Profile, feedback: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Order by base + feedback; picked songs stay masked (-inf) and get no feedback term."""
    return np.argsort(-(profile.base + feedback), kind="stable"), feedback


def rerank_likes(profile: Profile, liked: list[int], beta: float = BETA) -> tuple[np.ndarray, np.ndarray]:
    """Team pointwise reward model. Returns (item order best first, feedback term per item)."""
    scores = H.feedback_rerank(
        profile.base[None], profile.features[None], [profile.picks], [liked], beta,
    )[0]
    seen = np.isfinite(profile.base)
    feedback = np.zeros_like(scores)
    feedback[seen] = scores[seen] - profile.base[seen]
    return _finish(profile, feedback)


def rerank_pairs(profile: Profile, pairs: list[tuple[int, int]], beta: float = BETA_PAIRS,
                 ) -> tuple[np.ndarray, np.ndarray]:
    """Bradley-Terry reward from (winner, loser) item pairs. Like rlhf_lib, only the top-POOL_SIZE
    candidates are re-ranked: their reward is min-max scaled to [0, 1] within the pool and multiplied
    by beta, so a reward fit on a few answers can't pull unrelated songs from the rest of the catalog."""
    feedback = np.zeros(len(profile.base), dtype=np.float32)
    if pairs:
        pool = profile.order[:POOL_SIZE]
        mean = profile.features[pool].mean(axis=0)
        scale = profile.features[pool].std(axis=0) + 1e-8
        z = (profile.features[pool] - mean) / scale
        w = R._fit("pairwise", [(a, b) for a, b in pairs], [], (profile.features - mean) / scale, C)
        reward = z @ w
        span = np.ptp(reward)
        if span > 0:
            feedback[pool] = beta * (reward - reward.min()) / span
    return _finish(profile, feedback)


def artist_of(name: str) -> str:
    return name.split(" - ", 1)[0]


def diversify(order: np.ndarray, names: list[str], max_per_artist: int) -> np.ndarray:
    """Re-order so no artist holds more than max_per_artist slots in a row of the ranking.

    Greedy and stable: walk the ranking best first and push a song back (keeping its relative order)
    once its artist already has max_per_artist songs placed. Deferred songs follow the rest, so
    nothing is dropped. Only affects what is shown; it does not change the model's scores.
    """
    counts: dict[str, int] = {}
    keep, deferred = [], []
    for item in order:
        artist = artist_of(names[int(item)])
        if counts.get(artist, 0) < max_per_artist:
            counts[artist] = counts.get(artist, 0) + 1
            keep.append(item)
        else:
            deferred.append(item)
    return np.asarray(keep + deferred, dtype=order.dtype)


def pick_pair(order: np.ndarray, asked: set, rng: np.random.Generator) -> tuple[int, int] | None:
    """A random pair from the current top-SHOW songs that has not been asked yet."""
    top = order[:SHOW]
    for _ in range(50):
        a, b = (int(x) for x in rng.choice(top, 2, replace=False))
        if (min(a, b), max(a, b)) not in asked:
            return a, b
    return None
