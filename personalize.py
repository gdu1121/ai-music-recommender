"""Personalised recommendations for the demo, built on the team's hybrid_model.py.

<<<<<<< HEAD
Same protocol as HybridSystem.ipynb: Music4All listening history (800 users, 5,000 train-selected
songs, seed 42), user-KNN collaborative filtering, CNN audio embeddings, and a next-song LSTM
initialised with the CNN vectors. Component weights are tuned on validation histories; scorers are
then fit on train + validation histories.
=======
Same protocol as HybridSystem.ipynb: Music4All-Onion listening history (the shared user split, eval_lib.SHARED_DATA:
4,000 users, 3,000 train-user-selected songs, seed 0), CNN audio embeddings, and a next-song LSTM initialised with the CNN vectors, fit on
train + validation users' histories.
>>>>>>> ac07013c655aff60c5b2f79cc77a109d4af4bb50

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

BETA = 0.5          # initial feedback strength; recalibrate after changing the component blend
BETA_PAIRS = 0.02   # initial A/B strength; recalibrate with rlhf/tune_pairwise_beta.py
POOL_SIZE = 100     # pairwise features are z-scored over the top-POOL_SIZE candidates
SHOW = 30           # A/B questions are drawn from the current top-SHOW songs
C = 0.1             # reward-model regularisation, as in rlhf_lib


@dataclass
class Model:
    names: list[str]            # "Artist - Song" per catalog item
    ids: list[str]              # Music4All track id per item (audio file name)
    scorers: dict               # component name -> scorer(history) -> (n_items,)
    histories: list[list[int]]  # train + validation histories (popularity feature)
    weights: dict[str, float]   # validation-tuned CF/CNN/LSTM blend weights

    @property
    def n_items(self) -> int:
        return len(self.names)


def load_model() -> Model:
    data = H.load_user_split_dataset(seed=DATA_SEED)
    embeddings = ev.load_cnn(data.items)
<<<<<<< HEAD
    histories, _ = data.stage("test")
    fits = {
        "CF": H.cf_fit,
        "CNN": ev.audio_fit(embeddings),
        "LSTM": lambda user_histories, n_items: H.lstm_fit(
            user_histories, n_items, max_len=MAX_LEN, epochs=LSTM_EPOCHS, seed=SEED,
            embedding_dim=embeddings.shape[1], item_embeddings=embeddings,
=======
    histories = data.fit_stage("test")   # train + val users' full histories
    scorers = {
        "CNN": ev.audio_fit(embeddings)(histories, data.n_items),
        "LSTM": H.lstm_fit(
            histories, data.n_items, max_len=MAX_LEN, epochs=LSTM_EPOCHS, seed=SEED,
            embedding_dim=embeddings.shape[1], item_embeddings=embeddings, model_path=LSTM_PATH,
>>>>>>> ac07013c655aff60c5b2f79cc77a109d4af4bb50
        ),
    }
    val_histories, _ = data.stage("val")
    val_matrices = ev.component_matrices(fits, data, "val")
    weight_targets, _, _ = H._partition_validation(data.val, SEED)
    weights, _ = H._tune_weights(val_matrices, val_histories, weight_targets)
    scorers = {name: fit(histories, data.n_items) for name, fit in fits.items()}
    return Model(
        H.load_track_names(data.items),
        list(data.items),
        scorers,
        histories,
        weights,
    )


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
    for name, weight in model.weights.items():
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
