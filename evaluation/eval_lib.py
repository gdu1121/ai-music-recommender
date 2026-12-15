"""Shared evaluation library for the music recommender.

Every number that goes into the report should come from here, so all models are
compared on the same users, the same split and the same metrics.

Protocol
--------
- Data: a random sample of Music4All-Onion users and their timestamped listens.
- Candidate set: the N most-listened songs among the sampled users, counted over train-period
  listens only (val/test-period listens never influence the catalog).
- Each user's distinct songs, in order of first listen, are split by time into
  train (70%), validation (10%) and test (20%).
- Stage "val":  models see train,       are scored on val songs  (use for tuning).
- Stage "test": models see train + val, are scored on test songs (report once).
- A song counts as a hit only if it is in the target period; songs already in the
  history are never recommended.

Model interface (what teammates provide)
----------------------------------------
    fit(histories: list[list[int]], n_items: int) -> scorer
    scorer(history: list[int]) -> np.ndarray of shape (n_items,)

`histories` are every user's ordered item ids for the stage (train, or train+val).
Items are integer ids 0..n_items-1; `data.items[i]` is the Onion track id of item i.

Typical use (from a notebook in a subfolder, first: sys.path.insert(0, "..") )
-----------
    python evaluation/eval_lib.py [seed]     # baseline ablation, saves evaluation/results/

    from evaluation import eval_lib as ev
    data = ev.build_dataset(seed=0)
    fits = {"CF": ev.itemknn_fit, "Audio": ev.audio_fit(ev.load_musicnn(data.items)),
            "LSTM": ev.transition_fit}
    table, per_user = ev.run_ablation(fits, data)
"""

from __future__ import annotations

import itertools
import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from scipy import stats

Scorer = Callable[[list[int]], np.ndarray]
Fit = Callable[[list[list[int]], int], Scorer]

# --------------------------------------------------------------------------- paths

def _find_root() -> Path:
    here = Path(__file__).resolve().parent
    for p in [Path.cwd(), *Path.cwd().parents, here, *here.parents]:
        if (p / "datasets").exists():
            return p
    return here.parent


ROOT = _find_root()
ONION = ROOT / "datasets" / "music4all-onion"
M4A = ROOT / "datasets" / "music4all"
CACHE = ROOT / "datasets" / "cache"
RESULTS = ROOT / "evaluation" / "results"
CNN_DIR = ROOT / "cnn"

DEFAULT_KS = (5, 10, 20)

# The one place the shared user-split data is configured. The evaluation notebooks, hybrid_model,
# personalize.py and the demos all build their data through `shared_dataset()`, so they always
# train and score on the same users and songs. Change a value here, not in a caller.
SHARED_DATA = dict(
    n_users=4000,          # random sample of Music4All-Onion users
    n_items=3000,          # candidate songs: most-listened among train users
    min_unique=30,         # users need at least this many distinct songs
    max_unique=100,        # ...and only their last this-many are used
    user_frac=(0.7, 0.1),  # train / val shares of users; the rest are test users
    query_frac=0.8,        # scored users: first 80% of songs = history, last 20% = targets
)
MAIN_METRIC = "NDCG@10"


# --------------------------------------------------------------------------- data

def load_listens(seed: int = 0, n_users: int = 4000) -> pd.DataFrame:
    """Listening events for a random sample of Onion users (cached after first run).

    The first run scans the 11 GB timestamp file and takes several minutes.
    """
    CACHE.mkdir(parents=True, exist_ok=True)
    cache_file = CACHE / f"listens_seed{seed}_{n_users}.pkl"
    if cache_file.exists():
        return pd.read_pickle(cache_file)

    wanted = set(np.random.default_rng(seed).choice(125_000, n_users, replace=False))
    parts = []
    for chunk in pd.read_csv(
        ONION / "userid_trackid_timestamp.tsv", sep="\t", chunksize=5_000_000,
        dtype={"user_id": "int32", "track_id": "string"},
    ):
        parts.append(chunk[chunk["user_id"].isin(wanted)])
    listens = pd.concat(parts, ignore_index=True)
    listens["timestamp"] = pd.to_datetime(listens["timestamp"])
    listens.to_pickle(cache_file)
    return listens


@dataclass
class Dataset:
    """A frozen split. Index i in train/val/test is the same user everywhere."""

    items: list[str]              # item id -> Onion track id
    users: list[int]              # row -> Onion user id
    train: list[list[int]]
    val: list[list[int]]
    test: list[list[int]]
    config: dict = field(default_factory=dict)

    @property
    def n_items(self) -> int:
        return len(self.items)

    def stage(self, name: str) -> tuple[list[list[int]], list[set[int]]]:
        """(histories, targets) for 'val' or 'test'."""
        if name == "val":
            return self.train, [set(v) for v in self.val]
        if name == "test":
            return [t + v for t, v in zip(self.train, self.val)], [set(t) for t in self.test]
        raise ValueError(f"stage must be 'val' or 'test', got {name!r}")

    def fit_stage(self, name: str) -> list[list[int]]:
        """Histories the models are *fitted* on. Same users as stage() here; see UserSplitDataset."""
        return self.stage(name)[0]


@dataclass
class UserSplitDataset(Dataset):
    """A split by user: models are fitted on some users and scored on other, unseen users.

    - stage "val":  fit on train users' full histories;           score val users.
    - stage "test": fit on train + val users' full histories;     score test users.
    A scored user's history is the first `query_frac` of their songs (what the model is allowed to
    see about them); the targets are the rest. Rows differ between stages (val users vs test users).
    `train`/`val`/`test` of the base class are unused (empty).
    """

    fit_hist: dict = field(default_factory=dict)    # stage -> histories used to fit
    eval_hist: dict = field(default_factory=dict)   # stage -> scored users' histories
    eval_tgt: dict = field(default_factory=dict)    # stage -> scored users' target sets
    eval_users: dict = field(default_factory=dict)  # stage -> Onion user ids of the scored rows

    def stage(self, name: str):
        if name not in ("val", "test"):
            raise ValueError(f"stage must be 'val' or 'test', got {name!r}")
        return self.eval_hist[name], self.eval_tgt[name]

    def fit_stage(self, name: str) -> list[list[int]]:
        return self.fit_hist[name]


def build_dataset(
    seed: int = 0,
    n_users: int = 4000,
    n_items: int = 3000,
    min_unique: int = 30,
    max_unique: int = 100,
    frac: tuple[float, float] = (0.7, 0.1),
    item_filter: list[str] | None = None,
    name: str | None = None,
    use_cache: bool = True,
) -> Dataset:
    """Sample users, choose the candidate songs and split each user by time.

    item_filter: optional list of track ids to restrict candidates to (e.g. songs that
    have CNN embeddings). Give such a split its own `name` so the cache doesn't clash.
    """
    config = dict(seed=seed, n_users=n_users, n_items=n_items, min_unique=min_unique,
                  max_unique=max_unique, frac=frac, filtered=item_filter is not None,
                  catalog="train-period")
    name = name or f"split_seed{seed}_{n_users}u_{n_items}i"
    cache_file = CACHE / f"{name}.pkl"
    if use_cache and cache_file.exists():
        data = load_dataset(cache_file)
        if data.config == config:
            return data

    listens = load_listens(seed, n_users).sort_values(["user_id", "timestamp"])
    first = listens.drop_duplicates(["user_id", "track_id"])
    if item_filter is not None:
        first = first[first["track_id"].isin(set(item_filter))]

    # Pass 1: fix each user's time windows. A provisional catalog (most-listened songs overall)
    # gives every user's last `max_unique` distinct songs, split frac[0] / frac[1] / rest by time.
    # Only the three timestamps are kept; the provisional catalog is then thrown away.
    provisional = set(first["track_id"].value_counts().head(n_items).index)
    windows: dict[int, tuple] = {}
    for user, g in first[first["track_id"].isin(provisional)].groupby("user_id", sort=True):
        ts = g["timestamp"].to_numpy()[-max_unique:]
        if len(ts) < min_unique:
            continue
        a, b = int(len(ts) * frac[0]), int(len(ts) * (frac[0] + frac[1]))
        windows[int(user)] = (ts[0], ts[a], ts[b])

    # Pass 2: choose the real catalog from TRAIN-PERIOD listens only (val/test-period listens
    # never influence which songs are candidates), then cut each user's songs by the fixed windows.
    w = first[first["user_id"].isin(windows)].copy()
    w["c0"], w["c1"], w["c2"] = (w["user_id"].map(lambda u, i=i: windows[u][i]) for i in range(3))
    w = w[w["timestamp"] >= w["c0"]]
    items = w[w["timestamp"] < w["c1"]]["track_id"].value_counts().head(n_items).index.tolist()
    index = {t: i for i, t in enumerate(items)}
    w = w[w["track_id"].isin(index)]
    w["item"] = w["track_id"].map(index).astype(int)

    users, train, val, test = [], [], [], []
    for user, g in w.groupby("user_id", sort=True):
        ts, it = g["timestamp"].to_numpy(), g["item"].to_numpy()
        c1, c2 = windows[int(user)][1:]
        tr, va, te = it[ts < c1].tolist(), it[(ts >= c1) & (ts < c2)].tolist(), it[ts >= c2].tolist()
        if len(it) < min_unique or not va or not te:
            continue
        users.append(int(user)); train.append(tr); val.append(va); test.append(te)

    data = Dataset(items, users, train, val, test, config)
    save_dataset(data, cache_file)
    return data


def build_user_split_dataset(
    seed: int = 0,
    n_users: int = SHARED_DATA["n_users"],
    n_items: int = SHARED_DATA["n_items"],
    min_unique: int = SHARED_DATA["min_unique"],
    max_unique: int = SHARED_DATA["max_unique"],
    user_frac: tuple[float, float] = SHARED_DATA["user_frac"],
    query_frac: float = SHARED_DATA["query_frac"],
) -> UserSplitDataset:
    """Like build_dataset, but the 70/10/20 split is over *users*, not over each user's timeline.

    Sampled users are shuffled into train / val / test groups (user_frac = train, val shares).
    The candidate catalog is chosen from the train users only. Models are fitted on whole
    histories of the fitting users and scored on users they have never seen: each scored user
    supplies their first `query_frac` songs as the history and the remaining songs are the targets.
    """
    listens = load_listens(seed, n_users).sort_values(["user_id", "timestamp"])
    first = listens.drop_duplicates(["user_id", "track_id"])

    ids = np.array(sorted(first["user_id"].unique()))
    ids = np.random.default_rng(seed).permutation(ids)
    a, b = int(len(ids) * user_frac[0]), int(len(ids) * (user_frac[0] + user_frac[1]))
    group = {int(u): g for g, chunk in zip(("train", "val", "test"), (ids[:a], ids[a:b], ids[b:]))
             for u in chunk}

    train_first = first[first["user_id"].map(group) == "train"]
    items = train_first["track_id"].value_counts().head(n_items).index.tolist()
    index = {t: i for i, t in enumerate(items)}
    first = first[first["track_id"].isin(index)].copy()
    first["item"] = first["track_id"].map(index).astype(int)

    seqs: dict[str, list[tuple[int, list[int]]]] = {"train": [], "val": [], "test": []}
    for user, seq in first.groupby("user_id", sort=True)["item"]:
        seq = seq.tolist()[-max_unique:]
        if len(seq) >= min_unique:
            seqs[group[int(user)]].append((int(user), seq))

    def scored(g: str):
        cut = [(u, s[:int(len(s) * query_frac)], s[int(len(s) * query_frac):]) for u, s in seqs[g]]
        return [u for u, _, _ in cut], [h for _, h, _ in cut], [set(t) for _, _, t in cut]

    full = {g: [s for _, s in seqs[g]] for g in seqs}
    (u_val, h_val, t_val), (u_test, h_test, t_test) = scored("val"), scored("test")
    config = dict(seed=seed, n_users=n_users, n_items=n_items, min_unique=min_unique,
                  max_unique=max_unique, user_frac=user_frac, query_frac=query_frac, split="user")
    return UserSplitDataset(
        items=items, users=[u for g in seqs for u, _ in seqs[g]], train=[], val=[], test=[],
        config=config,
        fit_hist={"val": full["train"], "test": full["train"] + full["val"]},
        eval_hist={"val": h_val, "test": h_test},
        eval_tgt={"val": t_val, "test": t_test},
        eval_users={"val": u_val, "test": u_test},
    )


def shared_dataset(seed: int = 0, **overrides) -> UserSplitDataset:
    """The project's standard dataset: `build_user_split_dataset` with the SHARED_DATA settings.

    Every model, notebook and demo should get its data from here. `overrides` replace individual
    SHARED_DATA keys (e.g. n_users=500 for a quick smoke test).
    """
    unknown = set(overrides) - set(SHARED_DATA)
    if unknown:
        raise TypeError(f"unknown dataset settings: {sorted(unknown)}; valid: {sorted(SHARED_DATA)}")
    return build_user_split_dataset(seed=seed, **{**SHARED_DATA, **overrides})


def save_dataset(data: Dataset, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(data.__dict__, f)


def load_dataset(path: Path) -> Dataset:
    with open(path, "rb") as f:
        return Dataset(**pickle.load(f))


def load_musicnn(items: list[str]) -> np.ndarray:
    """Standardised musicnn embeddings, one row per item."""
    emb = pd.read_csv(ONION / "id_musicnn.tsv", sep="\t", index_col="id").reindex(items)
    if emb.isna().any().any():
        raise ValueError(f"{int(emb.isna().any(axis=1).sum())} items have no musicnn embedding")
    x = emb.to_numpy(dtype=np.float32)
    return (x - x.mean(axis=0)) / (x.std(axis=0) + 1e-8)


CNN_VERSION = "v1"   # which CNN embeddings load_cnn uses by default: "v1" or "v2" (see cnn/train_cnn_v2.py)


def load_cnn(items: list[str], version: str | None = None) -> np.ndarray:
    """Standardised embeddings from the team's audio CNN, one row per item.

    v1: cnn/full_catalog_embeddings.npy, which covers every Music4All song (CNN trained on ~1,600
        songs from 8 genres, cnn/cnn_model.ipynb).
    v2: cnn/v2/catalog_embeddings.npy, only the evaluation catalogs of seeds 0-2 (CNN trained on
        ~4,800 songs from 40 genres, cnn/train_cnn_v2.py).
    `version` defaults to the module-level CNN_VERSION.
    """
    version = version or CNN_VERSION
    folder, emb_name, ids_name = {
        "v1": (CNN_DIR, "full_catalog_embeddings.npy", "full_catalog_embedding_ids.npy"),
        "v2": (CNN_DIR / "v2", "catalog_embeddings.npy", "catalog_embedding_ids.npy"),
    }[version]
    emb_file, ids_file = folder / emb_name, folder / ids_name
    for f in (emb_file, ids_file):
        if not f.exists():
            raise FileNotFoundError(f"{f} not found; generate it with "
                                    + ("cnn/cnn_model.ipynb" if version == "v1" else "cnn/train_cnn_v2.py"))
    ids = np.load(ids_file, allow_pickle=True).tolist()
    pos = {t: i for i, t in enumerate(ids)}
    missing = [t for t in items if t not in pos]
    if missing:
        raise ValueError(f"{len(missing)} items have no CNN {version} embedding (e.g. {missing[0]})")
    x = np.load(emb_file, mmap_mode="r")[[pos[t] for t in items]].astype(np.float32)
    return (x - x.mean(axis=0)) / (x.std(axis=0) + 1e-8)


def load_names(items: list[str]) -> list[str]:
    """'Artist - Song' for each item, or the track id if Music4All isn't available."""
    try:
        info = pd.read_csv(M4A / "id_information.csv", sep="\t", index_col="id").reindex(items)
        return (info["artist"] + " - " + info["song"]).fillna("?").tolist()
    except FileNotFoundError:
        return list(items)


# --------------------------------------------------------------------------- baseline models

def _interaction_matrix(histories: list[list[int]], n_items: int) -> np.ndarray:
    X = np.zeros((len(histories), n_items), dtype=np.float32)
    for u, h in enumerate(histories):
        X[u, h] = 1
    return X


def random_fit(histories: list[list[int]], n_items: int, seed: int = 0) -> Scorer:
    rng = np.random.default_rng(seed)
    return lambda history: rng.random(n_items)


def popularity_fit(histories: list[list[int]], n_items: int) -> Scorer:
    counts = _interaction_matrix(histories, n_items).sum(axis=0)
    return lambda history: counts


def itemknn_fit(histories: list[list[int]], n_items: int) -> Scorer:
    """Item-item collaborative filtering with cosine similarity."""
    X = _interaction_matrix(histories, n_items)
    norms = np.linalg.norm(X, axis=0) + 1e-9
    sim = (X.T @ X) / np.outer(norms, norms)
    np.fill_diagonal(sim, 0)
    return lambda history: sim[history].sum(axis=0)


def ease_fit(histories: list[list[int]], n_items: int, lam: float = 500.0) -> Scorer:
    """EASE (Steck, WWW 2019): closed-form item-item linear autoencoder."""
    X = _interaction_matrix(histories, n_items).astype(np.float64)
    G = X.T @ X
    G[np.diag_indices(n_items)] += lam
    P = np.linalg.inv(G)
    B = -P / np.diag(P)
    B[np.diag_indices(n_items)] = 0
    B = B.astype(np.float32)
    return lambda history: B[history].sum(axis=0)


def audio_fit(item_emb: np.ndarray) -> Fit:
    """Content-based: cosine similarity to the mean embedding of the history."""
    E = item_emb / (np.linalg.norm(item_emb, axis=1, keepdims=True) + 1e-9)

    def fit(histories: list[list[int]], n_items: int) -> Scorer:
        def score(history):
            profile = E[history].mean(axis=0)
            return E @ (profile / (np.linalg.norm(profile) + 1e-9))
        return score
    return fit


def transition_fit(histories: list[list[int]], n_items: int,
                   decay: float = 0.5, window: int = 3) -> Scorer:
    """Stand-in for the LSTM: next-song transition counts from the last few songs."""
    T = np.zeros((n_items, n_items), dtype=np.float32)
    for h in histories:
        for a, b in zip(h, h[1:]):
            T[a, b] += 1

    def score(history):
        out = np.zeros(n_items, dtype=np.float32)
        for lag, item in enumerate(reversed(history[-window:])):
            out += (decay ** lag) * T[item]
        return out
    return score


def standard_components(data: Dataset, with_cnn: bool = True) -> tuple[dict[str, Fit], np.ndarray]:
    """The component models every experiment uses, so notebooks stay in sync.

    CF = item-item CF, Audio = musicnn similarity, LSTM = transition counts (a cheap stand-in for
    the real LSTM, see team_components), CNN = the team's CNN embeddings. Returns (fits, musicnn embeddings); the embeddings
    are what `item_emb=` expects for the diversity metric.
    """
    musicnn = load_musicnn(data.items)
    fits: dict[str, Fit] = {"CF": itemknn_fit, "Audio": audio_fit(musicnn), "LSTM": transition_fit}
    if with_cnn:
        fits["CNN"] = audio_fit(load_cnn(data.items))
    return fits, musicnn


def team_components(data: Dataset, seed: int = 0, with_cnn: bool = True, cf: str = "user_knn"):
    """standard_components with CF and LSTM replaced by the team's real models.

    CF = collaborative_filtering/cf_model.py (user-KNN), LSTM = sequential/lstm_model.py (seeded).
    The LSTM's song-embedding layer is initialised from the CNN audio vectors (still trained), as
    in hybrid_model.py; with `with_cnn=False` it starts from random embeddings instead.
    TensorFlow is imported lazily, so the stand-ins keep working without it.
    `cf` swaps the CF component: "user_knn" (team model), "item_knn" or "ease" (this library's).
    """
    import sys
    sys.path.insert(0, str(ROOT))
    from collaborative_filtering.cf_model import cf_fit
    from sequential.lstm_model import lstm_fit
    fits, emb = standard_components(data, with_cnn)
    fits["CF"] = {"user_knn": cf_fit, "item_knn": itemknn_fit, "ease": ease_fit}[cf]
    fits["LSTM"] = with_params(lstm_fit, seed=seed,
                               item_embeddings=load_cnn(data.items) if with_cnn else None)
    return fits, emb


def with_params(fit: Callable, **params) -> Fit:
    """Bind hyperparameters, e.g. with_params(ease_fit, lam=200)."""
    return lambda histories, n_items: fit(histories, n_items, **params)


def cache_fits(fits: dict[str, Fit]) -> dict[str, Fit]:
    """Memoise each component's fit per set of fitting histories.

    The ablation and the later slicing both need the same fitted models; with this the (slow) LSTM
    is trained once per stage instead of once per call. Valid because `data.fit_stage()` returns
    the same list object every time.
    """
    def wrap(f: Fit) -> Fit:
        memo: dict[int, tuple] = {}

        def cached(histories, n_items):
            key = id(histories)
            if key not in memo:
                memo[key] = (histories, f(histories, n_items))   # keep histories alive so the id stays valid
            return memo[key][1]
        return cached
    return {name: wrap(f) for name, f in fits.items()}


NORM = "minmax"   # how component scores are put on a common scale before mixing: "minmax" or "rank"


def _minmax_rows(S: np.ndarray) -> np.ndarray:
    lo = S.min(axis=1, keepdims=True)
    rng = S.max(axis=1, keepdims=True) - lo
    return np.divide(S - lo, rng, out=np.zeros_like(S), where=rng > 0)


def _rank_rows(S: np.ndarray) -> np.ndarray:
    """Per-user percentile rank in [0, 1] (ties share the average rank).

    Tried because softmax scores (LSTM) are very peaked under min-max; on seed 0 it gave the same
    hybrid as min-max (weights collapse to the LSTM), so min-max stays the default.
    """
    from scipy.stats import rankdata
    R = rankdata(S, axis=1, method="average").astype(np.float32)
    return (R - 1) / max(S.shape[1] - 1, 1)


def normalize_rows(S: np.ndarray, norm: str | None = None) -> np.ndarray:
    return _rank_rows(S) if (norm or NORM) == "rank" else _minmax_rows(S)


def hybrid_fit(fits: dict[str, Fit], weights: dict[str, float]) -> Fit:
    """Weighted sum of per-user normalised component scores (see NORM)."""
    def fit(histories, n_items):
        scorers = {k: fits[k](histories, n_items) for k in weights}

        def score(history):
            return sum(w * normalize_rows(np.asarray(scorers[k](history), np.float32)[None])[0]
                       for k, w in weights.items())
        return score
    return fit


# --------------------------------------------------------------------------- scoring + metrics

def score_matrix(scorer: Scorer, histories: list[list[int]], n_items: int) -> np.ndarray:
    """Scores for every user, shape (n_users, n_items)."""
    S = np.empty((len(histories), n_items), dtype=np.float32)
    for u, h in enumerate(histories):
        S[u] = scorer(h)
    return S


def top_k(S: np.ndarray, histories: list[list[int]], k: int) -> np.ndarray:
    """Top-k items per user, excluding the user's history. Shape (n_users, k)."""
    S = S.astype(np.float32, copy=True)
    for u, h in enumerate(histories):
        S[u, h] = -np.inf
    part = np.argpartition(-S, k, axis=1)[:, :k]
    order = np.argsort(-np.take_along_axis(S, part, axis=1), axis=1)
    return np.take_along_axis(part, order, axis=1)


def _discounts(k: int) -> np.ndarray:
    return 1 / np.log2(np.arange(2, k + 2))


def ranking_metrics(recs: np.ndarray, targets: list[set[int]],
                    ks=DEFAULT_KS) -> pd.DataFrame:
    """Per-user P@K, R@K, NDCG@K, Hit@K, MRR@K for each K."""
    kmax = max(ks)
    hits = np.array([[r in t for r in row[:kmax]] for row, t in zip(recs, targets)], dtype=float)
    n_rel = np.array([len(t) for t in targets], dtype=float)
    disc = _discounts(kmax)
    first_hit = np.where(hits.any(axis=1), hits.argmax(axis=1), kmax)

    out = {}
    for k in ks:
        h = hits[:, :k]
        n_hit = h.sum(axis=1)
        ideal = np.array([disc[: int(min(n, k))].sum() for n in n_rel])
        out[f"P@{k}"] = n_hit / k
        out[f"R@{k}"] = n_hit / n_rel
        out[f"NDCG@{k}"] = (h * disc[:k]).sum(axis=1) / ideal
        out[f"Hit@{k}"] = (n_hit > 0).astype(float)
        out[f"MRR@{k}"] = np.where(first_hit < k, 1 / (first_hit + 1), 0.0)
    return pd.DataFrame(out)


def beyond_accuracy(recs: np.ndarray, histories: list[list[int]], n_items: int,
                    item_emb: np.ndarray | None = None) -> dict[str, float]:
    """Catalog coverage, popularity bias and (if embeddings given) intra-list diversity.

    coverage:  share of the catalog recommended to at least one user
    avg_pop:   mean share of (history) users who know each recommended song
    diversity: mean pairwise (1 - cosine) within a list; 0-2 since embeddings are centred
    """
    pop = _interaction_matrix(histories, n_items).mean(axis=0)   # share of users who know each song
    out = {
        "coverage": len(np.unique(recs)) / n_items,
        "avg_pop": float(pop[recs].mean()),
    }
    if item_emb is not None:
        E = item_emb / (np.linalg.norm(item_emb, axis=1, keepdims=True) + 1e-9)
        R = E[recs]                                   # (users, k, d)
        sim = np.einsum("ukd,ujd->ukj", R, R)
        k = recs.shape[1]
        out["diversity"] = float((1 - (sim.sum(axis=(1, 2)) - k) / (k * (k - 1))).mean())
    return out


@dataclass
class EvalResult:
    per_user: pd.DataFrame       # one row per user, ranking metrics
    summary: pd.Series           # means of per_user + beyond-accuracy metrics (at K=10)
    recs: np.ndarray


def evaluate_scores(S: np.ndarray, histories, targets, ks=DEFAULT_KS,
                    item_emb: np.ndarray | None = None) -> EvalResult:
    recs = top_k(S, histories, max(ks))
    per_user = ranking_metrics(recs, targets, ks)
    k_ba = 10 if 10 in ks else max(ks)
    summary = pd.concat([per_user.mean(),
                         pd.Series(beyond_accuracy(recs[:, :k_ba], histories, S.shape[1], item_emb))])
    return EvalResult(per_user, summary, recs)


def evaluate(fit: Fit, data: Dataset, stage: str = "val", ks=DEFAULT_KS,
             item_emb: np.ndarray | None = None) -> EvalResult:
    """Fit a model on the stage's histories and score it against the stage's targets."""
    histories, targets = data.stage(stage)
    S = score_matrix(fit(data.fit_stage(stage), data.n_items), histories, data.n_items)
    return evaluate_scores(S, histories, targets, ks, item_emb)


def compare_models(fits: dict[str, Fit], data: Dataset, stage: str = "val",
                   ks=DEFAULT_KS, item_emb=None) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Evaluate several models. Returns (summary table, per-user metrics by model)."""
    results = {name: evaluate(f, data, stage, ks, item_emb) for name, f in fits.items()}
    table = pd.DataFrame({n: r.summary for n, r in results.items()}).T
    return table, {n: r.per_user for n, r in results.items()}


# --------------------------------------------------------------------------- hybrid tuning + ablation

def simplex_grid(n: int, step: float = 0.1) -> list[tuple[float, ...]]:
    """All weight vectors with n non-negative entries that sum to 1, on a grid."""
    m = round(1 / step)
    return [tuple(c / m for c in combo)
            for combo in itertools.product(range(m + 1), repeat=n) if sum(combo) == m]


def component_matrices(fits: dict[str, Fit], data: Dataset, stage: str) -> dict[str, np.ndarray]:
    """Per-user normalised (see NORM) score matrices for each component (computed once)."""
    histories, _ = data.stage(stage)
    fit_hist = data.fit_stage(stage)
    return {k: normalize_rows(score_matrix(f(fit_hist, data.n_items), histories, data.n_items))
            for k, f in fits.items()}


def tune_weights(mats: dict[str, np.ndarray], data: Dataset, step: float = 0.1,
                 metric: str = MAIN_METRIC) -> tuple[dict[str, float], pd.DataFrame]:
    """Grid-search hybrid weights on **validation** matrices from component_matrices(..., 'val')."""
    histories, targets = data.stage("val")
    names = list(mats)
    k = int(metric.split("@")[1])
    rows = []
    for w in simplex_grid(len(names), step):
        S = sum(wi * mats[n] for wi, n in zip(w, names) if wi > 0)
        score = ranking_metrics(top_k(S, histories, k), targets, (k,))[metric].mean()
        rows.append({**dict(zip(names, w)), metric: score})
    grid = pd.DataFrame(rows).sort_values(metric, ascending=False, ignore_index=True)
    best = {n: float(grid.loc[0, n]) for n in names}
    return best, grid


def run_ablation(fits: dict[str, Fit], data: Dataset, step: float = 0.1,
                 ks=DEFAULT_KS, item_emb=None, baselines: dict[str, Fit] | None = None,
                 ) -> tuple[pd.DataFrame, dict[str, pd.DataFrame], dict[str, dict]]:
    """Ablation on the test stage. Every subset's weights are tuned on validation.

    Rows: optional baselines, then every non-empty subset of the components, named by its
    members ("CF only", "CF + LSTM", "CF + Audio + LSTM", ...). Comparing the full set against
    the subset without a component shows what that component adds.
    Returns (summary table, per-user metrics by row, tuned weights by row).
    """
    names = list(fits)
    val_mats = component_matrices(fits, data, "val")
    test_mats = component_matrices(fits, data, "test")
    histories, targets = data.stage("test")

    # Every non-empty subset of components, named by its members (e.g. "CF + LSTM"),
    # smallest first. Singles are the "X only" models; the full set is the full model.
    subsets: dict[str, tuple[str, ...]] = {}
    for size in range(1, len(names) + 1):
        for subset in itertools.combinations(names, size):
            subsets[f"{subset[0]} only" if size == 1 else " + ".join(subset)] = subset

    table, per_user, weights = {}, {}, {}
    for name, f in (baselines or {}).items():
        r = evaluate(f, data, "test", ks, item_emb)
        table[name], per_user[name] = r.summary, r.per_user

    for label, subset in subsets.items():
        w, _ = tune_weights({n: val_mats[n] for n in subset}, data, step)
        S = sum(w[n] * test_mats[n] for n in subset if w[n] > 0)
        r = evaluate_scores(S, histories, targets, ks, item_emb)
        table[label], per_user[label], weights[label] = r.summary, r.per_user, w

    return pd.DataFrame(table).T, per_user, weights


# --------------------------------------------------------------------------- slice analysis

def model_scores(fits: dict[str, Fit], data: Dataset, weights: dict[str, dict],
                 baselines: dict[str, Fit] | None = None, stage: str = "test") -> dict[str, np.ndarray]:
    """Score matrices for every row of an ablation, so results can be sliced afterwards.

    `weights` is the third value returned by run_ablation (tuned on validation).
    """
    histories, _ = data.stage(stage)
    mats = component_matrices(fits, data, stage)
    out = {name: score_matrix(f(data.fit_stage(stage), data.n_items), histories, data.n_items)
           for name, f in (baselines or {}).items()}
    for label, w in weights.items():
        out[label] = sum(w[n] * mats[n] for n in w if w[n] > 0)
    return out


def popularity_buckets(histories: list[list[int]], n_items: int,
                       names=("head", "torso", "tail")) -> np.ndarray:
    """Bucket id per item by popularity: equal-sized groups ranked by how many users know the song."""
    counts = _interaction_matrix(histories, n_items).sum(axis=0)
    rank = np.argsort(np.argsort(-counts, kind="stable"), kind="stable")   # 0 = most popular
    return np.minimum(rank * len(names) // n_items, len(names) - 1)


def slice_by_item_popularity(scores: dict[str, np.ndarray], data: Dataset, stage: str = "test",
                             k: int = 10, names=("head", "torso", "tail")) -> pd.DataFrame:
    """Accuracy per song-popularity bucket.

    For each bucket the relevant set is only the user's target songs in that bucket (users with
    none are skipped), while the ranking is still over all songs. Also gives the share of each
    model's recommendations that fall in the bucket.
    """
    histories, targets = data.stage(stage)
    # Popularity comes from the histories the models were fitted on (for a user split, the fitting
    # users, not the few scored users); for the time split these are the same histories.
    bucket = popularity_buckets(data.fit_stage(stage), data.n_items, names)
    rows = []
    for model, S in scores.items():
        recs = top_k(S, histories, k)
        for b, name in enumerate(names):
            sub = [{i for i in t if bucket[i] == b} for t in targets]
            keep = np.array([len(t) > 0 for t in sub])
            m = ranking_metrics(recs[keep], [t for t in sub if t], (k,)).mean()
            rows.append({"model": model, "bucket": name, "users": int(keep.sum()),
                         f"R@{k}": m[f"R@{k}"], f"NDCG@{k}": m[f"NDCG@{k}"],
                         "rec_share": float((bucket[recs] == b).mean())})
    return pd.DataFrame(rows)


def slice_by_history_length(per_user: dict[str, pd.DataFrame], data: Dataset, stage: str = "test",
                            metric: str = MAIN_METRIC, names=("short", "medium", "long")) -> pd.DataFrame:
    """Mean metric per user-history-length bucket (equal-sized groups). Rows: model."""
    histories, _ = data.stage(stage)
    lengths = pd.Series([len(h) for h in histories])
    group = pd.qcut(lengths.rank(method="first"), len(names), labels=list(names))
    out = pd.DataFrame({m: df[metric].groupby(group, observed=True).mean() for m, df in per_user.items()}).T
    out.columns.name = f"history length ({metric})"
    return out[list(names)]


def item_primary_genres(items: list[str]) -> list[str]:
    """First listed genre of each song ("(none)" if it has no genre)."""
    g = pd.read_csv(M4A / "id_genres.csv", sep="\t", index_col="id").reindex(items)["genres"].fillna("")
    return [v.split(",")[0].strip().casefold() or "(none)" for v in g]


def user_genre_groups(data: Dataset, stage: str = "test", top: int = 5) -> pd.DataFrame:
    """Per scored user: dominant genre of their history and how many genres they listen to.

    - `genre`: the most common primary genre in the user's history, kept for the `top` genres with
      the most users and merged into "other" otherwise (ties: alphabetical).
    - `breadth`: share of the history's songs *not* in that dominant genre (0 = one-genre listener).
    - `breadth_group`: breadth in equal-sized thirds (narrow / medium / broad).
    """
    genre_of = np.array(item_primary_genres(data.items))
    histories, _ = data.stage(stage)
    dominant, breadth = [], []
    for h in histories:
        counts = pd.Series(genre_of[h]).value_counts()
        counts = counts.sort_index(kind="stable").sort_values(ascending=False, kind="stable")
        dominant.append(counts.index[0])
        breadth.append(1 - counts.iloc[0] / len(h))
    out = pd.DataFrame({"genre": dominant, "breadth": breadth})
    keep = out["genre"].value_counts().head(top).index
    out["genre"] = out["genre"].where(out["genre"].isin(keep), "other")
    out["breadth_group"] = pd.qcut(out["breadth"].rank(method="first"), 3,
                                   labels=["narrow", "medium", "broad"])
    return out


def slice_by_user_group(per_user: dict[str, pd.DataFrame], groups: pd.Series,
                        metric: str = MAIN_METRIC) -> pd.DataFrame:
    """Mean metric per user group. Rows: model; columns: group (the last row 'users' counts them)."""
    table = pd.DataFrame({m: df[metric].groupby(groups.to_numpy(), observed=True).mean()
                          for m, df in per_user.items()}).T
    table.loc["users"] = groups.value_counts().reindex(table.columns).to_numpy()
    return table


# --------------------------------------------------------------------------- cold start

def cold_start_items(n_items: int, frac: float = 0.2, seed: int = 0) -> np.ndarray:
    """Boolean mask of the catalog songs treated as brand new (a random `frac` of them)."""
    mask = np.zeros(n_items, dtype=bool)
    mask[np.random.default_rng(seed).choice(n_items, int(n_items * frac), replace=False)] = True
    return mask


def evaluate_cold_start(fits: dict[str, Fit], data: Dataset, stage: str = "test", frac: float = 0.2,
                        seed: int = 0, ks=DEFAULT_KS) -> tuple[pd.DataFrame, dict[str, pd.DataFrame], dict]:
    """Can a model rank songs it has never seen any listens for?

    A random `frac` of the catalog is the cold set. Cold songs are removed from every fitting and
    scored history, so behaviour models (CF, LSTM, popularity) have no data on them, and a model can
    only reach them through content (audio). Candidates are the cold songs only, and a scored user's
    targets are their target songs that are cold (users with none are skipped). Ties are broken at
    random, so a model with no information scores at chance rather than by catalog order (item ids
    are sorted by popularity, which would otherwise leak popularity into the ranking).

    Returns (summary table, per-user metrics by model, info dict).
    """
    n = data.n_items
    cold = cold_start_items(n, frac, seed)
    warm_only = lambda h: [i for i in h if not cold[i]]
    fit_hist = [h for h in map(warm_only, data.fit_stage(stage)) if h]
    histories, targets = data.stage(stage)
    keep = [u for u, (h, t) in enumerate(zip(histories, targets))
            if warm_only(h) and any(cold[i] for i in t)]
    hist = [warm_only(histories[u]) for u in keep]
    tgt = [{i for i in targets[u] if cold[i]} for u in keep]

    perm = np.random.default_rng(seed + 1).permutation(n)       # shuffled columns -> random tie-breaks
    kmax = max(ks)
    table, per_user = {}, {}
    for name, fit in fits.items():
        S = score_matrix(fit(fit_hist, n), hist, n)
        S[:, ~cold] = -np.inf
        order = np.argsort(-S[:, perm], axis=1, kind="stable")[:, :kmax]
        recs = perm[order]
        per_user[name] = ranking_metrics(recs, tgt, ks)
        table[name] = per_user[name].mean()
    info = {"n_cold": int(cold.sum()), "n_users": len(keep),
            "chance_hit@10": float(1 - np.mean([(1 - min(len(t), n) / cold.sum()) ** 10 for t in tgt]))}
    return pd.DataFrame(table).T, per_user, info


# --------------------------------------------------------------------------- plot styling

# Models that are reference points rather than the team's own work: a random ranking, popularity,
# the EASE library baseline, and musicnn (a third-party pretrained audio embedding).
# Every other row (CF, LSTM, CNN and their blends) is "ours".
BASELINES = frozenset({"Random", "Popularity", "EASE", "Audio only", "Audio", "Audio (musicnn)"})


def is_baseline(name: str) -> bool:
    return name in BASELINES


def style_model_labels(ax, axis: str = "y") -> None:
    """Draw our models' tick labels in bold and baseline models' in italics (axis: 'x' or 'y')."""
    labels = ax.get_yticklabels() if axis == "y" else ax.get_xticklabels()
    for label in labels:
        baseline = is_baseline(label.get_text())
        label.set_fontstyle("italic" if baseline else "normal")
        label.set_fontweight("normal" if baseline else "bold")


def style_legend(legend) -> None:
    """Same bold / italic convention for the entries of a legend."""
    for text in legend.get_texts():
        baseline = is_baseline(text.get_text())
        text.set_fontstyle("italic" if baseline else "normal")
        text.set_fontweight("normal" if baseline else "bold")


def add_model_key(fig, y: float = 0.0) -> None:
    """Footnote explaining the bold / italic convention (put it below the axes)."""
    fig.text(0.5, y, r"$\mathbf{Bold}$ = our models     $\mathit{Italic}$ = baselines "
                     r"(Random, Popularity, EASE, musicnn audio)", ha="center", va="bottom", fontsize=9)


# --------------------------------------------------------------------------- significance

def paired_test(a: pd.DataFrame, b: pd.DataFrame, metric: str = MAIN_METRIC,
                n_boot: int = 10_000, seed: int = 0) -> dict[str, float]:
    """Is model A better than model B on the same users? (A minus B)

    Returns mean difference, 95% paired-bootstrap CI and Wilcoxon signed-rank p-value.
    """
    d = (a[metric] - b[metric]).to_numpy()
    rng = np.random.default_rng(seed)
    boots = d[rng.integers(0, len(d), (n_boot, len(d)))].mean(axis=1)
    p = stats.wilcoxon(d).pvalue if np.any(d != 0) else 1.0
    return {"diff": d.mean(), "ci_low": np.percentile(boots, 2.5),
            "ci_high": np.percentile(boots, 97.5), "p_wilcoxon": p}


def significance_table(per_user: dict[str, pd.DataFrame], reference: str,
                       metric: str = MAIN_METRIC) -> pd.DataFrame:
    """Compare `reference` against every other row with paired_test."""
    rows = {name: paired_test(per_user[reference], df, metric)
            for name, df in per_user.items() if name != reference}
    out = pd.DataFrame(rows).T
    out.index.name = f"{reference} vs"
    return out


def aggregate_seeds(tables: list[pd.DataFrame]) -> pd.DataFrame:
    """Mean and std across seeds of the same summary table (columns become metric_mean/_std)."""
    stacked = pd.concat(tables, keys=range(len(tables)))
    g = stacked.groupby(level=1, sort=False)
    return g.mean().add_suffix("_mean").join(g.std().add_suffix("_std"))


# --------------------------------------------------------------------------- CLI

def main(seed: int = 0) -> None:
    data = build_dataset(seed=seed)
    print(f"{len(data.users):,} users | {data.n_items:,} items | "
          f"avg train/val/test {np.mean([len(x) for x in data.train]):.0f}/"
          f"{np.mean([len(x) for x in data.val]):.0f}/{np.mean([len(x) for x in data.test]):.0f}")

    # Replace models HERE (see standard_components)
    fits, emb = standard_components(data)
    baselines = {"Random": random_fit, "Popularity": popularity_fit, "EASE": ease_fit}
    table, per_user, weights = run_ablation(fits, data, item_emb=emb, baselines=baselines)

    cols = ["P@10", "R@10", "NDCG@10", "Hit@10", "MRR@10", "coverage", "avg_pop", "diversity"]
    pd.set_option("display.width", 200)
    print("\nTest results (stand-ins: Audio = musicnn, LSTM = transition counts; CNN = team CNN embeddings)")
    print(table[cols].round(4))
    print("\nTuned weights (full model):", weights[" + ".join(fits)])

    full = " + ".join(fits)
    sig = significance_table(per_user, full)
    print(f"\nPaired tests on NDCG@10 ({full} minus row)")
    print(sig.round(4))

    RESULTS.mkdir(parents=True, exist_ok=True)
    table.to_csv(RESULTS / f"ablation_seed{seed}.csv")
    sig.to_csv(RESULTS / f"significance_seed{seed}.csv")
    print(f"\nSaved to {RESULTS}")


if __name__ == "__main__":
    import sys
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
