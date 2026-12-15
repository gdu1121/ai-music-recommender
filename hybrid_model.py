"""Leakage-aware CF, CNN, LSTM, and feedback-reward music recommendation."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from collaborative_filtering.cf_model import cf_fit
from evaluation import eval_lib as ev


ROOT = Path(__file__).resolve().parent
DEFAULT_HISTORY = ROOT / "datasets" / "music4all" / "listening_history.csv"


def build_dataset_from_events(
    events: pd.DataFrame,
    available_items: set[str],
    n_items: int = 1200,
    min_unique: int = 30,
    min_val_targets: int = 3,
) -> ev.Dataset:
    """Build per-user chronological splits; choose the item vocabulary from train only."""
    required = {"user", "song", "timestamp"}
    missing = required.difference(events.columns)
    if missing:
        raise ValueError(f"events is missing required columns: {sorted(missing)}")
    if n_items < 1 or min_unique < 3 or min_val_targets < 1:
        raise ValueError("n_items, min_unique, and min_val_targets must be positive and valid")

    frame = events.loc[:, ["user", "song", "timestamp"]].dropna().copy()
    frame["user"] = frame["user"].astype(str)
    frame["song"] = frame["song"].astype(str)
    frame["timestamp"] = frame["timestamp"].astype(str)
    frame = frame[frame["song"].isin(available_items)]
    frame = frame.sort_values(["user", "timestamp"], kind="stable")
    frame = frame.drop_duplicates(["user", "song"], keep="first")

    raw_splits: dict[str, tuple[list[str], list[str], list[str]]] = {}
    for user, group in frame.groupby("user", sort=True):
        sequence = group["song"].tolist()
        if len(sequence) < min_unique:
            continue
        train_end = max(1, int(len(sequence) * 0.7))
        val_end = max(train_end + 1, int(len(sequence) * 0.8))
        val_end = min(val_end, len(sequence) - 1)
        raw_splits[user] = (
            sequence[:train_end],
            sequence[train_end:val_end],
            sequence[val_end:],
        )

    if not raw_splits:
        raise ValueError(f"No users have at least {min_unique} unique tracks with CNN embeddings")

    while raw_splits:
        train_counts = Counter(
            item for train, _, _ in raw_splits.values() for item in train
        )
        items = sorted(train_counts, key=lambda item: (-train_counts[item], item))[:n_items]
        item_index = {item: index for index, item in enumerate(items)}

        mapped: dict[str, tuple[list[int], list[int], list[int]]] = {}
        for user, (train, val, test) in raw_splits.items():
            train_ids = [item_index[item] for item in train if item in item_index]
            val_ids = [item_index[item] for item in val if item in item_index]
            test_ids = [item_index[item] for item in test if item in item_index]
            if len(train_ids) >= 2 and len(val_ids) >= min_val_targets and test_ids:
                mapped[user] = (train_ids, val_ids, test_ids)

        if not mapped:
            raise ValueError(
                "No users have enough validation and test targets in the train-selected catalog; "
                "increase n_items or reduce min_val_targets."
            )
        if len(mapped) == len(raw_splits):
            break
        raw_splits = {user: raw_splits[user] for user in mapped}

    users = list(mapped)
    train = [mapped[user][0] for user in users]
    val = [mapped[user][1] for user in users]
    test = [mapped[user][2] for user in users]
    return ev.Dataset(
        items=items,
        users=users,
        train=train,
        val=val,
        test=test,
        config={
            "n_items": len(items),
            "n_users": len(users),
            "min_unique": min_unique,
            "min_val_targets": min_val_targets,
            "split": (0.7, 0.1, 0.2),
            "catalog_source": "training events only",
        },
    )


def load_dataset(
    history_path: str | Path = DEFAULT_HISTORY,
    n_users: int = 800,
    n_items: int = 1200,
    min_unique: int = 30,
    min_val_targets: int = 3,
    seed: int = 42,
    chunk_size: int = 500_000,
) -> ev.Dataset:
    """Load a deterministic user sample without reading the full history into memory."""
    history_path = Path(history_path)
    if not history_path.exists():
        raise FileNotFoundError(f"Listening history not found: {history_path}")
    if n_users < 1:
        raise ValueError("n_users must be positive")

    user_ids: set[str] = set()
    for chunk in pd.read_csv(
        history_path,
        sep="\t",
        usecols=["user"],
        dtype={"user": "string"},
        chunksize=chunk_size,
    ):
        user_ids.update(chunk["user"].dropna().astype(str).unique())
    if not user_ids:
        raise ValueError(f"No users found in listening history: {history_path}")

    choices = sorted(user_ids)
    rng = np.random.default_rng(seed)
    selected = set(rng.choice(choices, size=min(n_users, len(choices)), replace=False).tolist())

    parts = []
    for chunk in pd.read_csv(
        history_path,
        sep="\t",
        usecols=["user", "song", "timestamp"],
        dtype={"user": "string", "song": "string", "timestamp": "string"},
        chunksize=chunk_size,
    ):
        selected_rows = chunk[chunk["user"].isin(selected)]
        if not selected_rows.empty:
            parts.append(selected_rows)
    if not parts:
        raise ValueError(f"No listening events found for the sampled users in {history_path}")

    ids_path = ev.CNN_DIR / "full_catalog_embedding_ids.npy"
    if not ids_path.exists():
        raise FileNotFoundError(f"CNN embedding IDs not found: {ids_path}")
    available_items = set(np.load(ids_path, allow_pickle=False).tolist())
    events = pd.concat(parts, ignore_index=True)
    data = build_dataset_from_events(
        events,
        available_items,
        n_items=n_items,
        min_unique=min_unique,
        min_val_targets=min_val_targets,
    )
    data.config.update({"seed": seed, "history_path": str(history_path)})
    return data


def load_user_split_dataset(seed: int = 0, **overrides) -> ev.UserSplitDataset:
    """The shared training/eval data (eval_lib.SHARED_DATA): same users and songs as the notebooks.

    Fit on `data.fit_stage("test")` (train + val users' full histories).
    """
    return ev.shared_dataset(seed, **overrides)


def build_lstm_examples(
    histories: list[list[int]],
    n_items: int,
    max_len: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Turn training histories into next-item prefix examples."""
    if n_items < 1 or max_len < 1:
        raise ValueError("n_items and max_len must be positive")
    inputs: list[np.ndarray] = []
    targets: list[int] = []
    for history in histories:
        if any(item < 0 or item >= n_items for item in history):
            raise ValueError("history contains an item outside the candidate catalog")
        for end in range(1, len(history)):
            prefix = history[max(0, end - max_len):end]
            row = np.zeros(max_len, dtype=np.int32)
            row[-len(prefix):] = np.asarray(prefix, dtype=np.int32) + 1
            inputs.append(row)
            targets.append(int(history[end]))
    if not inputs:
        return np.empty((0, max_len), dtype=np.int32), np.empty((0,), dtype=np.int32)
    return np.stack(inputs), np.asarray(targets, dtype=np.int32)


def lstm_fit(
    histories: list[list[int]],
    n_items: int,
    *,
    max_len: int = 50,
    embedding_dim: int = 64,
    units: int = 32,
    epochs: int = 3,
    batch_size: int = 256,
    seed: int = 42,
    item_embeddings: np.ndarray | None = None,
    extra_item_embeddings: np.ndarray | None = None,
    model_path: str | Path | None = None,
) -> ev.Scorer:
    """Fit a next-item LSTM, optionally initialized with the saved CNN item vectors.

    If model_path is given and the file exists, the saved model is loaded instead of training
    (when its shapes match); otherwise the model is trained and saved there.
    """
    import tensorflow as tf

    model = None
    extra_count = len(extra_item_embeddings) if extra_item_embeddings is not None else 0
    if model_path is not None and Path(model_path).exists():
        loaded = tf.keras.models.load_model(model_path, compile=False)
        if loaded.input_shape == (None, max_len) and loaded.output_shape == (None, n_items):
            model = loaded
    if model is not None:
        return _lstm_scorer(model, n_items, extra_count, max_len)

    inputs, targets = build_lstm_examples(histories, n_items, max_len)
    if not len(targets):
        raise ValueError("At least one training sequence must contain two items")
    embedding_weights = None
    extra_count = 0
    if item_embeddings is not None:
        item_embeddings = np.asarray(item_embeddings, dtype=np.float32)
        if item_embeddings.shape != (n_items, embedding_dim):
            raise ValueError(
                f"item_embeddings must have shape {(n_items, embedding_dim)}, "
                f"got {item_embeddings.shape}"
            )
        if extra_item_embeddings is not None:
            extra_item_embeddings = np.asarray(extra_item_embeddings, dtype=np.float32)
            if extra_item_embeddings.ndim != 2 or extra_item_embeddings.shape[1] != embedding_dim:
                raise ValueError(
                    f"extra_item_embeddings must have shape (n, {embedding_dim}), "
                    f"got {extra_item_embeddings.shape}"
                )
            extra_count = len(extra_item_embeddings)
        embedding_weights = np.zeros((n_items + extra_count + 1, embedding_dim), dtype=np.float32)
        embedding_weights[1:n_items + 1] = item_embeddings
        if extra_count:
            embedding_weights[n_items + 1:] = extra_item_embeddings
    elif extra_item_embeddings is not None:
        raise ValueError("extra_item_embeddings require candidate item_embeddings")

    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(seed)
    embedding_options = {"weights": [embedding_weights]} if embedding_weights is not None else {}
    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(max_len,), dtype="int32"),
            tf.keras.layers.Embedding(
                input_dim=n_items + extra_count + 1,
                output_dim=embedding_dim,
                mask_zero=False,
                **embedding_options,
            ),
            tf.keras.layers.LSTM(units),
            tf.keras.layers.Dense(n_items),
        ]
    )
    model.compile(
        optimizer="adam",
        loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    )
    model.fit(
        inputs,
        targets,
        epochs=epochs,
        batch_size=min(batch_size, len(targets)),
        shuffle=True,
        verbose=0,
    )
    if model_path is not None:
        Path(model_path).parent.mkdir(parents=True, exist_ok=True)
        model.save(model_path)
    return _lstm_scorer(model, n_items, extra_count, max_len)


def _lstm_scorer(model, n_items: int, extra_count: int, max_len: int) -> ev.Scorer:
    def score(history: list[int]) -> np.ndarray:
        if any(item < 0 or item >= n_items + extra_count for item in history):
            raise ValueError("history contains an item outside the model input catalog")
        row = np.zeros((1, max_len), dtype=np.int32)
        prefix = history[-max_len:]
        if prefix:
            row[0, -len(prefix):] = np.asarray(prefix, dtype=np.int32) + 1
        return model(row, training=False).numpy()[0].astype(np.float32)

    return score


def _feature_tensor(
    matrices: dict[str, np.ndarray],
    histories: list[list[int]],
    n_items: int,
) -> np.ndarray:
    counts = ev._interaction_matrix(histories, n_items).sum(axis=0)
    popularity = np.log1p(counts).astype(np.float32)
    popularity = (popularity - popularity.min()) / (np.ptp(popularity) + 1e-8)
    shape = next(iter(matrices.values())).shape
    popularity_matrix = np.broadcast_to(popularity, shape)
    channels = [*matrices.values(), popularity_matrix]
    return np.stack(channels, axis=-1).astype(np.float32)


def _fit_user_reward(
    features: np.ndarray,
    base_scores: np.ndarray,
    history: list[int],
    feedback: Iterable[int],
    protected_items: Iterable[int] = (),
    pool_size: int = 200,
    regularization: float = 0.1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    positive = sorted(set(int(item) for item in feedback))
    dimension = features.shape[1]
    if not positive:
        return np.zeros(dimension), np.zeros(dimension), np.ones(dimension)

    excluded = set(history).union(positive).union(protected_items)
    negatives = []
    for item in np.argsort(-base_scores, kind="stable"):
        if int(item) not in excluded:
            negatives.append(int(item))
            if len(negatives) >= pool_size:
                break
    if not negatives:
        return np.zeros(dimension), np.zeros(dimension), np.ones(dimension)

    labeled_items = positive + negatives
    x = features[labeled_items]
    mean = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale == 0] = 1.0
    labels = np.r_[np.ones(len(positive)), np.zeros(len(negatives))]

    from rlhf.rlhf_lib import fit_pointwise_reward

    weights = fit_pointwise_reward((x - mean) / scale, labels, C=regularization)
    return weights, mean, scale


def feedback_rerank(
    base_scores: np.ndarray,
    features: np.ndarray,
    histories: list[list[int]],
    feedback: list[Iterable[int]],
    beta: float,
    protected_items: list[Iterable[int]] | None = None,
    pool_size: int = 200,
) -> np.ndarray:
    """Use the RLHF system's pointwise reward model to personalize base scores."""
    if len(base_scores) != len(histories) or len(feedback) != len(histories):
        raise ValueError("scores, histories, and feedback must contain the same users")
    if protected_items is not None and len(protected_items) != len(histories):
        raise ValueError("protected_items must contain one collection per user")
    if features.shape[:2] != base_scores.shape:
        raise ValueError("feature tensor must match the score matrix's user and item axes")
    reranked = base_scores.astype(np.float32, copy=True)
    if beta == 0:
        return reranked

    for user, history in enumerate(histories):
        weights, mean, scale = _fit_user_reward(
            features[user],
            base_scores[user],
            history,
            feedback[user],
            () if protected_items is None else protected_items[user],
            pool_size,
        )
        reward = ((features[user] - mean) / scale) @ weights
        reward_range = np.ptp(reward)
        if reward_range > 0:
            reward = (reward - reward.min()) / reward_range
        else:
            reward = np.zeros_like(reward)
        reranked[user] += beta * reward.astype(np.float32)
    return reranked


def _partition_validation(
    val_sequences: list[list[int]],
    seed: int,
) -> tuple[list[set[int]], list[set[int]], list[set[int]]]:
    weight_targets, feedback_targets, beta_targets = [], [], []
    for user_index, sequence in enumerate(val_sequences):
        rng = np.random.default_rng([seed, user_index])
        items = rng.permutation(sequence).tolist()
        weight_count = max(1, len(items) // 3)
        feedback_count = max(1, len(items) // 3)
        if weight_count + feedback_count >= len(items):
            weight_count = len(items) - 2
            feedback_count = 1
        weight_targets.append(set(items[:weight_count]))
        feedback_targets.append(set(items[weight_count:weight_count + feedback_count]))
        beta_targets.append(set(items[weight_count + feedback_count:]))
    return weight_targets, feedback_targets, beta_targets


def _tune_weights(
    matrices: dict[str, np.ndarray],
    histories: list[list[int]],
    targets: list[set[int]],
    step: float = 0.05,
) -> tuple[dict[str, float], pd.DataFrame]:
    names = list(matrices)
    rows = []
    for weights in ev.simplex_grid(len(names), step):
        scores = sum(
            weight * matrices[name]
            for name, weight in zip(names, weights)
            if weight > 0
        )
        recs = ev.top_k(scores, histories, 10)
        ndcg = ev.ranking_metrics(recs, targets, (10,))["NDCG@10"].mean()
        rows.append({**dict(zip(names, weights)), "NDCG@10": ndcg})
    grid = pd.DataFrame(rows).sort_values("NDCG@10", ascending=False, ignore_index=True)
    best = {name: float(grid.loc[0, name]) for name in names}
    return best, grid


def _tune_beta(
    base_scores: np.ndarray,
    features: np.ndarray,
    histories: list[list[int]],
    feedback_targets: list[set[int]],
    heldout_targets: list[set[int]],
    protected_targets: list[set[int]],
    candidates: tuple[float, ...] = (0.0, 0.05, 0.1, 0.25, 0.5, 1.0),
) -> tuple[float, pd.DataFrame]:
    evaluated = [
        user
        for user, targets in enumerate(heldout_targets)
        if targets
    ]
    if not evaluated:
        raise ValueError("Validation partition has no held-out targets for RL weight tuning")

    rows = []
    feedback = [sorted(targets) for targets in feedback_targets]
    heldout = [heldout_targets[user] for user in evaluated]
    tuned_histories = [
        histories[user] + sorted(feedback_targets[user])
        for user in evaluated
    ]
    for beta in candidates:
        scores = feedback_rerank(
            base_scores,
            features,
            histories,
            feedback,
            beta,
            protected_items=protected_targets,
        )[evaluated]
        recs = ev.top_k(scores, tuned_histories, 10)
        ndcg = ev.ranking_metrics(recs, heldout, (10,))["NDCG@10"].mean()
        rows.append({"beta": beta, "NDCG@10": ndcg})
    grid = pd.DataFrame(rows).sort_values("NDCG@10", ascending=False, ignore_index=True)
    return float(grid.loc[0, "beta"]), grid


def run_experiment(
    data: ev.Dataset,
    *,
    epochs: int = 3,
    max_len: int = 50,
    batch_size: int = 256,
    seed: int = 42,
    weight_step: float = 0.05,
) -> dict:
    """Tune on disjoint validation subsets, refit on train+validation, and test once."""
    if (
        not np.isfinite(weight_step)
        or not 0 < weight_step <= 1
        or not np.isclose(1 / weight_step, round(1 / weight_step))
    ):
        raise ValueError("weight_step must divide 1, for example 0.05 or 0.1.")

    embeddings = ev.load_cnn(data.items)
    fits: dict[str, Callable] = {
        "CF": cf_fit,
        "CNN": ev.audio_fit(embeddings),
        "LSTM": lambda histories, n_items: lstm_fit(
            histories,
            n_items,
            max_len=max_len,
            epochs=epochs,
            batch_size=batch_size,
            seed=seed,
            embedding_dim=embeddings.shape[1],
            item_embeddings=embeddings,
        ),
    }

    val_histories, _ = data.stage("val")
    val_matrices = ev.component_matrices(fits, data, "val")
    weight_targets, feedback_targets, beta_targets = _partition_validation(data.val, seed)
    weights, weight_grid = _tune_weights(
        val_matrices, val_histories, weight_targets, step=weight_step
    )
    val_base = sum(weights[name] * val_matrices[name] for name in weights)
    val_features = _feature_tensor(val_matrices, val_histories, data.n_items)
    beta, beta_grid = _tune_beta(
        val_base,
        val_features,
        val_histories,
        feedback_targets,
        beta_targets,
        [
            set(sequence).difference(feedback_targets[user])
            for user, sequence in enumerate(data.val)
        ],
    )

    test_histories, _ = data.stage("test")
    test_matrices = ev.component_matrices(fits, data, "test")
    test_base = sum(weights[name] * test_matrices[name] for name in weights)
    test_features = _feature_tensor(test_matrices, test_histories, data.n_items)
    test_scores = feedback_rerank(
        test_base,
        test_features,
        test_histories,
        data.val,
        beta,
    )
    _, test_targets = data.stage("test")

    results = {
        name: ev.evaluate_scores(matrix, test_histories, test_targets)
        for name, matrix in test_matrices.items()
    }
    results["CF + CNN + LSTM"] = ev.evaluate_scores(test_base, test_histories, test_targets)
    results["CF + CNN + LSTM + RLHF"] = ev.evaluate_scores(
        test_scores, test_histories, test_targets
    )
    summary = pd.DataFrame({name: result.summary for name, result in results.items()}).T
    return {
        "summary": summary,
        "weights": weights,
        "weight_grid": weight_grid,
        "beta": beta,
        "beta_grid": beta_grid,
        "results": results,
        "test_scores": test_scores,
    }


def load_track_names(items: list[str], history_path: str | Path = DEFAULT_HISTORY) -> list[str]:
    """Return Music4All artist-title names when the sibling metadata file is available."""
    metadata_path = Path(history_path).parent / "id_information.csv"
    if not metadata_path.exists():
        return items
    metadata = pd.read_csv(
        metadata_path,
        sep="\t",
        usecols=["id", "artist", "song"],
        dtype={"id": "string"},
    ).set_index("id")
    selected = metadata.reindex(items)
    names = []
    for track_id, row in selected.iterrows():
        artist = "" if pd.isna(row["artist"]) else str(row["artist"])
        title = "" if pd.isna(row["song"]) else str(row["song"])
        names.append(f"{artist} - {title}".strip(" -") or str(track_id))
    return names


def load_catalog_metadata(history_path: str | Path = DEFAULT_HISTORY) -> pd.DataFrame:
    """Load Music4All item metadata used by seed-query language/genre/year filters."""
    data_dir = Path(history_path).parent
    information = pd.read_csv(
        data_dir / "id_information.csv",
        sep="\t",
        dtype={"id": "string"},
    )
    genres = pd.read_csv(
        data_dir / "id_genres.csv",
        sep="\t",
        dtype={"id": "string"},
    )
    languages = pd.read_csv(
        data_dir / "id_lang.csv",
        sep="\t",
        dtype={"id": "string"},
    )
    metadata = pd.read_csv(
        data_dir / "id_metadata.csv",
        sep="\t",
        dtype={"id": "string"},
        usecols=["id", "release", "popularity"],
    )
    catalog = information.merge(
        genres, on="id", how="left", validate="one_to_one"
    ).merge(
        languages, on="id", how="left", validate="one_to_one"
    ).merge(
        metadata, on="id", how="left", validate="one_to_one"
    )
    catalog["release"] = pd.to_numeric(catalog["release"], errors="coerce")
    catalog["popularity"] = pd.to_numeric(catalog["popularity"], errors="coerce")
    catalog["genres"] = catalog["genres"].fillna("")
    catalog["primary_genre"] = catalog["genres"].map(
        lambda value: value.split(",", 1)[0].strip().casefold()
    )
    return catalog


def _normalize_name(value: str) -> str:
    return "".join(character for character in value.casefold() if character.isalnum())


def recommend_from_seeds(
    data: ev.Dataset,
    queries: list[tuple[str, str | None]],
    weights: dict[str, float],
    *,
    history_path: str | Path = DEFAULT_HISTORY,
    n_recommendations: int = 5,
    year_window: int = 10,
    max_len: int = 50,
    epochs: int = 3,
    batch_size: int = 256,
    seed: int = 42,
) -> list[dict]:
    """Recommend seed neighbors; multiple queries form an oldest-to-newest history.

    CF scores use in-catalog seeds to find similar listening histories. CNN
    scores give the first track 60% of the sequence weight; later tracks share
    the remaining 40% with increasing recency weights. LSTM scores blend the
    first-track score with a score from the complete ordered history. The most
    recent matched song supplies filters.
    """
    if n_recommendations < 1 or year_window < 0:
        raise ValueError("n_recommendations must be positive and year_window non-negative")
    if not any(weights.get(name, 0) > 0 for name in ("CF", "CNN", "LSTM")):
        raise ValueError("At least one CF, CNN, or LSTM component weight must be positive")

    history_mode = len(queries) > 1
    history_queries = queries[-5:] if history_mode else queries
    catalog = load_catalog_metadata(history_path)
    catalog["normalized_title"] = catalog["song"].fillna("").map(_normalize_name)
    catalog["normalized_artist"] = catalog["artist"].fillna("").map(_normalize_name)
    results: list[dict] = [{
        "query": "recent playback history",
        "artist": None,
        "status": "pending",
        "matched_tracks": [],
        "unmatched_tracks": [],
        "recommendations": [],
    }] if history_mode else []
    resolved_groups: list[tuple[int, list[pd.Series], pd.Series]] = []
    history_matches: list[pd.Series] = []

    for query_title, query_artist in history_queries:
        title_key = _normalize_name(query_title)
        if not title_key:
            raise ValueError("query titles must contain at least one alphanumeric character")
        artist_key = _normalize_name(query_artist) if query_artist else None
        matches = catalog
        if artist_key:
            matches = matches[matches["normalized_artist"] == artist_key]
        exact = matches[matches["normalized_title"] == title_key]
        matches = exact if not exact.empty else matches[
            matches["normalized_title"].str.contains(title_key, regex=False, na=False)
        ]
        if matches.empty:
            if history_mode:
                results[0]["unmatched_tracks"].append({
                    "song": query_title,
                    "artist": query_artist,
                })
            else:
                results.append({
                    "query": query_title,
                    "artist": query_artist,
                    "status": "not_in_music4all_catalog",
                    "recommendations": [],
                })
            continue

        match = (
            matches.sort_values(
                ["popularity", "id"],
                ascending=[False, True],
                na_position="last",
            )
            .iloc[0]
        )
        if history_mode:
            history_matches.append(match)
            results[0]["matched_tracks"].append(
                f"{match['artist']} - {match['song']}"
            )
        else:
            results.append({
                "query": query_title,
                "artist": query_artist,
                "status": "pending",
                "matched_track": f"{match['artist']} - {match['song']}",
                "release": match["release"],
                "primary_genre": match["primary_genre"],
                "language": match["lang"],
                "recommendations": [],
            })
            resolved_groups.append((len(results) - 1, [match], match))

    if history_mode:
        if not history_matches:
            results[0]["status"] = "not_in_music4all_catalog"
            return results
        latest_match = history_matches[-1]
        results[0].update({
            "matched_track": f"{latest_match['artist']} - {latest_match['song']}",
            "release": latest_match["release"],
            "primary_genre": latest_match["primary_genre"],
            "language": latest_match["lang"],
        })
        resolved_groups.append((0, history_matches, history_matches[-1]))

    if not resolved_groups:
        return results

    embedding_ids_path = ev.CNN_DIR / "full_catalog_embedding_ids.npy"
    embedding_path = ev.CNN_DIR / "full_catalog_embeddings.npy"
    for path in (embedding_ids_path, embedding_path):
        if not path.exists():
            raise FileNotFoundError(f"CNN embedding artifact not found: {path}")
    embedding_ids = np.load(embedding_ids_path, allow_pickle=False).tolist()
    embedding_index = {track_id: index for index, track_id in enumerate(embedding_ids)}
    raw_embeddings = np.load(embedding_path, mmap_mode="r")
    candidate_positions = [embedding_index[item] for item in data.items if item in embedding_index]
    if len(candidate_positions) != data.n_items:
        raise ValueError("The training-selected candidate catalog has missing CNN embeddings")
    raw_candidates = np.asarray(raw_embeddings[candidate_positions], dtype=np.float32)
    mean = raw_candidates.mean(axis=0)
    scale = raw_candidates.std(axis=0) + 1e-8
    candidate_embeddings = (raw_candidates - mean) / scale

    extra_ids: list[str] = []
    candidate_track_ids = set(data.items)
    usable_groups: list[tuple[int, list[pd.Series], pd.Series]] = []
    for result_index, matches, latest_match in resolved_groups:
        group_matches = []
        for match in matches:
            track_id = str(match["id"])
            if track_id not in embedding_index:
                if history_mode:
                    results[result_index].setdefault("unmatched_tracks", []).append({
                        "song": str(match["song"]),
                        "artist": str(match["artist"]),
                        "reason": "missing_cnn_embedding",
                    })
                continue
            group_matches.append(match)
            if track_id not in candidate_track_ids and track_id not in extra_ids:
                extra_ids.append(track_id)
        if group_matches:
            usable_groups.append((result_index, group_matches, latest_match))
        else:
            results[result_index]["status"] = "missing_cnn_embedding"
    if not usable_groups:
        return results

    extra_positions = [embedding_index[item] for item in extra_ids]
    extra_embeddings = (
        (np.asarray(raw_embeddings[extra_positions], dtype=np.float32) - mean) / scale
        if extra_positions
        else np.empty((0, candidate_embeddings.shape[1]), dtype=np.float32)
    )
    extra_item_index = {
        track_id: data.n_items + index for index, track_id in enumerate(extra_ids)
    }
<<<<<<< HEAD
    test_histories, _ = data.stage("test")
    cf_scorer = (
        cf_fit(test_histories, data.n_items)
        if weights.get("CF", 0) > 0
        else None
    )
=======
    test_histories = data.fit_stage("test")
>>>>>>> ac07013c655aff60c5b2f79cc77a109d4af4bb50
    scorer = lstm_fit(
        test_histories,
        data.n_items,
        max_len=max_len,
        embedding_dim=candidate_embeddings.shape[1],
        epochs=epochs,
        batch_size=batch_size,
        seed=seed,
        item_embeddings=candidate_embeddings,
        extra_item_embeddings=extra_embeddings,
    )
    candidate_norms = np.linalg.norm(candidate_embeddings, axis=1, keepdims=True) + 1e-9
    normalized_candidates = candidate_embeddings / candidate_norms
    item_index = {track_id: index for index, track_id in enumerate(data.items)}
    candidate_metadata = catalog.set_index("id").reindex(data.items)

    initial_track_weight = 0.6
    for result_index, matches, latest_match in usable_groups:
        input_history = []
        cnn_scores = []
        for match in matches:
            track_id = str(match["id"])
            if track_id in item_index:
                input_item = item_index[track_id]
                query_embedding = candidate_embeddings[input_item]
            else:
                input_item = extra_item_index[track_id]
                query_embedding = extra_embeddings[extra_item_index[track_id] - data.n_items]

            query_norm = np.linalg.norm(query_embedding) + 1e-9
            cnn_scores.append(normalized_candidates @ (query_embedding / query_norm))
            input_history.append(input_item)

        if len(input_history) == 1:
            context_weights = np.ones(1, dtype=np.float32)
        else:
            context_weights = np.empty(len(input_history), dtype=np.float32)
            context_weights[0] = initial_track_weight
            later_weights = np.arange(1, len(input_history), dtype=np.float32)
            context_weights[1:] = (
                (1 - initial_track_weight) * later_weights / later_weights.sum()
            )

        normalized_cnn_scores = [
            ev._minmax_rows(np.asarray(scores, dtype=np.float32)[None])[0]
            for scores in cnn_scores
        ]
        combined = weights.get("CNN", 0) * np.average(
            np.stack(normalized_cnn_scores), axis=0, weights=context_weights
        )
        if cf_scorer is not None:
            cf_history = [item for item in input_history if item < data.n_items]
            cf_scores = np.asarray(cf_scorer(cf_history), dtype=np.float32)
            combined += weights["CF"] * ev._minmax_rows(cf_scores[None])[0]
        if weights.get("LSTM", 0) > 0:
            initial_lstm_scores = ev._minmax_rows(
                np.asarray(scorer(input_history[:1]), dtype=np.float32)[None]
            )[0]
            if len(input_history) > 1:
                session_lstm_scores = ev._minmax_rows(
                    np.asarray(scorer(input_history), dtype=np.float32)[None]
                )[0]
                lstm_scores = (
                    initial_track_weight * initial_lstm_scores
                    + (1 - initial_track_weight) * session_lstm_scores
                )
            else:
                lstm_scores = initial_lstm_scores
            combined += weights["LSTM"] * lstm_scores

        match = latest_match
        source_artist = _normalize_name(str(match["artist"]))
        source_genre = str(match["primary_genre"]).casefold()
        source_language = str(match["lang"]).casefold()
        source_year = pd.to_numeric(match["release"], errors="coerce")
        if pd.isna(source_year) or not source_genre or not source_language:
            results[result_index]["status"] = "missing_filter_metadata"
            continue
        candidate_years = pd.to_numeric(candidate_metadata["release"], errors="coerce")
        eligible = (
            candidate_metadata["lang"].fillna("").str.casefold().to_numpy() == source_language
        ) & (
            candidate_metadata["primary_genre"].fillna("").str.casefold().to_numpy()
            == source_genre
        ) & candidate_years.between(
            source_year - year_window,
            source_year + year_window,
        ).to_numpy() & (
            candidate_metadata["normalized_artist"].fillna("").to_numpy() != source_artist
        ) & (
            candidate_metadata.index.to_numpy() != str(match["id"])
        )
        candidates = np.flatnonzero(eligible)
        results[result_index]["candidate_count"] = int(len(candidates))
        if not len(candidates):
            results[result_index]["status"] = "no_filtered_candidates"
            continue

        ranking = candidates[
            np.argsort(-combined[candidates], kind="stable")[:n_recommendations]
        ]
        recommendations = []
        for item in ranking:
            row = candidate_metadata.iloc[item]
            recommendations.append({
                "artist": str(row["artist"]),
                "song": str(row["song"]),
                "release": int(row["release"]),
                "language": str(row["lang"]),
                "genres": str(row["genres"]),
                "score": float(combined[item]),
            })
        results[result_index]["status"] = "ok"
        results[result_index]["recommendations"] = recommendations
    return results
