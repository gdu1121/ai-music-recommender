from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parent
REPO_ROOT = PROJECT_DIR.parent
DATASET_DIR = REPO_ROOT / "datasets" / "music4all"   # see README for how to download

DANCE_STYLE_TAGS = {
    "club",
    "dance",
    "dance pop",
    "dance-pop",
    "dancehall",
    "disco",
    "edm",
    "electro",
    "electronic",
    "electropop",
    "house",
    "synthpop",
}

FEATURE_COLUMNS = [
    "danceability",
    "energy",
    "valence",
    "tempo",
    "duration_ms",
]
FEATURE_WEIGHTS = np.array([0.25, 0.25, 0.20, 0.20, 0.10])


def _parse_tags(value):
    if pd.isna(value):
        return set()
    return {
        tag.strip().casefold()
        for tag in str(value).split(",")
        if tag.strip()
    }


def _load_catalog():
    catalog = pd.read_csv(
        PROJECT_DIR / "master_song_catalog.csv",
        dtype={"id": str},
    )
    metadata = pd.read_csv(
        DATASET_DIR / "id_metadata.csv",
        sep="\t",
        dtype={"id": str},
    )
    tags = pd.read_csv(
        DATASET_DIR / "id_tags.csv",
        sep="\t",
        dtype={"id": str},
    )

    songs = catalog[["id", "artist", "song", "genres"]].merge(
        metadata[["id", *FEATURE_COLUMNS]],
        on="id",
        how="left",
        validate="one_to_one",
    ).merge(
        tags[["id", "tags"]],
        on="id",
        how="left",
        validate="one_to_one",
    )
    songs["artist"] = songs["artist"].fillna("")
    songs["_tags"] = [
        _parse_tags(tags) | _parse_tags(genres)
        for tags, genres in zip(songs["tags"], songs["genres"])
    ]
    return songs


def _feature_similarities(target, candidates, scales):
    target_values = target[FEATURE_COLUMNS].to_numpy(dtype=float)
    candidate_values = candidates[FEATURE_COLUMNS].to_numpy(dtype=float)
    valid = np.isfinite(candidate_values) & np.isfinite(target_values)

    normalized_difference = np.zeros_like(candidate_values, dtype=float)
    normalized_difference[valid] = (
        candidate_values[valid] - np.broadcast_to(target_values, candidate_values.shape)[valid]
    ) / np.broadcast_to(scales, candidate_values.shape)[valid]
    per_feature_scores = np.exp(-0.5 * normalized_difference**2)
    per_feature_scores[~valid] = np.nan

    weights = np.broadcast_to(FEATURE_WEIGHTS, candidate_values.shape).copy()
    weights[~valid] = 0.0
    score_sum = np.nansum(per_feature_scores * weights, axis=1)
    weight_sum = weights.sum(axis=1)
    return np.divide(
        score_sum,
        weight_sum,
        out=np.zeros_like(score_sum),
        where=weight_sum > 0,
    )


def recommend_hybrid(song_id, top_n=10):
    if not isinstance(top_n, int) or top_n <= 0:
        raise ValueError("top_n must be a positive integer.")

    songs = _load_catalog()
    target_matches = songs.index[songs["id"] == song_id]
    if len(target_matches) == 0:
        raise ValueError(f"Song ID {song_id!r} is not in the catalog.")

    target_index = target_matches[0]
    target = songs.loc[target_index]
    candidates = songs.loc[songs["id"] != song_id].copy()
    candidates = candidates.loc[candidates["artist"] != target["artist"]].copy()

    target_tags = target["_tags"]
    candidate_tags = candidates["_tags"]
    tag_overlap = candidate_tags.map(
        lambda tags: len(target_tags & tags) / max(len(target_tags | tags), 1)
    ).to_numpy(dtype=float)
    style_filter = candidate_tags.map(
        lambda tags: bool(tags & DANCE_STYLE_TAGS)
    ).to_numpy(dtype=bool)
    candidates = candidates.loc[style_filter].copy()
    tag_overlap = tag_overlap[style_filter]
    if candidates.empty:
        raise ValueError(
            "No other songs in the catalog match the target's dance/electronic style."
        )

    numeric_features = songs[FEATURE_COLUMNS].apply(
        pd.to_numeric,
        errors="coerce",
    )
    scales = (
        numeric_features.quantile(0.75) - numeric_features.quantile(0.25)
    ).to_numpy(dtype=float) / 1.349
    scales = np.where(np.isfinite(scales) & (scales > 0), scales, 1.0)

    feature_scores = _feature_similarities(target, candidates, scales)

    candidates["tag_similarity"] = tag_overlap
    candidates["audio_feature_similarity"] = feature_scores
    candidates["recommendation_score"] = (
        0.65 * candidates["audio_feature_similarity"]
        + 0.35 * candidates["tag_similarity"]
    )

    recommendations = (
        candidates.sort_values(
            ["recommendation_score", "audio_feature_similarity"],
            ascending=False,
        )
        .head(top_n)
        .loc[
            :,
            [
                "id",
                "artist",
                "song",
                "genres",
                "tags",
                "recommendation_score",
                "audio_feature_similarity",
                "tag_similarity",
            ],
        ]
        .reset_index(drop=True)
    )
    return target, recommendations


if __name__ == "__main__":
    selected_song_id = "cdU4raLxkAChxEE4"
    target_song, recommendations = recommend_hybrid(
        selected_song_id,
        top_n=10,
    )
    print(f"Original: {target_song['artist']} - {target_song['song']}")
    print(recommendations.to_string(index=False))
