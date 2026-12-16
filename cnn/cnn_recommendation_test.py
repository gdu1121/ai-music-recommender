from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import accuracy_score
from sklearn.model_selection import GroupShuffleSplit
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "datasets" / "music4all"  # see README for how to download
AUDIT_PATH = Path(__file__).resolve().with_name("music4all_duplicate_audio_audit.csv")
TARGET_ID = "cdU4raLxkAChxEE4"
YEAR_WINDOW = 10
GENRES = (
    "pop",
    "rock",
    "electronic",
    "indie rock",
    "folk",
    "soul",
    "rap",
    "alternative rock",
)


def load_catalog() -> pd.DataFrame:
    songs = pd.read_csv(
        DATA_DIR / "id_information.csv",
        sep="\t",
        dtype={"id": str},
    )
    genres = pd.read_csv(
        DATA_DIR / "id_genres.csv",
        sep="\t",
        dtype={"id": str},
    )
    languages = pd.read_csv(
        DATA_DIR / "id_lang.csv",
        sep="\t",
        dtype={"id": str},
    )
    metadata = pd.read_csv(
        DATA_DIR / "id_metadata.csv",
        sep="\t",
        dtype={"id": str},
        usecols=["id", "release", "popularity"],
    )
    catalog = songs.merge(
        genres,
        on="id",
        how="left",
        validate="one_to_one",
    ).merge(
        languages,
        on="id",
        how="left",
        validate="one_to_one",
    ).merge(
        metadata,
        on="id",
        how="left",
        validate="one_to_one",
    )
    catalog["genres"] = catalog["genres"].fillna("")
    catalog["release"] = pd.to_numeric(catalog["release"], errors="coerce")
    catalog["primary_genre"] = catalog["genres"].map(
        lambda value: value.split(",", 1)[0].strip().casefold()
    )
    catalog = catalog.loc[catalog["primary_genre"].isin(GENRES)].copy()

    target = catalog.loc[catalog["id"] == TARGET_ID]
    if len(target) != 1:
        raise ValueError(f"Expected one catalog entry for target {TARGET_ID!r}.")

    target_song = target.iloc[0]
    target_artist = target_song["artist"].strip().casefold()
    target_year = target_song["release"]
    context_candidates = catalog.loc[
        (catalog["primary_genre"] == target_song["primary_genre"])
        & (catalog["lang"] == target_song["lang"])
        & catalog["release"].between(
            target_year - YEAR_WINDOW,
            target_year + YEAR_WINDOW,
        )
        & (catalog["artist"].str.strip().str.casefold() != target_artist)
    ].copy()
    context_candidates = (
        context_candidates.dropna(subset=["release"])
        .sort_values(["release", "popularity"], ascending=[True, False])
        .groupby("release", group_keys=False)
        .head(10)
    )
    sampled = [
        group.sample(n=min(200, len(group)), random_state=42)
        for _, group in catalog.groupby("primary_genre", sort=False)
    ]
    catalog = pd.concat([*sampled, context_candidates], ignore_index=True)
    if TARGET_ID not in set(catalog["id"]):
        catalog = pd.concat([catalog, target], ignore_index=True)
    catalog = catalog.drop_duplicates("id").reset_index(drop=True)
    catalog["audio_path"] = catalog["id"].map(
        lambda song_id: DATA_DIR / "audios" / f"{song_id}.mp3"
    )

    missing = [path for path in catalog["audio_path"] if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} sampled songs are missing audio; first: {missing[0]}"
        )
    return catalog


def add_leakage_groups(catalog: pd.DataFrame) -> np.ndarray:
    audit = pd.read_csv(
        AUDIT_PATH,
        usecols=["id", "audio_hash"],
        dtype={"id": str, "audio_hash": str},
    ).drop_duplicates("id")
    catalog = catalog.merge(
        audit,
        on="id",
        how="left",
        validate="one_to_one",
    )

    parent = list(range(len(catalog)))

    def find(item: int) -> int:
        while parent[item] != item:
            parent[item] = parent[parent[item]]
            item = parent[item]
        return item

    def union(first: int, second: int) -> None:
        first_root = find(first)
        second_root = find(second)
        if first_root != second_root:
            parent[second_root] = first_root

    for column in ("artist", "audio_hash"):
        keys = catalog[column].fillna("").astype(str).str.strip().str.casefold()
        groups: dict[str, list[int]] = {}
        for index, key in enumerate(keys):
            if key:
                groups.setdefault(key, []).append(index)
        for indices in groups.values():
            for index in indices[1:]:
                union(indices[0], index)

    return np.array([find(index) for index in range(len(catalog))])


def extract_mel(audio_path: Path) -> np.ndarray:
    signal, sample_rate = librosa.load(
        str(audio_path),
        sr=22050,
        mono=True,
        duration=15,
    )
    if signal.size == 0:
        raise ValueError(f"Audio is empty: {audio_path}")

    mel = librosa.feature.melspectrogram(
        y=signal,
        sr=sample_rate,
        n_mels=128,
        n_fft=2048,
        hop_length=512,
    )
    mel_db = librosa.power_to_db(mel, ref=np.max)
    mel_db = librosa.util.fix_length(mel_db, size=128, axis=1)
    return ((mel_db - mel_db.mean()) / (mel_db.std() + 1e-8)).astype(np.float32)


def split_by_group(
    leakage_groups: np.ndarray,
    reserved: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    development = np.flatnonzero(~reserved)
    reserved_indices = np.flatnonzero(reserved)
    if len(development) == 0 or len(reserved_indices) == 0:
        raise ValueError("Both development and reserved test groups are required.")

    test_split = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_validation_pos, test_pos = next(
        test_split.split(
            development,
            groups=leakage_groups[development],
        )
    )
    train_validation = development[train_validation_pos]
    test_indices = np.concatenate([development[test_pos], reserved_indices])

    validation_split = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=43)
    train_pos, validation_pos = next(
        validation_split.split(
            train_validation,
            groups=leakage_groups[train_validation],
        )
    )
    train_indices = train_validation[train_pos]
    validation_indices = train_validation[validation_pos]

    partitions = (train_indices, validation_indices, test_indices)
    for first in range(len(partitions)):
        for second in range(first + 1, len(partitions)):
            if set(leakage_groups[partitions[first]]) & set(
                leakage_groups[partitions[second]]
            ):
                raise AssertionError("Artist or duplicate-audio leakage across splits.")
    return train_indices, validation_indices, test_indices


def build_model(number_of_genres: int) -> tf.keras.Model:
    inputs = layers.Input(shape=(128, 128, 1))
    x = layers.Conv2D(32, 3, activation="relu", padding="same")(inputs)
    x = layers.MaxPooling2D()(x)
    x = layers.Conv2D(64, 3, activation="relu", padding="same")(x)
    x = layers.MaxPooling2D()(x)
    x = layers.Conv2D(128, 3, activation="relu", padding="same")(x)
    x = layers.MaxPooling2D()(x)
    x = layers.GlobalAveragePooling2D()(x)
    embedding = layers.Dense(64, activation="relu", name="song_embedding")(x)
    outputs = layers.Dense(number_of_genres, activation="softmax")(embedding)
    model = models.Model(inputs, outputs)
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def main() -> None:
    catalog = load_catalog()
    label_lookup = {genre: index for index, genre in enumerate(GENRES)}
    labels = catalog["primary_genre"].map(label_lookup).to_numpy(dtype=np.int64)
    query_artist = (
        catalog.loc[catalog["id"] == TARGET_ID, "artist"].iloc[0].strip().casefold()
    )
    query_index = int(catalog.index[catalog["id"] == TARGET_ID][0])

    leakage_groups = add_leakage_groups(catalog)
    artist_names = catalog["artist"].fillna("").str.strip().str.casefold()
    reserved_groups = set(
        leakage_groups[np.flatnonzero(artist_names.to_numpy() == query_artist)]
    )
    reserved = np.isin(leakage_groups, list(reserved_groups))
    train_indices, validation_indices, test_indices = split_by_group(
        leakage_groups,
        reserved,
    )
    if query_index not in test_indices:
        raise AssertionError("The recommendation query must remain held out.")

    spectrograms = np.stack(
        [extract_mel(path) for path in catalog["audio_path"]]
    )[..., np.newaxis]
    tf.keras.utils.set_random_seed(42)
    cnn = build_model(len(GENRES))
    cnn.fit(
        spectrograms[train_indices],
        labels[train_indices],
        validation_data=(
            spectrograms[validation_indices],
            labels[validation_indices],
        ),
        epochs=15,
        batch_size=32,
        callbacks=[
            EarlyStopping(
                monitor="val_loss",
                patience=3,
                restore_best_weights=True,
            )
        ],
        verbose=2,
    )

    test_probabilities = cnn.predict(spectrograms[test_indices], verbose=0)
    test_accuracy = accuracy_score(
        labels[test_indices],
        test_probabilities.argmax(axis=1),
    )
    print(
        f"Leakage-safe genre test accuracy: {test_accuracy:.3f} "
        f"({len(test_indices)} held-out songs)"
    )

    embedding_model = models.Model(
        inputs=cnn.input,
        outputs=cnn.get_layer("song_embedding").output,
    )
    embeddings = embedding_model.predict(spectrograms, batch_size=32, verbose=0)
    embeddings -= embeddings[train_indices].mean(axis=0, keepdims=True)
    embeddings /= np.maximum(np.linalg.norm(embeddings, axis=1, keepdims=True), 1e-8)

    target_year = catalog.loc[query_index, "release"]
    target_language = catalog.loc[query_index, "lang"]
    target_genre = catalog.loc[query_index, "primary_genre"]
    year_gap = (catalog["release"] - target_year).abs().to_numpy()
    eligible = (
        (catalog["lang"].to_numpy() == target_language)
        & (catalog["primary_genre"].to_numpy() == target_genre)
        & (year_gap <= YEAR_WINDOW)
        & (
            catalog["artist"].fillna("").str.strip().str.casefold().to_numpy()
            != query_artist
        )
    )
    candidate_indices = train_indices[eligible[train_indices]]
    if len(candidate_indices) < 5:
        raise ValueError(
            "Fewer than five training songs match the query's language, genre, "
            f"and +/-{YEAR_WINDOW}-year release window."
        )

    similarities = embeddings[candidate_indices] @ embeddings[query_index]
    ranking = np.argsort(similarities)[-5:][::-1]
    recommendation_indices = candidate_indices[ranking]
    recommendations = catalog.iloc[recommendation_indices][
        ["artist", "song", "release", "lang", "genres"]
    ].copy()
    recommendations.insert(0, "cnn_similarity", similarities[ranking])

    print(
        "\nCNN recommendations for Justin Bieber - Beauty and a Beat "
        f"(English pop, {target_year:.0f} +/- {YEAR_WINDOW} years):"
    )
    print(
        "CNN cosine range over training candidates: "
        f"{similarities.min():.3f} to {similarities.max():.3f}"
    )
    print(recommendations.to_string(index=False))


if __name__ == "__main__":
    main()
