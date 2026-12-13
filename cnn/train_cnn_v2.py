"""Retrain the audio CNN on a larger, broader song sample and embed the songs the evaluations use.

v1 (cnn/cnn_model.ipynb): ~1,600 songs, 200 for each of the top 8 genres, genre classifier.
v2 (this script):         ~4,800 songs, up to 120 for each of the top 40 genres, same architecture.

The embeddings are written to cnn/v2/ and nothing in cnn/ is overwritten, so the demo (which uses the
full-catalog v1 embeddings) is untouched. Only the songs the evaluations need are embedded: the
candidate catalogs of seeds 0-2, not all 109k songs. Use them with `ev.load_cnn(items, version="v2")`.

Leakage control, as in cnn_recommendation_test.py: songs with identical audio are collapsed to one, and
the train / validation / test split keeps every artist and every duplicate-audio group in one part.

    python cnn/train_cnn_v2.py                       # full run (about an hour on 8 CPU cores)
    python cnn/train_cnn_v2.py --genres 5 --per-genre 4 --epochs 1 --max-embed 20   # smoke test

Steps are cached in datasets/cache/cnn_v2/, so an interrupted run resumes.
"""

from __future__ import annotations

import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
M4A = ROOT / "datasets" / "music4all"
CACHE = ROOT / "datasets" / "cache" / "cnn_v2"
OUT = Path(__file__).resolve().parent / "v2"
AUDIT = Path(__file__).resolve().parent / "music4all_duplicate_audio_audit.csv"


def mel_for(song_id: str) -> np.ndarray | None:
    """128x128 normalised mel spectrogram of the first 30 s: the same recipe as v1's make_spectrogram."""
    import librosa
    from scipy.signal import resample

    try:
        y, sr = librosa.load(str(M4A / "audios" / f"{song_id}.mp3"), sr=22050, mono=True, duration=30)
        if len(y) == 0:
            return None
        mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128, n_fft=2048, hop_length=512)
        mel_db = resample(librosa.power_to_db(mel, ref=np.max), 128, axis=1)
        return ((mel_db - mel_db.mean()) / (mel_db.std() + 1e-8)).astype(np.float32)
    except Exception as error:   # a corrupt file should not stop the run
        print(f"failed {song_id}: {error}", flush=True)
        return None


def mels(ids: list[str], name: str, workers: int) -> tuple[list[str], np.ndarray]:
    """Spectrograms for `ids` (cached on disk). Returns (ids that worked, array (n, 128, 128, 1))."""
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f"{name}.npz"
    if path.exists():
        z = np.load(path)
        if list(z["ids"]) == ids:
            return list(z["ok_ids"]), z["x"]
    with Pool(workers) as pool:
        results = []
        for n, r in enumerate(pool.imap(mel_for, ids, chunksize=8), 1):
            results.append(r)
            if n % 250 == 0:
                print(f"  {name}: {n}/{len(ids)} spectrograms", flush=True)
    ok = [i for i, r in zip(ids, results) if r is not None]
    x = np.stack([r for r in results if r is not None])[..., np.newaxis]
    np.savez(path, ids=np.array(ids), ok_ids=np.array(ok), x=x)
    return ok, x


def training_sample(genres: int, per_genre: int, seed: int) -> pd.DataFrame:
    """Up to `per_genre` songs for each of the `genres` biggest primary genres, one song per duplicate audio."""
    info = pd.read_csv(M4A / "id_information.csv", sep="\t", dtype={"id": str})
    gen = pd.read_csv(M4A / "id_genres.csv", sep="\t", dtype={"id": str})
    df = info.merge(gen, on="id").drop_duplicates("id")
    df["genre"] = df["genres"].fillna("").map(lambda v: v.split(",")[0].strip().casefold())
    audit = pd.read_csv(AUDIT, usecols=["id", "audio_hash"], dtype=str).drop_duplicates("id")
    df = df.merge(audit, on="id", how="left")
    df = df[df["genre"] != ""]
    df = df[df["id"].map(lambda i: (M4A / "audios" / f"{i}.mp3").is_file())]
    df = df[df["audio_hash"].isna() | ~df["audio_hash"].duplicated()]    # one song per identical audio
    top = df["genre"].value_counts().head(genres).index
    parts = [g.sample(n=min(per_genre, len(g)), random_state=seed) for _, g in df[df["genre"].isin(top)].groupby("genre")]
    return pd.concat(parts, ignore_index=True)


def leakage_groups(sample: pd.DataFrame) -> np.ndarray:
    """Group id per song: songs sharing an artist or an audio hash are joined, so they split together."""
    parent = list(range(len(sample)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for column in ("artist", "audio_hash"):
        seen: dict[str, int] = {}
        for i, key in enumerate(sample[column].fillna("").astype(str).str.strip().str.casefold()):
            if key:
                if key in seen:
                    parent[find(i)] = find(seen[key])
                else:
                    seen[key] = i
    return np.array([find(i) for i in range(len(sample))])


def build_model(n_genres: int):
    from tensorflow.keras import layers, models

    inputs = layers.Input(shape=(128, 128, 1))
    x = inputs
    for filters in (32, 64, 128):
        x = layers.Conv2D(filters, 3, activation="relu", padding="same")(x)
        x = layers.MaxPooling2D()(x)
    x = layers.GlobalAveragePooling2D()(x)
    embedding = layers.Dense(64, activation="relu", name="song_embedding")(x)
    model = models.Model(inputs, layers.Dense(n_genres, activation="softmax")(embedding))
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def eval_catalog_songs(seeds: list[int], limit: int | None) -> list[str]:
    """Union of the candidate catalogs of the shared evaluation datasets (what the notebooks look up)."""
    sys.path.insert(0, str(ROOT))
    from evaluation import eval_lib as ev

    items: dict[str, None] = {}
    for seed in seeds:
        items.update(dict.fromkeys(ev.shared_dataset(seed).items))
    ids = sorted(items)
    return ids[:limit] if limit else ids


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--genres", type=int, default=40, help="how many of the biggest primary genres to learn")
    ap.add_argument("--per-genre", type=int, default=120, help="songs per genre (fewer if the genre is smaller)")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2], help="evaluation seeds whose catalogs get embeddings")
    ap.add_argument("--max-embed", type=int, default=None, help="cap on songs to embed (smoke tests)")
    ap.add_argument("--workers", type=int, default=7)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    sample = training_sample(args.genres, args.per_genre, args.seed)
    print(f"training sample: {len(sample)} songs, {sample['genre'].nunique()} genres", flush=True)
    ok, x = mels(sample["id"].tolist(), f"train_g{args.genres}_n{args.per_genre}", args.workers)
    sample = sample.set_index("id").loc[ok].reset_index()
    genre_names = sorted(sample["genre"].unique())
    y = sample["genre"].map({g: i for i, g in enumerate(genre_names)}).to_numpy()

    from sklearn.metrics import accuracy_score
    from sklearn.model_selection import GroupShuffleSplit

    groups = leakage_groups(sample)
    rest, test = next(GroupShuffleSplit(1, test_size=0.2, random_state=42).split(sample, groups=groups))
    tr, va = next(GroupShuffleSplit(1, test_size=0.2, random_state=43).split(rest, groups=groups[rest]))
    train, val = rest[tr], rest[va]
    assert not (set(groups[train]) & set(groups[val])) and not (set(groups[rest]) & set(groups[test]))
    print(f"split (songs): train {len(train)}, validation {len(val)}, test {len(test)}", flush=True)

    import tensorflow as tf

    tf.keras.utils.set_random_seed(args.seed)
    model = build_model(len(genre_names))
    stop = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)
    model.fit(x[train], y[train], validation_data=(x[val], y[val]), epochs=args.epochs, batch_size=32,
              callbacks=[stop], verbose=2)
    accuracy = accuracy_score(y[test], model.predict(x[test], verbose=0).argmax(axis=1))
    print(f"held-out genre accuracy: {accuracy:.3f} over {len(genre_names)} genres "
          f"(majority-class baseline {np.bincount(y[test]).max() / len(test):.3f})", flush=True)
    model.save(OUT / "music_cnn_model_v2.keras")

    ids = eval_catalog_songs(args.seeds, args.max_embed)
    print(f"embedding {len(ids)} evaluation catalog songs", flush=True)
    ok_ids, ex = mels(ids, f"embed_seeds{'-'.join(map(str, args.seeds))}_n{len(ids)}", args.workers)
    embedder = tf.keras.Model(model.input, model.get_layer("song_embedding").output)
    embeddings = embedder.predict(ex, batch_size=64, verbose=0).astype(np.float32)
    np.save(OUT / "catalog_embeddings.npy", embeddings)
    np.save(OUT / "catalog_embedding_ids.npy", np.array(ok_ids))
    report = {"train_songs": int(len(train)), "val_songs": int(len(val)), "test_songs": int(len(test)),
              "genres": genre_names, "per_genre": args.per_genre, "held_out_genre_accuracy": float(accuracy),
              "embedded_songs": len(ok_ids), "eval_seeds": args.seeds}
    (OUT / "training_report.json").write_text(json.dumps(report, indent=1))
    print("saved", OUT, flush=True)


if __name__ == "__main__":
    main()
