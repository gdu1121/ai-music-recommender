# ai-music-recommender
Hybrid AI music recommendation system using CNN, content filtering, collaborative filtering, sequential learning, and reinforcement learning.

## Improved Recommendations

Run the recommendation test from the project directory:

```powershell
python improved_recommendations.py
```

The ranking filters for dance/electronic-style tags, excludes the source artist,
then combines:

- 65% normalized Spotify audio-feature closeness (danceability, energy,
  valence, tempo, and duration)
- 35% overlap between dataset tags and genres

The script does not use CNN embedding similarity because the saved embeddings
produced near-identical scores for unrelated songs.

## Leakage-safe CNN recommendation test

Run the CNN-only test from the project directory:

```powershell
python cnn/cnn_recommendation_test.py
```

It holds out the target artist and duplicate-audio groups, tunes only on a
group-separated validation split, and reports held-out genre accuracy.
Recommendations are limited to English-language pop released within ten years
of "Beauty and a Beat" (2012), then ranked by CNN embedding similarity.
## Datasets

All datasets should live in the `datasets/` folder (on .gitignore so never committed)

### Music4All (48 GB)

Request access from the [Music4All website](https://sites.google.com/view/contact4music4all), then extract the archive to `datasets/music4all` if the folders doesn't exist yet.

### Music4All-Onion (15 GB)

Run [data/download_music4all_onion.ipynb](data/download_music4all_onion.ipynb). It automatically downloads the files we use from [Zenodo](https://zenodo.org/records/15394646) and extracts them to `datasets/music4all-onion`:

- `userid_trackid_count`, `userid_trackid_timestamp`
- `id_musicnn`, `id_mfcc_stats`, `id_essentia`
- `id_genres_tf-idf`, `id_tags_dict`

It also downloads the dataset's own `README.md`, which describes every feature file.

## Project layout

| Folder | Feature |
| --- | --- |
| `data/` | Notebook for downloading datasets |
| `cnn/` | CNN audio model, embeddings, similarity matrix and processed catalog |
| `collaborative_filtering/` | Collaborative filtering |
| `evaluation/` | Evaluation metrics for each baseline & model |
| `rlhf/` | RLHF / feedback-based reranking |
| `sequential/` | LSTM sequence modeling |
| `docs/` | Proposal, feedback, architecture diagram |
