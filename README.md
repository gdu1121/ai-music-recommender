# ai-music-recommender
Hybrid AI music recommendation system using CNN, content filtering, collaborative filtering, sequential learning, and reinforcement learning.

## Improved Recommendations

Run the recommendation test from the project directory:

```bash
python cnn/improved_recommendations.py
```

The ranking filters for dance/electronic-style tags, excludes the source artist,
then combines:

- 65% normalized Spotify audio-feature closeness (danceability, energy,
  valence, tempo, and duration)
- 35% overlap between dataset tags and genres

The script does not use CNN embedding similarity because the saved embeddings
produced near-identical scores for unrelated songs.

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
| `cnn/` | CNN audio model, embeddings, similarity matrix, and song catalog. |
| `collaborative_filtering/` | Collaborative filtering |
| `evaluation/` | Evaluation metrics for each baseline & model |
| `rlhf/` | RLHF / feedback-based reranking |
| `sequential/` | LSTM sequence modeling |
| `docs/` | Proposal, feedback, architecture diagram |

## Demo app

```bash
streamlit run app.py
```

- **Find similar songs**: seed-song recommender from `cnn/improved_recommendations.py`.
- **Your taste profile**: pick songs you like, get recommendations from the tuned hybrid (CF + sequence),
  then answer A-or-B or like/skip questions; a reward model re-ranks the top 100 (see `rlhf/rlhf_lib.py`).
  The logic lives in `personalize.py`.

Needs `datasets/music4all`, `datasets/music4all-onion` and the `datasets/cache` split files.
