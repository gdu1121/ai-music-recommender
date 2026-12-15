# ai-music-recommender
Hybrid AI music recommendation system using CNN, content filtering, collaborative filtering, sequential learning, and reinforcement learning.

## Improved Recommendations

Run the recommendation test from the project directory:

```powershell
python cnn/improved_recommendations.py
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

## CF + CNN + LSTM + RLHF hybrid

Open [HybridSystem.ipynb](HybridSystem.ipynb) from the project directory to run
the hybrid temporal evaluation. The model combines user-based KNN collaborative
filtering, precomputed CNN audio embeddings, and a next-item LSTM initialized
from the CNN vectors. Component weights are tuned on validation histories. Its
offline evaluation uses the pointwise reward model in `rlhf/rlhf_lib.py`; the
interactive taste-profile page also learns from "A or B?" answers with a
pairwise reward model. The notebook's default history path is
`datasets/music4all/listening_history.csv`; change `HISTORY_PATH` if your
Music4All copy is elsewhere. The CNN embedding files must be present in `cnn/`.

The evaluator chooses its candidate catalog from training events only, uses
chronological 70/10/20 user-history splits, and divides validation events into
separate subsets for blend tuning, simulated reward feedback, and RLHF-strength
tuning. It fits on train + validation before evaluating the test split once.
The offline evaluation's RLHF component models pointwise feedback; it is not
policy-gradient RL. Since the history contains no explicit dislikes, the
offline pointwise reward model treats unobserved candidates as implicit
negatives. In the interactive page, pairwise RLHF fits a reward model from the
user's selected winner/loser pairs.

The notebook also runs seed-song recommendations for five example tracks,
filtering by English language, matching primary genre, and a release year within
ten years of the catalog entry. Seed-only requests have no personalized RLHF
feedback. In the current Music4All catalog, "Gentleman" by Shawn Mendes and
"RIP" by Bring Me the Horizon are unavailable; "Take Me Home, Country Roads"
resolves to a 1997 catalog entry, not its original release year.

## Live Windows recommendations

Install the requirements, then run this from the project directory while music
is playing in a Windows media-session-compatible app:

```powershell
python -m pip install -r requirements.txt
python music_watcher.py
```

The watcher polls every five seconds, tracks the latest five distinct consecutive
songs in playback order, and prints hybrid suggestions when playback changes.
Collaborative filtering, CNN, and LSTM scores each contribute one third by
default. CNN scores give the first track 60% of sequence weight; later tracks
share the remaining 40% with increasing recency weights. LSTM scores blend the
first-track score with one from the full ordered history to capture how
listening evolves. Use `--history-path` if your Music4All files are not at the
default sibling location; `--poll-seconds`, `--recommendations`, and `--epochs`
can adjust polling, output size, and model training. Stop it with Ctrl+C.

## Streamlit app

Install the requirements and start the app from the project directory:

```powershell
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

- **Find similar songs**: seed-song recommender from `cnn/improved_recommendations.py`.
- **Your taste profile**: pick songs to build a CF + CNN + LSTM profile, then give
  feedback with "A or B?" comparisons or likes. The pairwise or pointwise reward
  model learns from your feedback and reranks the recommendations.

The first load reads the listening history and trains the profile models; Streamlit
caches them for later interactions. The taste profile and CF/LSTM/CNN tab prefer
the Music4All-Onion shared user split when its timestamp file or sampled-listens
cache is available; otherwise they fall back to
`datasets/music4all/listening_history.csv`. The selected source is shown in the
app. The fallback samples 800 users and selects up to 5,000 training-history
tracks. It requires the Music4All history and catalog metadata under
`datasets/music4all`, CNN embeddings under `cnn/`, and `audios/` for playback
previews.

Run the project tests from this directory:

```powershell
python -m unittest discover -s tests -p "test_*.py"
```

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
