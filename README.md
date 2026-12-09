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

## CNN + LSTM + RLHF hybrid

Open [HybridSystem.ipynb](HybridSystem.ipynb) from the project directory to run
the hybrid temporal evaluation. It combines precomputed CNN audio embeddings,
a next-item LSTM initialized from the CNN vectors, and the pointwise feedback
reward model in `rlhf/rlhf_lib.py`. The notebook's default history path is
`datasets/music4all/listening_history.csv`; change `HISTORY_PATH` if your
Music4All copy is elsewhere. The CNN embedding files must be present in `cnn/`.

The evaluator chooses its candidate catalog from training events only, uses
chronological 70/10/20 user-history splits, and divides validation events into
separate subsets for blend tuning, simulated reward feedback, and RLHF-strength
tuning. It fits on train + validation before evaluating the test split once.
The RLHF component models offline pointwise feedback; it is not policy-gradient
RL or live-user feedback. Since the history contains no explicit dislikes, the
reward model treats unobserved candidates as implicit negatives.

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
songs, and prints hybrid suggestions when playback changes. Its initial CNN/LSTM
blend is 50/50. Use `--history-path` if your Music4All files are not at the
default sibling location; `--poll-seconds`, `--recommendations`, and `--epochs`
can adjust polling, output size, and model training. Stop it with Ctrl+C.

## Presentation demo

Start the local dashboard from the project directory:

```powershell
python presentation_demo.py --epochs 1 --open-browser
```

Choose **Start presentation demo**, then advance the five catalog tracks with
**Next demo track** to demonstrate the changing genre sequence and ranked
recommendations. The demo scores the complete five-track sequence after it has
been built. On first startup, it initializes TensorFlow before opening the
dashboard. **Connect live player** switches to Windows media-session playback;
the browser polls the dashboard while the model scores in the background. Open
`http://127.0.0.1:8765` if the browser does not open automatically. Stop the
local server with Ctrl+C in its terminal.

Run the focused leakage and sequence tests from this directory:

```powershell
python -m unittest discover -s tests -p test_hybrid_model.py
python -m unittest discover -s tests -p test_music_watcher.py
python -m unittest discover -s tests -p test_presentation_demo.py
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

## Demo app

```bash
streamlit run app.py
```

- **Find similar songs**: seed-song recommender from `cnn/improved_recommendations.py`.
- **Your taste profile**: pick songs you like, get recommendations from the team's hybrid
  (`hybrid_model.py`: CNN embeddings + CNN-initialised LSTM, as in `HybridSystem.ipynb`), then give feedback
  (A-or-B pairs via `rlhf/rlhf_lib.py`'s Bradley-Terry model, or likes via the team's pointwise reward model). The glue lives in `personalize.py`.
  The first load trains the LSTM (about 20 seconds).

Needs the Music4All dataset in `datasets/music4all` (see Datasets above): `id_metadata.csv`, `id_tags.csv`,
`id_information.csv`, `listening_history.csv`, and `audios/` for the play buttons. 
