# Music Recommender
Hybrid AI music recommendation system using CNN, content filtering, collaborative filtering, sequential learning, and reinforcement learning.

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

## Setup

Requires Python 3.11+. Run scripts from the repo root.

```bash
pip install -r requirements.txt 
pip install jupyterlab           # only if you don't open notebooks in VS Code
```

## Project layout

### Notebooks

| Path | What it does |
| --- | --- |
| [data/download_music4all_onion.ipynb](data/download_music4all_onion.ipynb) | Downloads and extracts the Music4All-Onion files we use. Run this first. |
| [cnn/cnn_model.ipynb](cnn/cnn_model.ipynb) | Trains the genre-classifier CNN on audio and exports song embeddings. |
| [collaborative_filtering/collaborative_filtering.ipynb](collaborative_filtering/collaborative_filtering.ipynb) | User-based KNN collaborative filtering baseline. |
| [sequential/lstm_sequencing.ipynb](sequential/lstm_sequencing.ipynb) | Next-song LSTM over listening histories. |
| [rlhf/rlhf_feedback_learning.ipynb](rlhf/rlhf_feedback_learning.ipynb) | Preference-based reward learning and feedback re-ranking with simulated users. |
| [HybridSystem.ipynb](HybridSystem.ipynb) | Blends CF, CNN and LSTM scores plus feedback into the final hybrid recommender. |
| [evaluation/multi_seed_evaluation_user_split.ipynb](evaluation/multi_seed_evaluation_user_split.ipynb) | Main multi-seed comparison of all models and ablations (user split). |
| [evaluation/user_split_slice_analysis.ipynb](evaluation/user_split_slice_analysis.ipynb) | Metrics sliced by genre, history length and item popularity. |
| [evaluation/cold_start_evaluation.ipynb](evaluation/cold_start_evaluation.ipynb) | Performance for users with little or no history. |

### Runnable scripts

| Command (from repo root) | What it does |
| --- | --- |
| `streamlit run app.py` | Interactive demo app (recommendations, song playback, like / "A or B?" feedback). |
| `python rlhf/run_policy_gradient.py [--quick]` | Evaluates REINFORCE / PPO re-ranking against the fixed rule; writes results to `rlhf/`. |
| `python rlhf/tune_pairwise_beta.py` | Tunes the feedback strength used by the demo's "A or B?" mode. |
| `python cnn/train_cnn_v2.py` | Retrains the CNN on a larger, broader song sample; writes to `cnn/v2/`. |
| `python cnn/cnn_recommendaion_test.py` | Audio-CNN recommendation test with duplicate-audio leakage control. |
| `python cnn/improved_recommendations.py` | CNN recommendations improved with tag/genre/year filtering. |
| `python music_watcher.py` | Prints hybrid recommendations when the now-playing track changes (Windows only). |
| `python charts.py` | Regenerates report charts from the evaluation results. |
| `python -m pytest tests/` | Unit tests for the hybrid model, personalization and music watcher (needs `pip install pytest`). |

### Library modules (imported, not run directly)

| Path | What it does |
| --- | --- |
| [hybrid_model.py](hybrid_model.py) | Leakage-aware CF + CNN + LSTM blend with feedback reward re-ranking. |
| [personalize.py](personalize.py) | Personalised recommendations for the demo, built on `hybrid_model.py`. |
| [evaluation/eval_lib.py](evaluation/eval_lib.py) | Shared data split, metrics and protocol for every evaluation. |
| [collaborative_filtering/cf_model.py](collaborative_filtering/cf_model.py) | User-KNN CF model. |
| [sequential/lstm_model.py](sequential/lstm_model.py) | LSTM model. |
| [rlhf/rlhf_lib.py](rlhf/rlhf_lib.py), [rlhf/policy_gradient.py](rlhf/policy_gradient.py) | Reward model, simulated users, and policy-gradient (REINFORCE/PPO) re-ranker. |

### Folders

| Folder | Contents |
| --- | --- |
| `data/` | Notebook for downloading datasets |
| `cnn/` | CNN audio model, embeddings, similarity matrix, and song catalog. |
| `collaborative_filtering/` | Collaborative filtering |
| `evaluation/` | Evaluation metrics for each baseline & model (`results/` subdirectory holds CSVs and plots) |
| `rlhf/` | RLHF / feedback-based reranking |
| `sequential/` | LSTM sequence modeling |
| `models/` | Saved LSTM models used by the demo |
| `tests/` | Unit tests |
| `docs/` | Proposal, feedback, architecture diagram |
