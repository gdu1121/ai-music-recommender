import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

import hybrid_model
from hybrid_model import build_dataset_from_events, build_lstm_examples, recommend_from_seeds


class HybridModelTests(unittest.TestCase):
    def test_weight_tuning_uses_five_percent_validation_steps(self):
        cnn_scores = np.zeros((1, 11), dtype=np.float32)
        lstm_scores = np.zeros((1, 11), dtype=np.float32)
        cnn_scores[0, 1] = 1.0
        lstm_scores[0, 2] = 1.0
        weights, grid = hybrid_model._tune_weights(
            {
                "CNN": cnn_scores,
                "LSTM": lstm_scores,
            },
            histories=[[0]],
            targets=[{1}],
        )

        self.assertEqual(len(grid), 21)
        self.assertGreaterEqual(weights["CNN"], 0.5)
        self.assertAlmostEqual(sum(weights.values()), 1.0)

    def test_temporal_splits_and_catalog_use_training_events_only(self):
        sequences = {
            "u0": [f"s{i:02}" for i in range(40)] + ["future_only"],
            "u1": [f"s{i:02}" for i in range(28, 50)] + [f"s{i:02}" for i in range(18)],
            "u2": [f"s{i:02}" for i in range(32, 50)] + [f"s{i:02}" for i in range(22)],
        }
        rows = [
            {"user": user, "song": song, "timestamp": f"2020-01-{index + 1:02} 12:00"}
            for user, sequence in sequences.items()
            for index, song in enumerate(sequence)
        ]
        data = build_dataset_from_events(
            pd.DataFrame(rows),
            set(song for sequence in sequences.values() for song in sequence),
            n_items=100,
            min_unique=30,
            min_val_targets=3,
        )

        self.assertNotIn("future_only", data.items)
        self.assertEqual(set(data.users), set(sequences))
        for user, train, val, test in zip(data.users, data.train, data.val, data.test):
            self.assertFalse(set(train) & set(val))
            self.assertFalse(set(train) & set(test))
            self.assertFalse(set(val) & set(test))
            self.assertTrue(train)
            self.assertTrue(val)
            self.assertTrue(test)
            actual_sequence = [
                data.items[item] for item in train + val + test
            ]
            expected_sequence = [
                song for song in sequences[user] if song in set(data.items)
            ]
            self.assertEqual(actual_sequence, expected_sequence)

    def test_lstm_examples_are_prefixes_of_supplied_training_history(self):
        inputs, targets = build_lstm_examples([[0, 1, 2, 3]], n_items=4, max_len=3)

        self.assertEqual(inputs.tolist(), [[0, 0, 1], [0, 1, 2], [1, 2, 3]])
        self.assertEqual(targets.tolist(), [1, 2, 3])

    def test_seed_outside_candidate_catalog_uses_its_cnn_embedding(self):
        data = hybrid_model.ev.Dataset(
            items=["candidate"],
            users=["user"],
            train=[[0]],
            val=[[0]],
            test=[[0]],
            config={},
        )
        catalog = pd.DataFrame([
            {
                "id": "seed",
                "song": "Seed Song",
                "artist": "Seed Artist",
                "release": 2010,
                "primary_genre": "pop",
                "lang": "en",
                "popularity": 50,
                "genres": "pop",
            },
            {
                "id": "candidate",
                "song": "Candidate Song",
                "artist": "Candidate Artist",
                "release": 2012,
                "primary_genre": "pop",
                "lang": "en",
                "popularity": 40,
                "genres": "pop",
            },
        ])

        with tempfile.TemporaryDirectory() as temp_dir:
            cnn_dir = Path(temp_dir)
            np.save(cnn_dir / "full_catalog_embedding_ids.npy", np.array(["seed", "candidate"]))
            np.save(
                cnn_dir / "full_catalog_embeddings.npy",
                np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float32),
            )
            with (
                patch.object(hybrid_model.ev, "CNN_DIR", cnn_dir),
                patch("hybrid_model.load_catalog_metadata", return_value=catalog),
                patch("hybrid_model.lstm_fit", return_value=lambda _: np.array([0.5])),
            ):
                results = recommend_from_seeds(
                    data,
                    [("Seed Song", "Seed Artist")],
                    {"CNN": 1.0, "LSTM": 0.0},
                    n_recommendations=1,
                )

        self.assertEqual(results[0]["status"], "ok")
        self.assertEqual(results[0]["recommendations"][0]["song"], "Candidate Song")

    def test_multiple_seeds_emphasize_first_track_and_score_ordered_history(self):
        data = hybrid_model.ev.Dataset(
            items=["candidate-a", "candidate-b"],
            users=["user"],
            train=[[0]],
            val=[[1]],
            test=[[0]],
            config={},
        )
        seed_tracks = [
            {
                "id": f"seed-{index}",
                "song": f"Seed Song {index}",
                "artist": f"Seed Artist {index}",
                "release": 2010,
                "primary_genre": "pop" if index < 2 else "rock",
                "lang": "en",
                "popularity": 50,
                "genres": "pop" if index < 2 else "rock",
            }
            for index in range(5)
        ]
        catalog = pd.DataFrame(seed_tracks + [
            {
                "id": f"candidate-{suffix}",
                "song": f"Candidate {suffix.upper()}",
                "artist": f"Candidate Artist {suffix.upper()}",
                "release": 2010,
                "primary_genre": "rock",
                "lang": "en",
                "popularity": 40,
                "genres": "rock",
            }
            for suffix in ("a", "b")
        ])

        with tempfile.TemporaryDirectory() as temp_dir:
            cnn_dir = Path(temp_dir)
            embedding_ids = ["candidate-a", "candidate-b"] + [
                f"seed-{index}" for index in range(5)
            ]
            np.save(cnn_dir / "full_catalog_embedding_ids.npy", np.array(embedding_ids))
            np.save(
                cnn_dir / "full_catalog_embeddings.npy",
                np.array(
                    [[1.0, 0.0], [0.0, 1.0]]
                    + [[1.0, 0.0]] * 3
                    + [[0.0, 1.0]] * 2,
                    dtype=np.float32,
                ),
            )

            scored_histories = []

            def score_seed(history):
                scored_histories.append(history)
                return np.array([1.0, 0.0] if len(history) == 1 else [0.0, 1.0])

            with (
                patch.object(hybrid_model.ev, "CNN_DIR", cnn_dir),
                patch("hybrid_model.load_catalog_metadata", return_value=catalog),
                patch("hybrid_model.lstm_fit", return_value=score_seed),
            ):
                results = recommend_from_seeds(
                    data,
                    [("Ignored Song", None)] + [
                        (f"Seed Song {index}", f"Seed Artist {index}")
                        for index in range(5)
                    ],
                    {"CNN": 0.5, "LSTM": 0.5},
                    n_recommendations=1,
                )

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["status"], "ok")
        self.assertEqual(len(results[0]["matched_tracks"]), 5)
        self.assertEqual(results[0]["primary_genre"], "rock")
        self.assertEqual(results[0]["recommendations"][0]["song"], "Candidate A")
        self.assertEqual(
            scored_histories,
            [
                [data.n_items],
                [
                    data.n_items,
                    data.n_items + 1,
                    data.n_items + 2,
                    data.n_items + 3,
                    data.n_items + 4,
                ],
            ],
        )


if __name__ == "__main__":
    unittest.main()
