import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

import hybrid_model
import personalize
from evaluation import eval_lib as ev


class PersonalizeTests(unittest.TestCase):
    def test_load_model_fits_and_tunes_cf_cnn_and_lstm(self):
        data = ev.Dataset(
            items=["a", "b", "c"],
            users=["user"],
            train=[[0, 1]],
            val=[[2, 0, 1]],
            test=[[2]],
            config={},
        )
        matrices = {
            name: np.zeros((1, 3), dtype=np.float32)
            for name in ("CF", "CNN", "LSTM")
        }

        def fake_fit(histories, n_items):
            return lambda history: np.zeros(n_items, dtype=np.float32)

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        with (
            patch.object(personalize, "WEIGHTS_PATH", Path(tmp.name) / "weights.json"),
            patch.object(
                personalize,
                "load_training_data",
                return_value=(data, "test dataset"),
            ),
            patch.object(personalize.ev, "load_cnn", return_value=np.zeros((3, 2))),
            patch.object(personalize.ev, "audio_fit", return_value=fake_fit),
            patch.object(personalize.H, "cf_fit", side_effect=fake_fit) as cf_fit,
            patch.object(personalize.H, "lstm_fit", return_value=fake_fit),
            patch.object(personalize.ev, "component_matrices", return_value=matrices) as components,
            patch.object(
                personalize.H,
                "_tune_weights",
                return_value=({"CF": 0.2, "CNN": 0.3, "LSTM": 0.5}, None),
            ) as tune,
            patch.object(personalize.H, "load_track_names", return_value=data.items),
        ):
            model = personalize.load_model()

        self.assertEqual(set(model.scorers), {"CF", "CNN", "LSTM"})
        self.assertEqual(model.weights, {"CF": 0.2, "CNN": 0.3, "LSTM": 0.5})
        self.assertEqual(set(components.call_args.args[0]), {"CF", "CNN", "LSTM"})
        tune.assert_called_once()
        cf_fit.assert_called_once_with(data.fit_stage("test"), data.n_items)

    def test_loads_music4all_history_when_onion_data_is_missing(self):
        data = object()
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            with (
                patch.object(
                    personalize, "ONION_HISTORY_PATH", temp_path / "userid_trackid_timestamp.tsv"
                ),
                patch.object(
                    personalize, "ONION_LISTENS_CACHE_PATH", temp_path / "missing-cache.pkl"
                ),
                patch.object(personalize.H, "load_dataset", return_value=data) as load_dataset,
            ):
                loaded, source = personalize.load_training_data()

        self.assertIs(loaded, data)
        self.assertEqual(source, "Music4All listening_history.csv fallback")
        load_dataset.assert_called_once_with(
            n_users=personalize.FALLBACK_N_USERS,
            n_items=personalize.FALLBACK_N_ITEMS,
            seed=personalize.DATA_SEED,
        )

    def test_pairwise_feedback_learns_from_cf_component_features(self):
        model = personalize.Model(
            names=["picked", "cf-favorite", "user-favorite"],
            ids=["picked", "cf-favorite", "user-favorite"],
            scorers={
                "CF": lambda history: np.array([0.0, 1.0, 0.0]),
                "CNN": lambda history: np.zeros(3),
                "LSTM": lambda history: np.array([0.0, 0.0, 1.0]),
            },
            histories=[[0]],
            weights={"CF": 0.8, "CNN": 0.0, "LSTM": 0.2},
        )

        profile = personalize.build_profile(model, [0])
        order, feedback = personalize.rerank_pairs(profile, [(2, 1)], beta=2.0)

        self.assertIn("CF", profile.comps)
        self.assertEqual(profile.features.shape[1], 4)
        self.assertGreater(profile.base[1], profile.base[2])
        self.assertGreater(feedback[2], feedback[1])
        self.assertLess(order.tolist().index(2), order.tolist().index(1))

    def test_seed_recommendations_use_cf_scores(self):
        data = ev.Dataset(
            items=["seed", "candidate-a", "candidate-b"],
            users=["user"],
            train=[[1]],
            val=[[2]],
            test=[[0]],
            config={},
        )
        catalog = pd.DataFrame([
            {
                "id": item_id,
                "song": title,
                "artist": artist,
                "release": 2010,
                "primary_genre": "pop",
                "lang": "en",
                "popularity": 50,
                "genres": "pop",
            }
            for item_id, title, artist in (
                ("seed", "Seed Song", "Seed Artist"),
                ("candidate-a", "Candidate A", "Artist A"),
                ("candidate-b", "Candidate B", "Artist B"),
            )
        ])

        with tempfile.TemporaryDirectory() as temp_dir:
            cnn_dir = Path(temp_dir)
            np.save(
                cnn_dir / "full_catalog_embedding_ids.npy",
                np.array(data.items),
            )
            np.save(
                cnn_dir / "full_catalog_embeddings.npy",
                np.eye(data.n_items, dtype=np.float32),
            )
            with (
                patch.object(hybrid_model.ev, "CNN_DIR", cnn_dir),
                patch("hybrid_model.load_catalog_metadata", return_value=catalog),
                patch("hybrid_model.cf_fit", return_value=lambda history: np.array([0, 0, 1])),
                patch("hybrid_model.lstm_fit", return_value=lambda history: np.zeros(3)),
            ):
                results = hybrid_model.recommend_from_seeds(
                    data,
                    [("Seed Song", "Seed Artist")],
                    {"CF": 1.0, "CNN": 0.0, "LSTM": 0.0},
                    n_recommendations=1,
                )

        self.assertEqual(results[0]["status"], "ok")
        self.assertEqual(results[0]["recommendations"][0]["song"], "Candidate B")


if __name__ == "__main__":
    unittest.main()
