import unittest

import pandas as pd

from presentation_demo import PresentationState


class PresentationDemoTests(unittest.TestCase):
    def setUp(self):
        self.tracks = [(f"Song {index}", f"Artist {index}") for index in range(5)]
        catalog = pd.DataFrame([
            {
                "song": title,
                "artist": artist,
                "primary_genre": "pop" if index % 2 == 0 else "rock",
            }
            for index, (title, artist) in enumerate(self.tracks)
        ])
        self.state = PresentationState(catalog, self.tracks)

    def test_demo_advances_ordered_history_and_ignores_stale_recommendations(self):
        first = self.state.start_demo()
        self.assertEqual(first["history"][0]["genre"], "pop")
        stale_history = self.state.take_pending_history()

        self.state.next_demo_track()
        self.state.set_recommendations(stale_history, {
            "status": "ok",
            "recommendations": [{"song": "Stale result"}],
        })
        state = self.state.snapshot()
        self.assertEqual(state["status"], "generating")
        self.assertEqual(state["recommendations"], [])

        latest_history = self.state.take_pending_history()
        self.state.set_recommendations(latest_history, {
            "status": "ok",
            "recommendations": [{"song": "Fresh result"}],
        })
        state = self.state.snapshot()
        self.assertEqual(state["status"], "ok")
        self.assertEqual(state["recommendations"][0]["song"], "Fresh result")
        self.assertEqual(state["history"][-1]["genre"], "rock")

    def test_live_mode_records_tracks_and_stop_resets_the_dashboard(self):
        self.state.start_live()
        self.assertTrue(self.state.record_live_track(("Now Playing", "Artist")))
        self.assertFalse(self.state.record_live_track(("Now Playing", "Artist")))
        self.assertEqual(len(self.state.snapshot()["history"]), 1)

        stopped = self.state.stop()
        self.assertEqual(stopped["mode"], "idle")
        self.assertEqual(stopped["history"], [])

    def test_demo_cannot_advance_past_its_final_track(self):
        self.state.start_demo()
        for _ in range(4):
            self.state.next_demo_track()

        with self.assertRaises(ValueError):
            self.state.next_demo_track()


if __name__ == "__main__":
    unittest.main()
