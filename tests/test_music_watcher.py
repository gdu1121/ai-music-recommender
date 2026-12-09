import asyncio
import unittest

from music_watcher import RecentPlayback, replace_pending_history


class MusicWatcherTests(unittest.TestCase):
    def test_recent_playback_deduplicates_poll_results_and_keeps_five(self):
        history = RecentPlayback()
        tracks = [
            ("Song A", "Artist A"),
            ("Song B", "Artist B"),
            ("Song C", "Artist C"),
            ("Song D", "Artist D"),
            ("Song E", "Artist E"),
            ("Song F", "Artist F"),
        ]

        for track in tracks[:2]:
            self.assertTrue(history.record(track))
        self.assertFalse(history.record(("song b", "artist b")))
        for track in tracks[2:]:
            self.assertTrue(history.record(track))
        self.assertFalse(history.record(None))

        self.assertEqual(history.snapshot(), tracks[1:])

    def test_new_playback_snapshot_replaces_stale_pending_snapshot(self):
        async def verify_queue():
            queue = asyncio.Queue(maxsize=1)
            replace_pending_history(queue, [("Old Song", "Old Artist")])
            latest = [("New Song", "New Artist")]
            replace_pending_history(queue, latest)

            self.assertEqual(await queue.get(), latest)
            queue.task_done()

        asyncio.run(verify_queue())


if __name__ == "__main__":
    unittest.main()
