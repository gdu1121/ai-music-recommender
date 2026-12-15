"""Print hybrid recommendations when a Windows media-session track changes."""

from __future__ import annotations

import argparse
import asyncio
from collections import deque
from pathlib import Path
from typing import Any

from evaluation import eval_lib as ev
from hybrid_model import DEFAULT_HISTORY, load_user_split_dataset, recommend_from_seeds


Track = tuple[str, str | None]
DEFAULT_WEIGHTS = {"CF": 1 / 3, "CNN": 1 / 3, "LSTM": 1 / 3}


class RecentPlayback:
    """Keep distinct consecutive tracks in oldest-to-newest order."""

    def __init__(self, limit: int = 5) -> None:
        if limit < 1:
            raise ValueError("limit must be positive")
        self._tracks: deque[Track] = deque(maxlen=limit)
        self._last_key: tuple[str, str] | None = None

    def record(self, track: Track | None) -> bool:
        if track is None:
            return False
        title, artist = track
        key = (title.strip().casefold(), (artist or "").strip().casefold())
        if not key[0] or key == self._last_key:
            return False
        self._last_key = key
        self._tracks.append((title.strip(), artist.strip() if artist else None))
        return True

    def snapshot(self) -> list[Track]:
        return list(self._tracks)


def replace_pending_history(
    queue: asyncio.Queue[list[Track]],
    history: list[Track],
) -> None:
    """Keep only the newest pending snapshot while a recommendation is running."""
    if queue.full():
        queue.get_nowait()
        queue.task_done()
    queue.put_nowait(history)


async def connect_to_media_sessions() -> tuple[Any, Any]:
    try:
        from winrt.windows.media.control import (
            GlobalSystemMediaTransportControlsSessionManager,
            GlobalSystemMediaTransportControlsSessionPlaybackStatus,
        )
    except ImportError as exc:
        raise RuntimeError(
            "Windows media-session support is missing; install project requirements."
        ) from exc

    manager = await GlobalSystemMediaTransportControlsSessionManager.request_async()
    return manager, GlobalSystemMediaTransportControlsSessionPlaybackStatus.PLAYING


async def read_playing_track(manager: Any, playing_status: Any) -> Track | None:
    for session in manager.get_sessions():
        if session.get_playback_info().playback_status != playing_status:
            continue
        properties = await session.try_get_media_properties_async()
        title = (properties.title or "").strip()
        if title:
            artist = (properties.artist or "").strip()
            return title, artist or None
    return None


def print_recommendations(history: list[Track], result: dict) -> None:
    print("\n" + "=" * 60)
    print(f"Suggestions based on {len(history)} recent track(s):")
    for title, artist in history:
        print(f"  {artist + ' - ' if artist else ''}{title}")

    if result.get("status") != "ok":
        print(f"No suggestions: {result.get('status', 'unknown status')}")
        for track in result.get("unmatched_tracks", []):
            print(f"  Not matched: {track['song']} ({track.get('reason', 'not in catalog')})")
        return

    print("\nRecommended:")
    for rank, recommendation in enumerate(result["recommendations"], start=1):
        print(
            f"  {rank}. {recommendation['artist']} - {recommendation['song']} "
            f"({recommendation['release']}, score {recommendation['score']:.3f})"
        )


async def recommendation_worker(
    queue: asyncio.Queue[list[Track]],
    data: Any,
    history_path: Path,
    n_recommendations: int,
    epochs: int,
    seed: int,
) -> None:
    while True:
        history = await queue.get()
        try:
            results = await asyncio.to_thread(
                recommend_from_seeds,
                data,
                history,
                DEFAULT_WEIGHTS,
                history_path=history_path,
                n_recommendations=n_recommendations,
                epochs=epochs,
                seed=seed,
            )
            if results:
                print_recommendations(history, results[0])
        finally:
            queue.task_done()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Watch Windows media sessions and print hybrid music suggestions."
    )
    parser.add_argument("--history-path", type=Path, default=DEFAULT_HISTORY)
    parser.add_argument("--poll-seconds", type=float, default=5)
    parser.add_argument("--users", type=int, default=ev.SHARED_DATA["n_users"])
    parser.add_argument("--items", type=int, default=ev.SHARED_DATA["n_items"])
    parser.add_argument("--recommendations", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.poll_seconds <= 0 or args.users < 1 or args.items < 1:
        parser.error("poll-seconds, users, and items must be positive")
    if args.recommendations < 1 or args.epochs < 1:
        parser.error("recommendations and epochs must be positive")
    return args


async def watch(args: argparse.Namespace) -> None:
    print("Loading listening history and candidate catalog...")
    data = load_user_split_dataset(
        n_users=args.users,
        n_items=args.items,
    )
    manager, playing_status = await connect_to_media_sessions()
    history = RecentPlayback(limit=5)
    recommendation_queue: asyncio.Queue[list[Track]] = asyncio.Queue(maxsize=1)
    worker = asyncio.create_task(
        recommendation_worker(
            recommendation_queue,
            data,
            args.history_path,
            args.recommendations,
            args.epochs,
            args.seed,
        )
    )
    print(f"Watching Windows media sessions every {args.poll_seconds:g} seconds. Press Ctrl+C to stop.")

    try:
        while True:
            if worker.done():
                await worker
            track = await read_playing_track(manager, playing_status)
            if track is not None and history.record(track):
                title, artist = track
                print(f"Now playing: {artist + ' - ' if artist else ''}{title}")
                replace_pending_history(recommendation_queue, history.snapshot())
            await asyncio.sleep(args.poll_seconds)
    finally:
        worker.cancel()
        try:
            await worker
        except asyncio.CancelledError:
            pass


def main() -> None:
    args = parse_args()
    try:
        asyncio.run(watch(args))
    except KeyboardInterrupt:
        print("\nStopped music watcher.")


if __name__ == "__main__":
    main()
