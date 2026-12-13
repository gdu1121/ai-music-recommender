"""Local browser demo for live and scripted hybrid music recommendations."""

from __future__ import annotations

import argparse
import asyncio
import copy
import json
import logging
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from evaluation import eval_lib as ev
from hybrid_model import (
    DEFAULT_HISTORY,
    load_catalog_metadata,
    load_user_split_dataset,
    recommend_from_seeds,
)
from music_watcher import (
    RecentPlayback,
    Track,
    connect_to_media_sessions,
    read_playing_track,
    replace_pending_history,
)


ROOT = Path(__file__).resolve().parent
PAGE_PATH = ROOT / "presentation_demo.html"
WEIGHTS = {"CNN": 0.5, "LSTM": 0.5}


def _normalize(value: str) -> str:
    return "".join(character for character in value.casefold() if character.isalnum())


def build_demo_tracks(history_path: Path, limit: int = 5) -> tuple[pd.DataFrame, list[Track]]:
    """Choose real, embedded catalog tracks with a visible genre sequence."""
    catalog = load_catalog_metadata(history_path)
    embedding_ids_path = ROOT / "cnn" / "full_catalog_embedding_ids.npy"
    if not embedding_ids_path.exists():
        raise FileNotFoundError(f"CNN embedding IDs not found: {embedding_ids_path}")
    embedding_ids = set(np.load(embedding_ids_path, allow_pickle=False).tolist())
    valid = catalog[
        catalog["id"].isin(embedding_ids)
        & catalog["lang"].fillna("").str.casefold().eq("en")
        & catalog["primary_genre"].fillna("").ne("")
        & catalog["release"].notna()
        & catalog["artist"].fillna("").ne("")
        & catalog["song"].fillna("").ne("")
    ].sort_values(["popularity", "id"], ascending=[False, True], na_position="last")

    genre_tracks = {
        genre: rows.drop_duplicates("id").to_dict("records")
        for genre, rows in valid.groupby("primary_genre", sort=False)
    }
    genres = [
        genre for genre, tracks in genre_tracks.items()
        if len(tracks) >= (limit + 1) // 2
    ]
    if not genres:
        raise ValueError("The English embedded catalog has too few tracks for demo mode")

    first_genre = genres[0]
    second_genre = next(
        (
            genre for genre, tracks in genre_tracks.items()
            if genre != first_genre and len(tracks) >= limit // 2
        ),
        first_genre if len(genre_tracks[first_genre]) >= limit else None,
    )
    if second_genre is None:
        tracks = valid.drop_duplicates("id").head(limit)
        if len(tracks) < limit:
            raise ValueError("The embedded catalog has too few tracks for demo mode")
        return catalog, [
            (str(row.song), str(row.artist))
            for row in tracks.itertuples(index=False)
        ]
    sequence = [
        first_genre if index % 2 == 0 else second_genre
        for index in range(limit)
    ]
    selected: list[Track] = []
    positions: dict[str, int] = {}
    seen: set[str] = set()
    for genre in sequence:
        tracks = genre_tracks[genre]
        position = positions.get(genre, 0)
        while position < len(tracks) and str(tracks[position]["id"]) in seen:
            position += 1
        if position == len(tracks):
            raise ValueError(f"Not enough unique {genre!r} tracks for demo mode")
        row = tracks[position]
        positions[genre] = position + 1
        seen.add(str(row["id"]))
        selected.append((str(row["song"]), str(row["artist"])))
    return catalog, selected


class PresentationState:
    def __init__(self, catalog: pd.DataFrame, demo_tracks: list[Track]) -> None:
        self._lock = threading.Lock()
        self._recent = RecentPlayback(limit=5)
        self._demo_tracks = demo_tracks
        self._demo_index = -1
        self._pending_history: list[Track] | None = None
        self._genres: dict[tuple[str, str], str] = {}
        for row in catalog.itertuples(index=False):
            if pd.isna(row.song) or pd.isna(row.artist):
                continue
            self._genres[(_normalize(str(row.song)), _normalize(str(row.artist)))] = (
                "" if pd.isna(row.primary_genre) else str(row.primary_genre)
            )
        self._state: dict[str, Any] = {
            "mode": "idle",
            "status": "ready",
            "current": None,
            "history": [],
            "recommendations": [],
            "error": None,
            "demo_index": -1,
            "demo_total": len(demo_tracks),
        }

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return copy.deepcopy(self._state)

    def _track_payload(self, track: Track) -> dict[str, str]:
        title, artist = track
        genre = self._genres.get((_normalize(title), _normalize(artist or "")), "")
        return {
            "title": title,
            "artist": artist or "",
            "genre": genre,
        }

    def _reset_unlocked(self, mode: str, status: str) -> None:
        self._recent = RecentPlayback(limit=5)
        self._pending_history = None
        self._demo_index = -1
        self._state.update({
            "mode": mode,
            "status": status,
            "current": None,
            "history": [],
            "recommendations": [],
            "error": None,
            "demo_index": -1,
        })

    def start_live(self) -> dict[str, Any]:
        with self._lock:
            self._reset_unlocked("live", "waiting_for_playback")
            return copy.deepcopy(self._state)

    def stop(self) -> dict[str, Any]:
        with self._lock:
            self._reset_unlocked("idle", "ready")
            return copy.deepcopy(self._state)

    def start_demo(self) -> dict[str, Any]:
        with self._lock:
            self._reset_unlocked("demo", "ready")
        return self.next_demo_track()

    def next_demo_track(self) -> dict[str, Any]:
        with self._lock:
            if self._state["mode"] != "demo":
                raise ValueError("Start the presentation demo before advancing tracks")
            next_index = self._demo_index + 1
            if next_index >= len(self._demo_tracks):
                raise ValueError("The demo sequence is complete; restart it to play again")
            self._demo_index = next_index
            track = self._demo_tracks[next_index]
            accepted = self._record_unlocked(track)
            if not accepted:
                raise ValueError("The demo sequence contains a repeated track")
            self._state["demo_index"] = self._demo_index
            return copy.deepcopy(self._state)

    def record_live_track(self, track: Track | None) -> bool:
        if track is None:
            return False
        with self._lock:
            if self._state["mode"] != "live":
                return False
            return self._record_unlocked(track)

    def _record_unlocked(self, track: Track) -> bool:
        if not self._recent.record(track):
            return False
        self._state.update({
            "status": "generating",
            "current": self._track_payload(track),
            "history": [self._track_payload(item) for item in self._recent.snapshot()],
            "recommendations": [],
            "error": None,
        })
        self._pending_history = self._recent.snapshot()
        return True

    def take_pending_history(self) -> list[Track] | None:
        with self._lock:
            pending = self._pending_history
            self._pending_history = None
            return pending

    def set_waiting(self) -> None:
        with self._lock:
            if self._state["mode"] == "live" and not self._state["history"]:
                self._state["status"] = "waiting_for_playback"

    def set_collecting(self) -> None:
        with self._lock:
            if self._state["mode"] == "demo":
                self._state["status"] = "collecting"

    def set_error(self, message: str, history: list[Track] | None = None) -> None:
        with self._lock:
            if history is not None and self._recent.snapshot() != history:
                return
            self._state["status"] = "error"
            self._state["error"] = message
            self._state["recommendations"] = []

    def set_recommendations(self, history: list[Track], result: dict[str, Any]) -> None:
        with self._lock:
            if self._recent.snapshot() != history:
                return
            status = str(result.get("status", "unknown"))
            self._state["status"] = status
            self._state["recommendations"] = (
                result.get("recommendations", []) if status == "ok" else []
            )
            self._state["error"] = None


class DemoHTTPServer(ThreadingHTTPServer):
    def __init__(self, address: tuple[str, int], state: PresentationState) -> None:
        self.state = state
        super().__init__(address, DemoRequestHandler)


class DemoRequestHandler(BaseHTTPRequestHandler):
    server: DemoHTTPServer

    def log_message(self, format: str, *args: Any) -> None:
        logging.getLogger(__name__).debug(format, *args)

    def _send(self, payload: dict[str, Any], status: int = 200) -> None:
        content = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def do_GET(self) -> None:
        if self.path == "/":
            content = PAGE_PATH.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)
        elif self.path == "/api/state":
            self._send(self.server.state.snapshot())
        else:
            self.send_error(404)

    def do_POST(self) -> None:
        try:
            if self.path == "/api/demo/start":
                state = self.server.state.start_demo()
            elif self.path == "/api/demo/next":
                state = self.server.state.next_demo_track()
            elif self.path == "/api/live/start":
                state = self.server.state.start_live()
            elif self.path == "/api/stop":
                state = self.server.state.stop()
            else:
                self.send_error(404)
                return
        except ValueError as exc:
            self._send({"error": str(exc)}, status=409)
            return
        self._send(state)


async def recommendation_worker(
    queue: asyncio.Queue[list[Track]],
    state: PresentationState,
    data: Any,
    history_path: Path,
    epochs: int,
    seed: int,
) -> None:
    while True:
        history = await queue.get()
        try:
            try:
                results = await asyncio.to_thread(
                    recommend_from_seeds,
                    data,
                    history,
                    WEIGHTS,
                    history_path=history_path,
                    epochs=epochs,
                    seed=seed,
                )
            except (FileNotFoundError, ImportError, RuntimeError, ValueError) as exc:
                state.set_error(str(exc), history)
                continue
            if results:
                state.set_recommendations(history, results[0])
            else:
                state.set_error("The recommender returned no result.", history)
        finally:
            queue.task_done()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the local hybrid music presentation demo.")
    parser.add_argument("--history-path", type=Path, default=DEFAULT_HISTORY)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--poll-seconds", type=float, default=5)
    parser.add_argument("--users", type=int, default=ev.SHARED_DATA["n_users"])
    parser.add_argument("--items", type=int, default=ev.SHARED_DATA["n_items"])
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--open-browser", action="store_true")
    args = parser.parse_args()
    if args.port < 1 or args.port > 65535:
        parser.error("port must be between 1 and 65535")
    if args.poll_seconds <= 0 or args.users < 1 or args.items < 1 or args.epochs < 1:
        parser.error("poll-seconds, users, items, and epochs must be positive")
    return args


def warm_model_runtime() -> None:
    import tensorflow as tf

    tf.keras.backend.clear_session()


async def serve(args: argparse.Namespace) -> None:
    print("Loading the recommendation catalog and listening histories...")
    catalog, demo_tracks = await asyncio.to_thread(build_demo_tracks, args.history_path)
    data = await asyncio.to_thread(
        load_user_split_dataset,
        n_users=args.users,
        n_items=args.items,
    )
    print("Initializing TensorFlow for the presentation...")
    await asyncio.to_thread(warm_model_runtime)
    state = PresentationState(catalog, demo_tracks)
    server = DemoHTTPServer((args.host, args.port), state)
    server_thread = threading.Thread(target=server.serve_forever, daemon=True)
    server_thread.start()
    url = f"http://{args.host}:{args.port}"
    print(f"Presentation demo ready at {url}")
    if args.open_browser:
        webbrowser.open(url)

    queue: asyncio.Queue[list[Track]] = asyncio.Queue(maxsize=1)
    worker = asyncio.create_task(
        recommendation_worker(queue, state, data, args.history_path, args.epochs, args.seed)
    )
    manager: Any = None
    playing_status: Any = None
    next_poll = 0.0
    try:
        while True:
            pending = state.take_pending_history()
            if pending is not None:
                pending_state = state.snapshot()
                if (
                    pending_state["mode"] == "demo"
                    and len(pending) < pending_state["demo_total"]
                ):
                    state.set_collecting()
                else:
                    replace_pending_history(queue, pending)

            current_state = state.snapshot()
            if worker.done():
                await worker
            if current_state["mode"] == "live" and time.monotonic() >= next_poll:
                try:
                    if manager is None:
                        manager, playing_status = await connect_to_media_sessions()
                    track = await read_playing_track(manager, playing_status)
                except RuntimeError as exc:
                    state.set_error(str(exc))
                else:
                    if track is None:
                        state.set_waiting()
                    else:
                        state.record_live_track(track)
                next_poll = time.monotonic() + args.poll_seconds
            await asyncio.sleep(0.2)
    finally:
        worker.cancel()
        try:
            await worker
        except asyncio.CancelledError:
            pass
        server.shutdown()
        server.server_close()
        await asyncio.to_thread(server_thread.join, 2)


def main() -> None:
    args = parse_args()
    try:
        asyncio.run(serve(args))
    except KeyboardInterrupt:
        print("\nPresentation demo stopped.")


if __name__ == "__main__":
    main()
