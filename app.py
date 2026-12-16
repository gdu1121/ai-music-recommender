"""Streamlit demo for the AI music recommender.

Run from the repo root:  streamlit run app.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "cnn"))
import improved_recommendations as ir  # noqa: E402
import personalize as P  # noqa: E402

sys.path.insert(0, str(ROOT))
from collaborative_filtering.cf_model import cf_fit  # noqa: E402
from evaluation import eval_lib as ev  # noqa: E402
from sequential.lstm_model import lstm_fit  # noqa: E402


AUDIO_DIR = ROOT / "datasets" / "music4all" / "audios"
EXAMPLE_IDS = {
    "Dance-pop example": "cdU4raLxkAChxEE4",
}
# Example profile: four artists from different genres, so the recommendations stay varied.
EXAMPLE_SONGS = [
    "Arctic Monkeys - Fluorescent Adolescent",
    "Daft Punk - One More Time",
    "Eminem - Not Afraid",
    "Fleetwood Mac - Landslide",
]
MODES = {"A or B?": "pairwise", "Like": "pointwise"}
BETAS = {"pairwise": P.BETA_PAIRS, "pointwise": P.BETA}
SHOW_TOP = 10

st.set_page_config(page_title="AI Music Recommender demo", page_icon=":material/music_note:", layout="wide")


# --------------------------------------------------------------------------- cached loaders

@st.cache_resource(show_spinner="Loading song catalog...")
def load_songs() -> pd.DataFrame:
    """Load the catalog once and make recommend_hybrid reuse it on every call."""
    songs = ir._load_catalog()
    ir._load_catalog = lambda: songs  # avoid re-reading CSVs per click
    return songs


@st.cache_data(show_spinner=False, max_entries=256)
def recommend(song_id: str, top_n: int):
    return ir.recommend_hybrid(song_id, top_n=top_n)


@st.cache_resource(show_spinner="Loading the model...")
def load_model() -> P.Model:
    m = P.load_model()
    id_to_name = {}
    for csv_file in [ROOT / "datasets" / "music4all" / "id_information.csv", ROOT / "cnn" / "processed_music_data.csv"]:
        sep = "\t" if csv_file.name == "id_information.csv" else ","
        meta = pd.read_csv(csv_file, sep=sep, usecols=["id", "artist", "song"]).dropna(subset=["id", "song"])
        for r in meta.itertuples(index=False):
            id_to_name.setdefault(str(r.id), f"{r.artist} - {r.song}")
    m.names = [id_to_name.get(str(tid), str(name)) for tid, name in zip(m.ids, m.names)]
    return m



@st.cache_data(show_spinner=False, max_entries=64)
def profile_for(_model: P.Model, picks: tuple[int, ...]) -> P.Profile:
    return P.build_profile(_model, list(picks))

def _load_cnn_vectors(item_ids: list[str]) -> tuple[np.ndarray | None, str]:
    """Return L2-normalized CNN embeddings aligned to item_ids, plus status note."""
    try:
        emb = ev.load_cnn(item_ids)
        norms = np.linalg.norm(emb, axis=1, keepdims=True) + 1e-8
        return (emb / norms).astype(np.float32), "cnn/full_catalog_embeddings.npy"
    except Exception:
        pass

    cnn_dir = ROOT / "cnn"
    emb_path = cnn_dir / "cnn_embeddings.npy"
    if emb_path.exists():
        raw = np.load(emb_path).astype(np.float32)
        for id_name in ("cnn_embedding_ids.npy", "song_ids.npy", "ids.npy"):
            id_path = cnn_dir / id_name
            if id_path.exists():
                ids = [str(x) for x in np.load(id_path, allow_pickle=True).tolist()]
                pos = {tid: i for i, tid in enumerate(ids)}
                out = np.zeros((len(item_ids), raw.shape[1]), dtype=np.float32)
                matched = 0
                for row_i, tid in enumerate(item_ids):
                    if str(tid) in pos:
                        out[row_i] = raw[pos[str(tid)]]
                        matched += 1
                if matched > 0:
                    norms = np.linalg.norm(out, axis=1, keepdims=True) + 1e-8
                    return out / norms, f"cnn/cnn_embeddings.npy ({matched} matched)"
    return None, "missing"


def _score_cnn(history: list[int], cnn_emb: np.ndarray | None, n_items: int) -> np.ndarray:
    if cnn_emb is None or not history:
        return np.zeros(n_items, dtype=np.float32)
    user_vec = cnn_emb[history].mean(axis=0)
    user_vec = user_vec / (np.linalg.norm(user_vec) + 1e-8)
    return (cnn_emb @ user_vec).astype(np.float32)


@st.cache_resource(show_spinner="Fitting CF, LSTM & CNN...")
def load_cf_lstm_models():
    id_to_name = {}
    for csv_file in [ROOT / "datasets" / "music4all" / "id_information.csv", ROOT / "cnn" / "processed_music_data.csv"]:
        sep = "\t" if csv_file.name == "id_information.csv" else ","
        meta = pd.read_csv(csv_file, sep=sep, usecols=["id", "artist", "song"]).dropna(subset=["id", "song"])
        for r in meta.itertuples(index=False):
            id_to_name.setdefault(str(r.id), f"{r.artist} - {r.song}")

    data, data_source = P.load_training_data()
    trainval_hist = data.fit_stage("test")  # train + val users' full histories (stage("test") is the held-out query users)
    names = [id_to_name.get(str(tid), str(tid)) for tid in data.items]
    cf_scorer = cf_fit(trainval_hist, data.n_items, top_k=30)
    # Persist the trained LSTM on disk so it survives app restarts (delete the file to retrain).
    lstm_path = ROOT / "models" / f"app_lstm_{data.n_items}items_{len(trainval_hist)}users_e8_s0.keras"
    lstm_scorer = lstm_fit(trainval_hist, data.n_items, seq_len=8, epochs=8, seed=0, cache_path=str(lstm_path))
    cnn_emb, cnn_source = _load_cnn_vectors([str(tid) for tid in data.items])
    ids = [str(tid) for tid in data.items]
    return data.n_items, names, cf_scorer, lstm_scorer, cnn_emb, cnn_source, data_source, ids


def _minmax(x: np.ndarray) -> np.ndarray:
    lo, hi = float(np.min(x)), float(np.max(x))
    return (x - lo) / (hi - lo + 1e-8)




# --------------------------------------------------------------------------- feedback state

def reset_feedback():
    st.session_state.fb_liked = []      # item ids liked in "Like" mode
    st.session_state.fb_pairs = []      # (winner item, loser item) in "A or B?" mode
    st.session_state.fb_pair = None     # the A/B question currently shown
    st.session_state.fb_asked = set()
    st.session_state.fb_skips = 0


def use_example_profile(model):
    st.session_state.picks = [n for n in EXAMPLE_SONGS if n in model.names]
    reset_feedback()


def answer_pair(winner: int, loser: int):
    st.session_state.fb_pairs.append((winner, loser))
    st.session_state.fb_asked.add((min(winner, loser), max(winner, loser)))
    st.session_state.fb_pair = None


def skip_pair(a: int, b: int):
    st.session_state.fb_asked.add((min(a, b), max(a, b)))
    st.session_state.fb_skips += 1
    st.session_state.fb_pair = None


def play(item_id: str, name: str):
    st.session_state.now_playing = (item_id, name)


def play_cf(item_id: str, name: str):
    st.session_state.cf_now_playing = (item_id, name)


def toggle_like(item: int):
    liked = st.session_state.fb_liked
    if item in liked:
        liked.remove(item)
    else:
        liked.append(item)


if "fb_liked" not in st.session_state:
    reset_feedback()
st.session_state.setdefault("seed_id", next(iter(EXAMPLE_IDS.values())))


# --------------------------------------------------------------------------- page

st.title("AI music recommender")
tab1, tab2, tab3 = st.tabs(
    ["Find similar songs", "Your taste profile", "CF, LSTM, CNN & Hybrid"],
    on_change="rerun",
    key="section",
)


if tab1.open:
    with tab1:
        try:
            songs = load_songs()
        except FileNotFoundError as e:
            st.info(
                f"Local Music4All catalog not found ({e.filename}). "
                "Switch to the **CF, LSTM & Hybrid** tab to test with Music4All-Onion."
            )
            st.stop()
        labels = songs.apply(lambda r: f"{r['artist']} – {r['song']}", axis=1)
        label_to_id = dict(zip(labels, songs["id"]))
        id_to_label = dict(zip(songs["id"], labels))
        st.caption(
            "Pick a seed song. Candidates are filtered to dance/electronic styles, the seed's "
            "artist is excluded, and songs are ranked by 65% audio-feature closeness + 35% tag overlap."
        )

        c1, c2 = st.columns([3, 1])
        with c2:
            top_n = st.slider("Recommendations", 5, 20, 10)
            for name, sid in EXAMPLE_IDS.items():
                if sid in id_to_label and st.button(name):
                    st.session_state.seed_id = sid
        with c1:
            options = sorted(label_to_id)
            current = id_to_label.get(st.session_state.seed_id, options[0])
            choice = st.selectbox("Seed song", options, index=options.index(current))
            st.session_state.seed_id = label_to_id[choice]

        seed_id = st.session_state.seed_id
        try:
            target, recs = recommend(seed_id, top_n)
        except ValueError as e:
            st.warning(str(e))
            st.stop()

        st.subheader(f"Seed: {target['artist']} – {target['song']}")
        st.write(f"**Genres:** {target['genres']}  \n**Tags:** {target['tags']}")
        audio = AUDIO_DIR / f"{seed_id}.mp3"
        if audio.exists():
            st.audio(str(audio), alt=f"Preview of {target['song']} by {target['artist']}")

        recs = recs.copy()
        recs.insert(0, "rank", range(1, len(recs) + 1))
        st.dataframe(
            recs[["rank", "artist", "song", "genres", "recommendation_score",
                  "audio_feature_similarity", "tag_similarity"]],
            hide_index=True,
            width="stretch",
            alt=f"Top {len(recs)} songs similar to {target['song']}, ranked by recommendation score",
        )

        st.markdown("**Why these songs?** Weighted score contribution per result")
        chart = pd.DataFrame(
            {
                "Audio features (65%)": 0.65 * recs["audio_feature_similarity"],
                "Tags/genres (35%)": 0.35 * recs["tag_similarity"],
            }
        )
        chart.index = [f"{r}. {s}" for r, s in zip(recs["rank"], recs["song"])]
        st.bar_chart(
            chart,
            horizontal=True,
            alt="Stacked bars splitting each recommendation's score into audio-feature and tag contributions",
        )

        with st.expander("Hear a recommendation"):
            pick = st.selectbox("Song", recs["song"] + " – " + recs["artist"], key="rec_pick")
            rid = recs.loc[(recs["song"] + " – " + recs["artist"]) == pick, "id"].iloc[0]
            path = AUDIO_DIR / f"{rid}.mp3"
            if path.exists():
                st.audio(str(path), alt=f"Preview of {pick}")
            else:
                st.info("Audio file not found locally.")

if tab2.open:
    with tab2:
        model = load_model()
        named_first = sorted(
            range(len(model.names)),
            key=lambda i: (model.names[i] == str(model.ids[i]), model.names[i].lower()),
        )
        name_to_idx = {model.names[i]: i for i in named_first}

        st.caption(f"Training data: {model.data_source}.")
        st.caption(
            "Pick a few songs you like. The team's hybrid (user-based collaborative filtering, CNN "
            "audio embeddings, and a next-song LSTM) ranks every other song with component weights "
            "tuned on validation users. Then choose between pairs or like songs; a reward model learns "
            "from your answers and re-ranks the results."
        )

        c1, c2 = st.columns([4, 1], vertical_alignment="bottom")
        with c1:
            chosen = st.multiselect(
                "Songs you like (order matters)",
                list(name_to_idx),
                key="picks",
                max_selections=10,
                on_change=reset_feedback,
                placeholder="Search for songs...",
            )
        with c2:
            st.button("Use an example", on_click=use_example_profile, args=(model,), width="stretch")

        if len(chosen) < 2:
            st.info("Pick at least two songs, or use the example profile.", icon=":material/queue_music:")
            st.stop()

        picks = [name_to_idx[n] for n in chosen]
        profile = profile_for(model, tuple(picks))

        cc1, cc2 = st.columns([2, 2])
        with cc1:
            mode = st.segmented_control(
                "Feedback type", list(MODES), default="A or B?", key="mode", on_change=reset_feedback
            )
        condition = MODES[mode or "A or B?"]
        with cc2:
            beta = st.slider(
                "Feedback strength",
                0.0, 2.0, BETAS[condition], 0.01,
                key=f"beta_{condition}",
                help=f"Default {BETAS[condition]}. Higher values let your answers reshuffle the list "
                "more; lower values keep the base hybrid ranking dominant.",
            )

        with cc2:
            max_per_artist = st.slider(
                "Max songs per artist", 1, 10, 2,
                help="The model tends to fill the list with other songs by the artists you picked. "
                "This caps how many slots one artist can take; extra songs move down the list, "
                "none are removed. Set to 10 for the raw ranking.",
            )

        liked = [i for i in st.session_state.fb_liked if i not in picks]
        pairs = [(w, l) for w, l in st.session_state.fb_pairs if w not in picks and l not in picks]
        if condition == "pairwise":
            order, feedback = P.rerank_pairs(profile, pairs, beta)
            n_answers = len(pairs)
        else:
            order, feedback = P.rerank_likes(profile, liked, beta)
            n_answers = len(liked)
        has_name = {i for i, (tid, nm) in enumerate(zip(model.ids, model.names)) if nm != str(tid)}
        if has_name:
            order = np.array([i for i in order if int(i) in has_name], dtype=order.dtype)
            base_order = np.array([i for i in profile.order if int(i) in has_name], dtype=profile.order.dtype)
        else:
            base_order = profile.order
        order = P.diversify(order, model.names, max_per_artist)
        initial_order = P.diversify(base_order, model.names, max_per_artist)

        order = P.diversify(order, model.names, max_per_artist)
        initial_order = P.diversify(base_order, model.names, max_per_artist)
        initial_rank = np.empty(model.n_items, dtype=int)
        initial_rank[initial_order] = np.arange(len(initial_order))


        now = st.session_state.get("now_playing")
        if now:
            audio_path = AUDIO_DIR / f"{now[0]}.mp3"
            if audio_path.exists():
                st.caption(f"Now playing: {now[1]}")
                st.audio(str(audio_path), autoplay=True, alt=f"Preview of {now[1]}")
            else:
                st.warning(f"Audio file for {now[1]} not found locally.")

        def play_button(item: int, key: str):
            st.button("", icon=":material/play_arrow:", key=key, on_click=play,
                      args=(model.ids[item], model.names[item]), help="Play preview")

        left, right = st.columns([1, 1], gap="large")

        with left:
            st.subheader("Your recommendations")
            st.caption(f"{n_answers} answer{'' if n_answers == 1 else 's'} so far.")
            top = order[:SHOW_TOP]
            for rank, item in enumerate(top, start=1):
                item = int(item)
                moved = int(initial_rank[item]) + 1 - rank
                move = f"up {moved}" if moved > 0 else f"down {-moved}" if moved < 0 else "same"
                row = st.columns([0.6, 0.8, 5, 1.6, 0.8] if condition == "pointwise" else [0.6, 0.8, 5, 1.6],
                                 vertical_alignment="center")
                row[0].write(f"**{rank}**")
                with row[1]:
                    play_button(item, f"play_{item}")
                row[2].write(model.names[item])
                row[3].caption(move)
                if condition == "pointwise":
                    row[4].button("", icon=":material/thumb_up:", key=f"like_{item}", on_click=toggle_like,
                                  args=(item,), type="primary" if item in liked else "secondary",
                                  help="Like (click again to undo)")

        with right:
            if condition == "pairwise":
                st.subheader("Which would you rather hear?")
                if st.session_state.fb_pair is None:
                    rng = np.random.default_rng(len(st.session_state.fb_asked) + st.session_state.fb_skips)
                    st.session_state.fb_pair = P.pick_pair(order, st.session_state.fb_asked, rng)
                pair = st.session_state.fb_pair
                if pair is None:
                    st.info("No more new pairs to ask.")
                else:
                    a, b = pair
                    for tag, x, y, icon in (("a", a, b, "looks_one"), ("b", b, a, "looks_two")):
                        pc = st.columns([1, 6], vertical_alignment="center")
                        with pc[0]:
                            play_button(x, f"pair_play_{tag}")
                        pc[1].button(model.names[x], key=f"pair_{tag}", on_click=answer_pair,
                                     args=(x, y), icon=f":material/{icon}:", width="stretch")
                    st.button("Skip this pair", key="pair_skip", on_click=skip_pair, args=(a, b),
                              type="tertiary")
            else:
                st.subheader("Like songs")
                st.caption("Click the thumb next to songs you like. The reward model treats them as positives "
                           "and the other top candidates as implicit negatives.")
            st.button("Start over", on_click=reset_feedback, icon=":material/restart_alt:")

        st.markdown("**Why these songs?** Score contribution per result")
        contrib = pd.DataFrame(
            {
                **{f"{n} ({w:.0%})": w * profile.comps[n][top]
                   for n, w in model.weights.items() if w > 0},
                "Your feedback": feedback[top],
            }
        )
        contrib.index = [f"{r}. {model.names[i]}" for r, i in enumerate(top, start=1)]
        st.bar_chart(
            contrib,
            horizontal=True,
            alt="Stacked bars showing how each model component and your feedback contribute to the score "
            "of the top recommendations",
        )
        st.caption(
            "Caution: in offline tests, feedback gave little or no ranking gain with this model. Like mode scored "
            "below the LSTM alone in HybridSystem.ipynb (NDCG@10 0.0845 vs 0.0974); A-or-B at its tuned strength "
            "was not significantly better on test users (see rlhf/pairwise_beta_tuning.csv)."
        )

if tab3.open:
    with tab3:
        try:
            n_items, names, cf_scorer, lstm_scorer, cnn_emb, cnn_source, data_source, item_ids = load_cf_lstm_models()
        except Exception as e:
            st.warning(f"Could not load CF/LSTM/CNN models locally: {e}")
            st.stop()

        name_to_item = {n: i for i, n in enumerate(names)}
        st.caption(f"Training data: {data_source}")
        st.caption(
            "Pick songs in listening order. Score unheard candidates with Collaborative Filtering, "
            "the Keras LSTM, the audio CNN, or their 3-way normalized hybrid blend."
        )
        if cnn_emb is None:
            st.info(
                "Local CNN embedding file not found (`cnn/full_catalog_embeddings.npy`). "
                "CNN scores default to 0 on this machine until generated."
            )

        engine = st.segmented_control(
            "Model",
            ["Collaborative Filtering", "LSTM", "CNN", "Hybrid (CF + LSTM + CNN)"],
            default="Hybrid (CF + LSTM + CNN)",
            key="cf_lstm_engine",
        )

        if (engine or "Hybrid (CF + LSTM + CNN)") == "Hybrid (CF + LSTM + CNN)":
            w1, w2, w3 = st.columns(3)
            raw_cf = w1.slider("CF weight", 0.0, 1.0, 0.34, 0.01)
            raw_lstm = w2.slider("LSTM weight", 0.0, 1.0, 0.33, 0.01)
            raw_cnn = w3.slider("CNN weight", 0.0, 1.0, 0.33, 0.01)
            total_w = raw_cf + raw_lstm + raw_cnn
            if total_w == 0:
                w_cf, w_lstm, w_cnn = 1 / 3, 1 / 3, 1 / 3
            else:
                w_cf, w_lstm, w_cnn = raw_cf / total_w, raw_lstm / total_w, raw_cnn / total_w
        elif engine == "Collaborative Filtering":
            w_cf, w_lstm, w_cnn = 1.0, 0.0, 0.0
        elif engine == "LSTM":
            w_cf, w_lstm, w_cnn = 0.0, 1.0, 0.0
        else:
            w_cf, w_lstm, w_cnn = 0.0, 0.0, 1.0

        default_picks = [n for n in EXAMPLE_SONGS if n in name_to_item]
        selected = st.multiselect(
            "Songs you like (oldest to newest)",
            options=sorted(name_to_item),
            default=default_picks,
            max_selections=10,
            key="cf_lstm_picks",
            placeholder="Search for songs...",
        )

        if len(selected) < 2:
            st.info("Pick at least two songs to score.", icon=":material/queue_music:")
            st.stop()

        history = [name_to_item[n] for n in selected]
        cf_scores = _minmax(cf_scorer(history))
        lstm_scores = _minmax(lstm_scorer(history))
        cnn_scores = _minmax(_score_cnn(history, cnn_emb, n_items))

        final_scores = w_cf * cf_scores + w_lstm * lstm_scores + w_cnn * cnn_scores
        final_scores[history] = -np.inf

        top_idx = np.argsort(final_scores)[::-1][:SHOW_TOP]
        out = pd.DataFrame(
            {
                "rank": range(1, len(top_idx) + 1),
                "song": [names[i] for i in top_idx],
                "score": [round(float(final_scores[i]), 4) for i in top_idx],
                "cf_score": [round(float(cf_scores[i]), 4) for i in top_idx],
                "lstm_score": [round(float(lstm_scores[i]), 4) for i in top_idx],
                "cnn_score": [round(float(cnn_scores[i]), 4) for i in top_idx],
            }
        )

        now = st.session_state.get("cf_now_playing")
        if now:
            audio_path = AUDIO_DIR / f"{now[0]}.mp3"
            if audio_path.exists():
                st.caption(f"Now playing: {now[1]}")
                st.audio(str(audio_path), autoplay=True, alt=f"Preview of {now[1]}")
            else:
                st.warning(f"Audio file for {now[1]} not found locally.")

        widths = [0.6, 0.8, 5, 1, 1, 1, 1]
        head = st.columns(widths, vertical_alignment="center")
        for col, label in zip(head, ["#", "", "Song", "Score", "CF", "LSTM", "CNN"]):
            col.caption(label)
        for r in out.itertuples(index=False):
            item = int(top_idx[r.rank - 1])
            row = st.columns(widths, vertical_alignment="center")
            row[0].write(f"**{r.rank}**")
            with row[1]:
                st.button("", icon=":material/play_arrow:", key=f"cf_play_{item}", on_click=play_cf,
                          args=(item_ids[item], names[item]), help="Play preview")
            row[2].write(r.song)
            row[3].write(f"{r.score:.3f}")
            row[4].caption(f"{r.cf_score:.3f}")
            row[5].caption(f"{r.lstm_score:.3f}")
            row[6].caption(f"{r.cnn_score:.3f}")

        st.markdown("**Why these songs?** Weighted score contribution per result")
        contrib = pd.DataFrame(
            {
                f"CF ({w_cf:.0%})": w_cf * cf_scores[top_idx],
                f"LSTM ({w_lstm:.0%})": w_lstm * lstm_scores[top_idx],
                f"CNN ({w_cnn:.0%})": w_cnn * cnn_scores[top_idx],
            }
        )
        contrib.index = [f"{r}. {names[i]}" for r, i in enumerate(top_idx, start=1)]
        st.bar_chart(contrib, horizontal=True)


