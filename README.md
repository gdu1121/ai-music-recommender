# ai-music-recommender
Hybrid AI music recommendation system using CNN, content filtering, collaborative filtering, sequential learning, and reinforcement learning.

## Improved Recommendations

Run the recommendation test from the project directory:

```powershell
python improved_recommendations.py
```

The ranking filters for dance/electronic-style tags, excludes the source artist,
then combines:

- 65% normalized Spotify audio-feature closeness (danceability, energy,
  valence, tempo, and duration)
- 35% overlap between dataset tags and genres

The script does not use CNN embedding similarity because the saved embeddings
produced near-identical scores for unrelated songs.
