"""
Movie Recommendation Service
Positive sentiment → similar highly-rated movies
Negative sentiment → better-rated movies (top picks)
"""

import os
import random
import pandas as pd

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import DATA_DIR

_movies_df = None


def _load():
    global _movies_df
    path = os.path.join(DATA_DIR, "movies.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(
            "Movies dataset not found. Run: python data/prepare_dataset.py"
        )
    _movies_df = pd.read_csv(path)


def recommend(sentiment: str, n: int = 5) -> list[dict]:
    """
    Returns a list of n movie recommendations based on sentiment.
    Positive → random sample from top-rated movies
    Negative → top-rated movies (to suggest better options)
    """
    global _movies_df
    if _movies_df is None:
        _load()

    df = _movies_df.copy()

    if sentiment.lower() == "positive":
        # Recommend similar well-rated movies
        top = df[df["rating"] >= 8.5].sort_values("rating", ascending=False)
        pool = top.to_dict("records")
        picks = random.sample(pool, min(n, len(pool)))
    else:
        # Recommend the absolute best movies
        top = df.sort_values("rating", ascending=False).head(10)
        pool = top.to_dict("records")
        picks = random.sample(pool, min(n, len(pool)))

    return [
        {
            "title":  m["title"],
            "genre":  m["genre"],
            "rating": m["rating"],
        }
        for m in picks
    ]
