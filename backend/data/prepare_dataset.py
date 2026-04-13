"""
Dataset preparation script.
Downloads IMDB dataset via tensorflow/keras and creates custom
sarcasm + harsh comment datasets.
Run once before training: python data/prepare_dataset.py
"""

import os
import sys
import csv
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import DATA_DIR

# ---------------------------------------------------------------------------
# 1. IMDB dataset (raw text via HuggingFace datasets)
# ---------------------------------------------------------------------------

def prepare_imdb():
    print("[INFO] Loading IMDB dataset (raw text via HuggingFace datasets)...")
    from datasets import load_dataset

    dataset = load_dataset("imdb")

    train_df = pd.DataFrame({
        "text":  dataset["train"]["text"],
        "label": dataset["train"]["label"],
    })
    test_df = pd.DataFrame({
        "text":  dataset["test"]["text"],
        "label": dataset["test"]["label"],
    })

    train_path = os.path.join(DATA_DIR, "imdb_train.csv")
    test_path  = os.path.join(DATA_DIR, "imdb_test.csv")
    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path,  index=False)
    print(f"[OK] IMDB train saved → {train_path}  ({len(train_df)} rows)")
    print(f"[OK] IMDB test  saved → {test_path}   ({len(test_df)} rows)")


# ---------------------------------------------------------------------------
# 2. Custom sarcasm dataset
# ---------------------------------------------------------------------------

SARCASM_SAMPLES = [
    # (text, label)  label: 1=sarcastic, 0=not sarcastic
    ("Oh great, another Monday. Just what I needed.", 1),
    ("Wow, what a fantastic performance. Truly Oscar-worthy.", 1),
    ("Sure, because that always works out perfectly.", 1),
    ("Oh yeah, because I totally have nothing better to do.", 1),
    ("What a surprise! The movie was terrible again.", 1),
    ("Oh brilliant, the hero saves the day. Never seen that before.", 1),
    ("Yeah right, like that plot twist made any sense.", 1),
    ("Oh sure, the acting was just phenomenal. Totally believable.", 1),
    ("Because nothing says great cinema like a two-hour car chase.", 1),
    ("Oh wow, another superhero movie. How original.", 1),
    ("I absolutely loved every single boring minute of it.", 1),
    ("The special effects were so realistic I almost fell asleep.", 1),
    ("Oh fantastic, they ruined another classic. Well done.", 1),
    ("Sure, because the audience really needed that plot hole.", 1),
    ("What a twist! The villain was evil all along. Shocking.", 1),
    ("The movie was genuinely entertaining and well-paced.", 0),
    ("I really enjoyed the storyline and character development.", 0),
    ("The acting was superb and the direction was excellent.", 0),
    ("This film moved me deeply. A must-watch.", 0),
    ("The cinematography was breathtaking throughout.", 0),
    ("I was on the edge of my seat the entire time.", 0),
    ("The script was clever and the dialogue felt natural.", 0),
    ("A heartwarming story that the whole family can enjoy.", 0),
    ("The performances were outstanding across the board.", 0),
    ("I left the theater feeling inspired and uplifted.", 0),
    ("The movie had a slow start but picked up beautifully.", 0),
    ("Brilliant direction and a compelling narrative.", 0),
    ("The soundtrack perfectly complemented every scene.", 0),
    ("A refreshing take on a classic genre.", 0),
    ("The chemistry between the leads was undeniable.", 0),
    ("I was genuinely surprised by the ending.", 0),
    ("The film tackled difficult themes with sensitivity.", 0),
    ("An emotional rollercoaster from start to finish.", 0),
    ("The world-building was immersive and detailed.", 0),
    ("I would highly recommend this to anyone.", 0),
]


def prepare_sarcasm():
    path = os.path.join(DATA_DIR, "sarcasm_dataset.csv")
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["text", "label"])
        writer.writerows(SARCASM_SAMPLES)
    print(f"[OK] Sarcasm dataset saved → {path}  ({len(SARCASM_SAMPLES)} rows)")


# ---------------------------------------------------------------------------
# 3. Custom harsh/toxic comment dataset
# ---------------------------------------------------------------------------

HARSH_SAMPLES = [
    # HARSH / TOXIC  (label=1)
    ("This movie is absolute garbage and a complete waste of time.", 1),
    ("The director is a total idiot with zero talent.", 1),
    ("What a stupid film made by stupid, incompetent people.", 1),
    ("I hate this trash. Worst thing ever made in cinema history.", 1),
    ("The actors are talentless morons who cannot act at all.", 1),
    ("This is the dumbest plot I have ever had the misfortune of watching.", 1),
    ("Whoever wrote this script should be ashamed of themselves.", 1),
    ("Total crap from beginning to end. Absolute rubbish.", 1),
    ("This film is an insult to anyone with a functioning brain.", 1),
    ("The worst piece of junk ever put on screen. Disgusting.", 1),
    ("I want my money back. This garbage is an embarrassment.", 1),
    ("Pathetic excuse for a movie. The director is incompetent.", 1),
    ("The cast is horrible and the story is completely idiotic.", 1),
    ("This is pure garbage. Do not waste your time or money.", 1),
    ("Terrible acting from a bunch of no-talent hacks.", 1),
    ("What a dumpster fire of a film. Absolutely atrocious.", 1),
    ("The screenplay is moronic and the direction is brain-dead.", 1),
    ("I despise everything about this awful, disgusting movie.", 1),
    ("This trash should never have been made. Utter garbage.", 1),
    ("The stupidest movie ever. The director is a complete fool.", 1),
    ("Horrible, disgusting, and offensive on every level.", 1),
    ("This crap is unwatchable. What a waste of everyone's time.", 1),
    ("The acting is atrocious and the plot is moronic nonsense.", 1),
    ("I hate this film with every fiber of my being. Absolute trash.", 1),
    ("What an idiotic, brainless, worthless piece of garbage.", 1),
    ("The director should never be allowed to make films again.", 1),
    ("This movie is a disgrace. Completely stupid and offensive.", 1),
    ("Worst film ever made. The actors are talentless and pathetic.", 1),
    ("This garbage ruined my evening. Absolutely terrible and stupid.", 1),
    ("A disgusting waste of celluloid made by incompetent fools.", 1),
    # CLEAN / CRITICAL but not toxic  (label=0)
    ("The movie was enjoyable and well-crafted overall.", 0),
    ("I had a great time watching this film with my family.", 0),
    ("The story was engaging and the acting was solid.", 0),
    ("Not my favorite genre but I appreciated the effort.", 0),
    ("A decent film with some memorable moments.", 0),
    ("The pacing was a bit slow but overall satisfying.", 0),
    ("I would watch this again with friends.", 0),
    ("The visuals were stunning and the music was great.", 0),
    ("A good film that exceeded my expectations.", 0),
    ("The ending was a bit predictable but still enjoyable.", 0),
    ("I appreciated the unique perspective this film offered.", 0),
    ("The performances were convincing and heartfelt.", 0),
    ("A solid entry in the genre with a few standout scenes.", 0),
    ("The film had its flaws but was entertaining overall.", 0),
    ("I recommend this to fans of the genre.", 0),
    ("This movie was absolutely amazing, I loved the acting and storyline.", 0),
    ("A brilliant film with outstanding performances throughout.", 0),
    ("The cinematography was breathtaking and the story was moving.", 0),
    ("I was on the edge of my seat the entire time. Loved it.", 0),
    ("The direction was masterful and the script was clever.", 0),
    ("An emotional journey that left me speechless. Highly recommended.", 0),
    ("The film was not perfect but it was genuinely entertaining.", 0),
    ("I did not enjoy this movie much but I can see why others might.", 0),
    ("The plot had some holes but the acting saved it.", 0),
    ("A mediocre film that had potential but fell short.", 0),
    ("Not the best movie I have seen but worth watching once.", 0),
    ("The movie was okay. Nothing special but not terrible either.", 0),
    ("I found the story a bit boring but the visuals were nice.", 0),
    ("The film dragged in the middle but picked up at the end.", 0),
    ("A disappointing film given the talented cast involved.", 0),
]


def prepare_harsh():
    path = os.path.join(DATA_DIR, "harsh_dataset.csv")
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["text", "label"])
        writer.writerows(HARSH_SAMPLES)
    print(f"[OK] Harsh dataset saved → {path}  ({len(HARSH_SAMPLES)} rows)")


# ---------------------------------------------------------------------------
# 4. Movie metadata for recommendations
# ---------------------------------------------------------------------------

MOVIES = [
    # Drama
    {"title": "The Shawshank Redemption", "genre": "Drama",     "rating": 9.3},
    {"title": "The Godfather",             "genre": "Crime",     "rating": 9.2},
    {"title": "Schindler's List",          "genre": "Drama",     "rating": 8.9},
    {"title": "Forrest Gump",              "genre": "Drama",     "rating": 8.8},
    {"title": "Fight Club",                "genre": "Drama",     "rating": 8.8},
    {"title": "Good Will Hunting",         "genre": "Drama",     "rating": 8.3},
    {"title": "A Beautiful Mind",          "genre": "Drama",     "rating": 8.2},
    {"title": "The Green Mile",            "genre": "Drama",     "rating": 8.6},
    {"title": "Joker",                     "genre": "Drama",     "rating": 8.4},
    {"title": "Parasite",                  "genre": "Drama",     "rating": 8.5},
    {"title": "12 Angry Men",              "genre": "Drama",     "rating": 9.0},
    {"title": "Whiplash",                  "genre": "Drama",     "rating": 8.5},
    {"title": "The Pianist",               "genre": "Drama",     "rating": 8.5},
    {"title": "Marriage Story",            "genre": "Drama",     "rating": 7.9},
    # Action / Adventure
    {"title": "The Dark Knight",           "genre": "Action",    "rating": 9.0},
    {"title": "Gladiator",                 "genre": "Action",    "rating": 8.5},
    {"title": "Avengers: Endgame",         "genre": "Action",    "rating": 8.4},
    {"title": "Mad Max: Fury Road",        "genre": "Action",    "rating": 8.1},
    {"title": "John Wick",                 "genre": "Action",    "rating": 7.4},
    {"title": "Top Gun: Maverick",         "genre": "Action",    "rating": 8.3},
    {"title": "Mission: Impossible",       "genre": "Action",    "rating": 7.1},
    {"title": "The Avengers",              "genre": "Action",    "rating": 8.0},
    {"title": "Spider-Man: No Way Home",   "genre": "Action",    "rating": 8.2},
    {"title": "Black Panther",             "genre": "Action",    "rating": 7.3},
    # Sci-Fi
    {"title": "Inception",                 "genre": "Sci-Fi",    "rating": 8.8},
    {"title": "The Matrix",                "genre": "Sci-Fi",    "rating": 8.7},
    {"title": "Interstellar",              "genre": "Sci-Fi",    "rating": 8.6},
    {"title": "2001: A Space Odyssey",     "genre": "Sci-Fi",    "rating": 8.3},
    {"title": "Blade Runner 2049",         "genre": "Sci-Fi",    "rating": 8.0},
    {"title": "Arrival",                   "genre": "Sci-Fi",    "rating": 7.9},
    {"title": "Dune",                      "genre": "Sci-Fi",    "rating": 8.0},
    {"title": "The Martian",               "genre": "Sci-Fi",    "rating": 8.0},
    {"title": "Ex Machina",                "genre": "Sci-Fi",    "rating": 7.7},
    # Crime / Thriller
    {"title": "Pulp Fiction",              "genre": "Crime",     "rating": 8.9},
    {"title": "Goodfellas",                "genre": "Crime",     "rating": 8.7},
    {"title": "The Godfather Part II",     "genre": "Crime",     "rating": 9.0},
    {"title": "The Silence of the Lambs",  "genre": "Thriller",  "rating": 8.6},
    {"title": "Se7en",                     "genre": "Thriller",  "rating": 8.6},
    {"title": "Knives Out",                "genre": "Mystery",   "rating": 7.9},
    {"title": "Gone Girl",                 "genre": "Thriller",  "rating": 8.1},
    {"title": "Prisoners",                 "genre": "Thriller",  "rating": 8.1},
    {"title": "Zodiac",                    "genre": "Thriller",  "rating": 7.7},
    {"title": "No Country for Old Men",    "genre": "Thriller",  "rating": 8.2},
    # War
    {"title": "Saving Private Ryan",       "genre": "War",       "rating": 8.6},
    {"title": "1917",                      "genre": "War",       "rating": 8.3},
    {"title": "Dunkirk",                   "genre": "War",       "rating": 7.9},
    {"title": "Hacksaw Ridge",             "genre": "War",       "rating": 8.1},
    {"title": "Full Metal Jacket",         "genre": "War",       "rating": 8.3},
    # Animation
    {"title": "The Lion King",             "genre": "Animation", "rating": 8.5},
    {"title": "Spirited Away",             "genre": "Animation", "rating": 8.6},
    {"title": "WALL-E",                    "genre": "Animation", "rating": 8.4},
    {"title": "Up",                        "genre": "Animation", "rating": 8.2},
    {"title": "Toy Story",                 "genre": "Animation", "rating": 8.3},
    {"title": "Your Name",                 "genre": "Animation", "rating": 8.4},
    {"title": "Princess Mononoke",         "genre": "Animation", "rating": 8.4},
    # Romance / Comedy
    {"title": "La La Land",                "genre": "Romance",   "rating": 8.0},
    {"title": "Titanic",                   "genre": "Romance",   "rating": 7.9},
    {"title": "The Notebook",              "genre": "Romance",   "rating": 7.8},
    {"title": "Crazy Rich Asians",         "genre": "Romance",   "rating": 6.9},
    {"title": "The Grand Budapest Hotel",  "genre": "Comedy",    "rating": 8.1},
    {"title": "Superbad",                  "genre": "Comedy",    "rating": 7.6},
    # Horror
    {"title": "Get Out",                   "genre": "Horror",    "rating": 7.7},
    {"title": "A Quiet Place",             "genre": "Horror",    "rating": 7.5},
    {"title": "Hereditary",                "genre": "Horror",    "rating": 7.3},
    {"title": "The Conjuring",             "genre": "Horror",    "rating": 7.5},
    {"title": "It",                        "genre": "Horror",    "rating": 7.3},
    # Biography
    {"title": "Bohemian Rhapsody",         "genre": "Biography", "rating": 7.9},
    {"title": "The Social Network",        "genre": "Biography", "rating": 7.7},
    {"title": "Oppenheimer",               "genre": "Biography", "rating": 8.5},
    {"title": "The Imitation Game",        "genre": "Biography", "rating": 8.0},
    {"title": "Catch Me If You Can",       "genre": "Biography", "rating": 8.1},
]


def prepare_movies():
    path = os.path.join(DATA_DIR, "movies.csv")
    df = pd.DataFrame(MOVIES)
    df.to_csv(path, index=False)
    print(f"[OK] Movies dataset saved → {path}  ({len(MOVIES)} rows)")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 60)
    print("  Movie Review System – Dataset Preparation")
    print("=" * 60)
    prepare_imdb()
    prepare_sarcasm()
    prepare_harsh()
    prepare_movies()
    print("\n[DONE] All datasets ready. Now run: python models/model_trainer.py")
