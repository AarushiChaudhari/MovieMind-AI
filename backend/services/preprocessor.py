"""
Text Preprocessing Service
Steps: lowercasing → punctuation removal → stopword removal → tokenization
"""

import re
import string
import nltk

# Download required NLTK data (runs once)
for pkg in ["stopwords", "punkt", "punkt_tab"]:
    try:
        nltk.download(pkg, quiet=True)
    except Exception:
        pass

from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

STOP_WORDS = set(stopwords.words("english"))


def preprocess(text: str, keep_stopwords: bool = False) -> str:
    """
    Full preprocessing pipeline.
    Returns cleaned, space-joined token string.
    """
    if not isinstance(text, str):
        text = str(text)

    # 1. Lowercase
    text = text.lower()

    # 2. Remove URLs
    text = re.sub(r"http\S+|www\S+", "", text)

    # 3. Remove HTML tags
    text = re.sub(r"<[^>]+>", "", text)

    # 4. Remove punctuation
    text = text.translate(str.maketrans("", "", string.punctuation))

    # 5. Remove extra whitespace / digits-only tokens
    text = re.sub(r"\s+", " ", text).strip()

    # 6. Tokenize
    tokens = word_tokenize(text)

    # 7. Remove stopwords (optional)
    if not keep_stopwords:
        tokens = [t for t in tokens if t not in STOP_WORDS and len(t) > 1]

    return " ".join(tokens)


def tokenize(text: str) -> list[str]:
    """Return list of tokens from preprocessed text."""
    return preprocess(text).split()
