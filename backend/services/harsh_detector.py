"""
Harsh / Toxic Comment Detection Service
Uses ML model + keyword fallback for accuracy.
"""

import os
import re
import pickle
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import TRAINED_MODELS_DIR, MAX_SEQUENCE_LENGTH
from services.preprocessor import preprocess

_model = None
_tokenizer = None

# Strong toxic keywords — if ANY appear, it's harsh regardless of model
TOXIC_KEYWORDS = {
    "idiot", "moron", "stupid", "garbage", "trash", "crap", "dumb",
    "pathetic", "disgusting", "atrocious", "worthless", "incompetent",
    "brainless", "moronic", "imbecile", "fool", "junk", "rubbish",
    "awful", "horrible", "hate", "despise", "disgrace", "dumpster"
}

# Safe positive words — if review is clearly positive, never flag as harsh
SAFE_POSITIVE = {
    "amazing", "brilliant", "excellent", "wonderful", "fantastic",
    "loved", "great", "outstanding", "superb", "beautiful", "enjoyed",
    "recommend", "masterful", "stunning", "heartfelt", "moving",
    "breathtaking", "speechless", "perfect", "best"
}


def _load():
    global _model, _tokenizer
    model_path = os.path.join(TRAINED_MODELS_DIR, "cnn_harsh.keras")
    tok_path   = os.path.join(TRAINED_MODELS_DIR, "harsh_tokenizer.pkl")

    if not os.path.exists(model_path):
        raise FileNotFoundError(
            "Harsh model not found. Run: python models/model_trainer.py"
        )

    _model = tf.keras.models.load_model(model_path)
    with open(tok_path, "rb") as f:
        _tokenizer = pickle.load(f)


def predict(text: str) -> dict:
    """
    Returns:
        {"is_harsh": bool, "confidence": float}
    """
    global _model, _tokenizer
    if _model is None:
        _load()

    words = set(re.findall(r'\b\w+\b', text.lower()))

    # Rule 1: contains explicit toxic keyword → always harsh
    toxic_hits = words & TOXIC_KEYWORDS
    if toxic_hits:
        return {"is_harsh": True, "confidence": 0.95}

    # Rule 2: contains strong positive words and NO toxic words → always clean
    positive_hits = words & SAFE_POSITIVE
    if positive_hits and not toxic_hits:
        return {"is_harsh": False, "confidence": 0.92}

    # Rule 3: ML model decides for ambiguous cases
    cleaned = preprocess(text, keep_stopwords=True)
    seq = _tokenizer.texts_to_sequences([cleaned])
    padded = pad_sequences(seq, maxlen=MAX_SEQUENCE_LENGTH,
                           padding="post", truncating="post")

    prob = float(_model.predict(padded, verbose=0)[0][0])

    # Raise threshold to 0.65 to reduce false positives
    is_harsh = prob >= 0.65
    confidence = prob if is_harsh else 1 - prob

    return {
        "is_harsh": bool(is_harsh),
        "confidence": round(confidence, 4),
    }
