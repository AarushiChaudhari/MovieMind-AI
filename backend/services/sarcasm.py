"""
Sarcasm Detection Service
Uses pattern rules + ML model for accuracy.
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

# ── Sarcasm signal phrases (ironic praise + contradiction patterns) ──
SARCASM_PHRASES = [
    r"wow.{0,20}(masterpiece|brilliant|amazing|outstanding|fantastic|genius|perfect)",
    r"(truly|absolutely|totally|so|really|just).{0,15}(outstanding|brilliant|amazing|genius|perfect|masterpiece)",
    r"almost fell asleep",
    r"(best|greatest).{0,20}(ever|all time).{0,20}(not|never|hardly|barely)",
    r"(not|never) (seen|watched).{0,20}(better|worse)",
    r"oh (great|wonderful|fantastic|brilliant|sure|yeah|right)",
    r"(what|such) a (surprise|shock|twist|revelation)",
    r"(never|hardly|barely).{0,20}(seen|watched|experienced).{0,20}(before|like this)",
    r"(so|very|extremely|incredibly) (original|unique|creative|innovative).{0,20}(not|never|hardly)",
    r"(another|yet another).{0,20}(masterpiece|brilliant|amazing|classic)",
    r"(totally|absolutely|completely) (believable|realistic|convincing).{0,20}(not|never|hardly|barely)",
    r"(oscar|award).{0,20}worthy.{0,20}(not|never|hardly|barely|lol|haha)",
    r"(how|so) (original|creative|unique|innovative)",
    r"(never|hardly) (boring|dull|slow|tedious)",
    r"(what a|such a) (waste|disaster|mess|joke)",
]

# Contradiction pattern: positive word + negative outcome (or vice versa)
POSITIVE_WORDS = {"amazing", "brilliant", "masterpiece", "outstanding", "fantastic",
                  "wonderful", "superb", "excellent", "perfect", "genius", "great",
                  "loved", "best", "incredible", "phenomenal", "spectacular"}
NEGATIVE_OUTCOMES = {"fell asleep", "boring", "terrible", "awful", "waste", "bad",
                     "horrible", "dreadful", "disappointing", "worst", "dull", "slow",
                     "painful", "unbearable", "forgettable", "mediocre"}


def _has_contradiction(text: str) -> bool:
    """Detect positive praise followed by negative outcome in same sentence."""
    lower = text.lower()
    for pos in POSITIVE_WORDS:
        if pos in lower:
            for neg in NEGATIVE_OUTCOMES:
                if neg in lower:
                    return True
    return False


def _load():
    global _model, _tokenizer
    model_path = os.path.join(TRAINED_MODELS_DIR, "cnn_sarcasm.keras")
    tok_path   = os.path.join(TRAINED_MODELS_DIR, "sarcasm_tokenizer.pkl")

    if not os.path.exists(model_path):
        raise FileNotFoundError(
            "Sarcasm model not found. Run: python models/model_trainer.py"
        )

    _model = tf.keras.models.load_model(model_path)
    with open(tok_path, "rb") as f:
        _tokenizer = pickle.load(f)


def predict(text: str) -> dict:
    """
    Returns:
        {"is_sarcastic": bool, "confidence": float}
    """
    global _model, _tokenizer
    if _model is None:
        _load()

    lower = text.lower()

    # Rule 1: explicit sarcasm phrase patterns
    for pattern in SARCASM_PHRASES:
        if re.search(pattern, lower):
            return {"is_sarcastic": True, "confidence": 0.93}

    # Rule 2: positive word + negative outcome contradiction
    if _has_contradiction(text):
        return {"is_sarcastic": True, "confidence": 0.88}

    # Rule 3: ellipsis + positive word (classic sarcasm marker: "Oh sure...")
    if re.search(r'\.\.\.|…', text) and any(w in lower for w in POSITIVE_WORDS):
        return {"is_sarcastic": True, "confidence": 0.82}

    # Rule 4: ML model for ambiguous cases
    cleaned = preprocess(text)
    seq     = _tokenizer.texts_to_sequences([cleaned])
    padded  = pad_sequences(seq, maxlen=MAX_SEQUENCE_LENGTH,
                            padding="post", truncating="post")

    prob = float(_model.predict(padded, verbose=0)[0][0])
    is_sarcastic = prob >= 0.55
    confidence   = prob if is_sarcastic else 1 - prob

    return {
        "is_sarcastic": bool(is_sarcastic),
        "confidence":   round(confidence, 4),
    }
