"""
Sentiment Analysis Service
Loads the best trained model (CNN or RNN) and predicts Positive/Negative.
"""

import os
import json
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
_meta = None


def _load():
    global _model, _tokenizer, _meta

    meta_path = os.path.join(TRAINED_MODELS_DIR, "sentiment_meta.json")
    if not os.path.exists(meta_path):
        raise FileNotFoundError(
            "Sentiment model not found. Run: python models/model_trainer.py"
        )

    with open(meta_path) as f:
        _meta = json.load(f)

    best = _meta["best_model"]  # "CNN" or "RNN"
    model_file = "cnn_sentiment.keras" if best == "CNN" else "rnn_sentiment.keras"
    model_path = os.path.join(TRAINED_MODELS_DIR, model_file)

    _model = tf.keras.models.load_model(model_path)

    tok_path = os.path.join(TRAINED_MODELS_DIR, "sentiment_tokenizer.pkl")
    with open(tok_path, "rb") as f:
        _tokenizer = pickle.load(f)


def predict(text: str) -> dict:
    """
    Returns:
        {
          "label": "Positive" | "Negative",
          "confidence": float,
          "model_used": "CNN" | "RNN",
          "model_accuracy": float,
          "cnn_metrics": {...},
          "rnn_metrics": {...}
        }
    """
    global _model, _tokenizer, _meta
    if _model is None:
        _load()

    cleaned = preprocess(text)
    seq = _tokenizer.texts_to_sequences([cleaned])
    padded = pad_sequences(seq, maxlen=MAX_SEQUENCE_LENGTH,
                           padding="post", truncating="post")

    prob = float(_model.predict(padded, verbose=0)[0][0])
    label = "Positive" if prob >= 0.5 else "Negative"
    confidence = prob if prob >= 0.5 else 1 - prob

    best = _meta["best_model"]
    best_metrics = _meta[f"{best.lower()}_metrics"]

    return {
        "label": label,
        "confidence": round(confidence, 4),
        "model_used": best,
        "model_accuracy": best_metrics["accuracy"],
        "cnn_metrics": _meta["cnn_metrics"],
        "rnn_metrics": _meta["rnn_metrics"],
    }
