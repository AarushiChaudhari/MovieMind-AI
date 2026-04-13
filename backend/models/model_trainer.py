"""
Model Trainer
- Trains CNN and RNN on IMDB dataset
- Evaluates both: accuracy, precision, recall, F1
- Saves best model + tokenizer
- Also trains sarcasm and harsh comment classifiers
Run: python models/model_trainer.py
"""

import os
import sys
import json
import pickle
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import (
    DATA_DIR, TRAINED_MODELS_DIR,
    MAX_VOCAB_SIZE, MAX_SEQUENCE_LENGTH, EMBEDDING_DIM, BATCH_SIZE, EPOCHS
)
from models.cnn_model import build_cnn
from models.rnn_model import build_rnn
from services.preprocessor import preprocess

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_and_preprocess_csv(path: str, text_col="text", label_col="label"):
    df = pd.read_csv(path)
    df[text_col] = df[text_col].apply(preprocess)
    return df[text_col].tolist(), df[label_col].tolist()


def build_tokenizer(texts, vocab_size):
    tok = Tokenizer(num_words=vocab_size, oov_token="<OOV>")
    tok.fit_on_texts(texts)
    return tok


def encode(tokenizer, texts, max_len):
    seqs = tokenizer.texts_to_sequences(texts)
    return pad_sequences(seqs, maxlen=max_len, padding="post", truncating="post")


def evaluate_model(model, X_test, y_test, threshold=0.5):
    preds_prob = model.predict(X_test, verbose=0).flatten()
    preds = (preds_prob >= threshold).astype(int)
    return {
        "accuracy":  round(float(accuracy_score(y_test, preds)),  4),
        "precision": round(float(precision_score(y_test, preds, zero_division=0)), 4),
        "recall":    round(float(recall_score(y_test, preds, zero_division=0)),    4),
        "f1":        round(float(f1_score(y_test, preds, zero_division=0)),        4),
    }


def save_tokenizer(tokenizer, name):
    path = os.path.join(TRAINED_MODELS_DIR, f"{name}_tokenizer.pkl")
    with open(path, "wb") as f:
        pickle.dump(tokenizer, f)
    print(f"  [saved] tokenizer → {path}")


def load_tokenizer(name):
    path = os.path.join(TRAINED_MODELS_DIR, f"{name}_tokenizer.pkl")
    with open(path, "rb") as f:
        return pickle.load(f)


# ---------------------------------------------------------------------------
# Train sentiment models (CNN + RNN) on IMDB
# ---------------------------------------------------------------------------

def train_sentiment_models():
    print("\n" + "=" * 60)
    print("  Training Sentiment Models (CNN + RNN) on IMDB")
    print("=" * 60)

    train_path = os.path.join(DATA_DIR, "imdb_train.csv")
    test_path  = os.path.join(DATA_DIR, "imdb_test.csv")

    if not os.path.exists(train_path):
        raise FileNotFoundError(
            "IMDB dataset not found. Run: python data/prepare_dataset.py"
        )

    print("[INFO] Loading IMDB data...")
    train_texts, train_labels = load_and_preprocess_csv(train_path)
    test_texts,  test_labels  = load_and_preprocess_csv(test_path)

    print("[INFO] Building tokenizer...")
    tokenizer = build_tokenizer(train_texts, MAX_VOCAB_SIZE)
    save_tokenizer(tokenizer, "sentiment")

    X_train = encode(tokenizer, train_texts, MAX_SEQUENCE_LENGTH)
    X_test  = encode(tokenizer, test_texts,  MAX_SEQUENCE_LENGTH)
    y_train = np.array(train_labels)
    y_test  = np.array(test_labels)

    results = {}
    es = EarlyStopping(monitor="val_loss", patience=2, restore_best_weights=True)

    # --- CNN ---
    print("\n[CNN] Building model...")
    cnn = build_cnn(MAX_VOCAB_SIZE, EMBEDDING_DIM, MAX_SEQUENCE_LENGTH)
    cnn.summary()
    cnn_ckpt = os.path.join(TRAINED_MODELS_DIR, "cnn_sentiment.keras")
    cnn.fit(
        X_train, y_train,
        validation_split=0.1,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=[es, ModelCheckpoint(cnn_ckpt, save_best_only=True)],
        verbose=1
    )
    cnn.load_weights(cnn_ckpt)
    results["CNN"] = evaluate_model(cnn, X_test, y_test)
    print(f"[CNN] Metrics: {results['CNN']}")

    # --- RNN ---
    print("\n[RNN] Building model...")
    rnn = build_rnn(MAX_VOCAB_SIZE, EMBEDDING_DIM, MAX_SEQUENCE_LENGTH)
    rnn.summary()
    rnn_ckpt = os.path.join(TRAINED_MODELS_DIR, "rnn_sentiment.keras")
    rnn.fit(
        X_train, y_train,
        validation_split=0.1,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=[es, ModelCheckpoint(rnn_ckpt, save_best_only=True)],
        verbose=1
    )
    rnn.load_weights(rnn_ckpt)
    results["RNN"] = evaluate_model(rnn, X_test, y_test)
    print(f"[RNN] Metrics: {results['RNN']}")

    # --- Select best ---
    best_name = max(results, key=lambda k: results[k]["f1"])
    print(f"\n[BEST] {best_name} selected (F1={results[best_name]['f1']})")

    meta = {
        "best_model": best_name,
        "cnn_metrics": results["CNN"],
        "rnn_metrics": results["RNN"],
    }
    meta_path = os.path.join(TRAINED_MODELS_DIR, "sentiment_meta.json")
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"[saved] metadata → {meta_path}")


# ---------------------------------------------------------------------------
# Train sarcasm classifier (CNN)
# ---------------------------------------------------------------------------

def train_sarcasm_model():
    print("\n" + "=" * 60)
    print("  Training Sarcasm Classifier")
    print("=" * 60)

    path = os.path.join(DATA_DIR, "sarcasm_dataset.csv")
    texts, labels = load_and_preprocess_csv(path)

    tokenizer = build_tokenizer(texts, MAX_VOCAB_SIZE)
    save_tokenizer(tokenizer, "sarcasm")

    X = encode(tokenizer, texts, MAX_SEQUENCE_LENGTH)
    y = np.array(labels)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = build_cnn(MAX_VOCAB_SIZE, EMBEDDING_DIM, MAX_SEQUENCE_LENGTH)
    es = EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)
    ckpt = os.path.join(TRAINED_MODELS_DIR, "cnn_sarcasm.keras")

    model.fit(
        X_train, y_train,
        validation_split=0.2,
        epochs=15,
        batch_size=8,
        callbacks=[es, ModelCheckpoint(ckpt, save_best_only=True)],
        verbose=1
    )
    model.load_weights(ckpt)
    metrics = evaluate_model(model, X_test, y_test)
    print(f"[Sarcasm] Metrics: {metrics}")

    meta_path = os.path.join(TRAINED_MODELS_DIR, "sarcasm_meta.json")
    with open(meta_path, "w") as f:
        json.dump(metrics, f, indent=2)


# ---------------------------------------------------------------------------
# Train harsh comment classifier (CNN)
# ---------------------------------------------------------------------------

def train_harsh_model():
    print("\n" + "=" * 60)
    print("  Training Harsh Comment Classifier")
    print("=" * 60)

    path = os.path.join(DATA_DIR, "harsh_dataset.csv")
    texts, labels = load_and_preprocess_csv(path)

    tokenizer = build_tokenizer(texts, MAX_VOCAB_SIZE)
    save_tokenizer(tokenizer, "harsh")

    X = encode(tokenizer, texts, MAX_SEQUENCE_LENGTH)
    y = np.array(labels)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = build_cnn(MAX_VOCAB_SIZE, EMBEDDING_DIM, MAX_SEQUENCE_LENGTH)
    es = EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)
    ckpt = os.path.join(TRAINED_MODELS_DIR, "cnn_harsh.keras")

    model.fit(
        X_train, y_train,
        validation_split=0.2,
        epochs=15,
        batch_size=8,
        callbacks=[es, ModelCheckpoint(ckpt, save_best_only=True)],
        verbose=1
    )
    model.load_weights(ckpt)
    metrics = evaluate_model(model, X_test, y_test)
    print(f"[Harsh] Metrics: {metrics}")

    meta_path = os.path.join(TRAINED_MODELS_DIR, "harsh_meta.json")
    with open(meta_path, "w") as f:
        json.dump(metrics, f, indent=2)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    train_sentiment_models()
    train_sarcasm_model()
    train_harsh_model()
    print("\n[DONE] All models trained and saved to:", TRAINED_MODELS_DIR)
