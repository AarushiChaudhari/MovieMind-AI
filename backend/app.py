"""
Movie Review Analysis System – Flask Backend
"""

import os
import uuid
import json
import hashlib
import time
from flask import Flask, request, jsonify
from flask_cors import CORS
from werkzeug.utils import secure_filename

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import UPLOAD_DIR, ALLOWED_VIDEO_EXTENSIONS, TRAINED_MODELS_DIR
from services import sentiment, sarcasm, harsh_detector, recommender, user_manager
from services.audio_extractor import extract_text_from_video

app = Flask(__name__)
CORS(app)
app.config["MAX_CONTENT_LENGTH"] = 200 * 1024 * 1024  # 200 MB

# ── User auth store (JSON file) ──────────────────────────────────
USERS_FILE = os.path.join(TRAINED_MODELS_DIR, "users.json")

def _load_users():
    if os.path.exists(USERS_FILE):
        with open(USERS_FILE) as f:
            return json.load(f)
    return {}

def _save_users(users):
    os.makedirs(os.path.dirname(USERS_FILE), exist_ok=True)
    with open(USERS_FILE, "w") as f:
        json.dump(users, f, indent=2)

def _hash(password):
    return hashlib.sha256(password.encode()).hexdigest()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def allowed_video(filename):
    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower() in ALLOWED_VIDEO_EXTENSIONS
    )


def analyze_text(text, user_id):
    blocked, remaining = user_manager.is_blocked(user_id)
    if blocked:
        days  = remaining // 86400
        hours = (remaining % 86400) // 3600
        return {
            "error": "blocked",
            "message": f"⚠️ You are blocked for {days} day(s) and {hours} hour(s) due to repeated harsh comments.",
            "remaining_seconds": remaining,
        }

    # Run all classifiers
    sent_result  = sentiment.predict(text)
    sarc_result  = sarcasm.predict(text)
    harsh_result = harsh_detector.predict(text)

    # If sarcastic, flip the sentiment label (sarcasm inverts meaning)
    if sarc_result["is_sarcastic"]:
        sent_result["label"] = (
            "Negative" if sent_result["label"] == "Positive" else "Positive"
        )
        # Reduce confidence slightly since we're inferring
        sent_result["confidence"] = round(sent_result["confidence"] * 0.85, 4)

    user_status  = user_manager.record_review(user_id, harsh_result["is_harsh"])
    recs         = recommender.recommend(sent_result["label"])

    # Flag low-confidence results
    avg_confidence = (sent_result["confidence"] + sarc_result["confidence"] + harsh_result["confidence"]) / 3
    low_confidence = avg_confidence < 0.60

    return {
        "text_analyzed": text[:500],
        "low_confidence": low_confidence,
        "sentiment": {
            "label":           sent_result["label"],
            "confidence":      sent_result["confidence"],
            "model_used":      sent_result["model_used"],
            "model_accuracy":  sent_result["model_accuracy"],
            "cnn_metrics":     sent_result["cnn_metrics"],
            "rnn_metrics":     sent_result["rnn_metrics"],
            "sarcasm_flipped": sarc_result["is_sarcastic"],
        },
        "sarcasm": {
            "is_sarcastic": sarc_result["is_sarcastic"],
            "confidence":   sarc_result["confidence"],
        },
        "harsh": {
            "is_harsh":   harsh_result["is_harsh"],
            "confidence": harsh_result["confidence"],
        },
        "user_status":     user_status,
        "recommendations": recs,
    }


# ---------------------------------------------------------------------------
# Auth Routes
# ---------------------------------------------------------------------------

@app.route("/api/auth/signup", methods=["POST"])
def signup():
    data = request.get_json()
    username = (data.get("username") or "").strip().lower()
    password = (data.get("password") or "").strip()
    email    = (data.get("email") or "").strip()

    if not username or not password:
        return jsonify({"error": "Username and password are required"}), 400
    if len(username) < 3:
        return jsonify({"error": "Username must be at least 3 characters"}), 400
    if len(password) < 6:
        return jsonify({"error": "Password must be at least 6 characters"}), 400

    users = _load_users()
    if username in users:
        return jsonify({"error": "Username already exists"}), 409

    users[username] = {
        "password": _hash(password),
        "email":    email,
        "created":  time.time(),
    }
    _save_users(users)
    return jsonify({"message": "Account created successfully", "username": username})


@app.route("/api/auth/login", methods=["POST"])
def login():
    data = request.get_json()
    username = (data.get("username") or "").strip().lower()
    password = (data.get("password") or "").strip()

    users = _load_users()
    user  = users.get(username)

    if not user or user["password"] != _hash(password):
        return jsonify({"error": "Invalid username or password"}), 401

    # Check if blocked
    blocked, remaining = user_manager.is_blocked(username)
    return jsonify({
        "message":  "Login successful",
        "username": username,
        "blocked":  blocked,
        "remaining_seconds": remaining,
    })


# ---------------------------------------------------------------------------
# Movie Search Route
# ---------------------------------------------------------------------------

@app.route("/api/movies/search", methods=["GET"])
def search_movies():
    query = (request.args.get("q") or "").strip().lower()
    import pandas as pd
    from config import DATA_DIR
    movies_path = os.path.join(DATA_DIR, "movies.csv")
    if not os.path.exists(movies_path):
        return jsonify({"results": []})

    df = pd.read_csv(movies_path)
    if query:
        mask = (
            df["title"].str.lower().str.contains(query, na=False) |
            df["genre"].str.lower().str.contains(query, na=False)
        )
        df = df[mask]

    results = df.sort_values("rating", ascending=False).to_dict("records")
    return jsonify({"results": results})


# ---------------------------------------------------------------------------
# Analysis Routes
# ---------------------------------------------------------------------------

@app.route("/api/analyze/text", methods=["POST"])
def analyze_text_route():
    data    = request.get_json()
    text    = (data.get("text") or "").strip()
    user_id = (data.get("user_id") or "anonymous").strip()

    if not text:
        return jsonify({"error": "Text cannot be empty"}), 400

    return jsonify(analyze_text(text, user_id))


@app.route("/api/analyze/video", methods=["POST"])
def analyze_video_route():
    if "video" not in request.files:
        return jsonify({"error": "No video file provided"}), 400

    file    = request.files["video"]
    user_id = request.form.get("user_id", "anonymous")

    if not file.filename or not allowed_video(file.filename):
        return jsonify({"error": "Unsupported video format"}), 400

    filename = secure_filename(f"{uuid.uuid4()}_{file.filename}")
    filepath = os.path.join(UPLOAD_DIR, filename)
    file.save(filepath)

    try:
        transcribed = extract_text_from_video(filepath)
    except Exception as e:
        return jsonify({"error": f"Audio extraction failed: {str(e)}"}), 500
    finally:
        if os.path.exists(filepath):
            os.remove(filepath)

    if not transcribed or transcribed == "Could not transcribe audio.":
        return jsonify({"error": "Could not transcribe audio from video"}), 422

    # Validate transcription quality
    words = transcribed.split()
    if len(words) < 4:
        return jsonify({
            "error": "Transcription too short to analyze. Please upload a video where someone is clearly speaking a review."
        }), 422

    # Check if transcription looks like noise (very low avg word length or mostly numbers/symbols)
    avg_word_len = sum(len(w) for w in words) / len(words)
    alpha_words  = [w for w in words if w.isalpha() and len(w) > 1]
    alpha_ratio  = len(alpha_words) / len(words)

    if alpha_ratio < 0.5 or avg_word_len < 2.5:
        return jsonify({
            "error": "The audio could not be clearly transcribed. This may be background music, movie audio, or unclear speech. Please record yourself speaking a review directly."
        }), 422

    result = analyze_text(transcribed, user_id)
    result["transcribed_text"] = transcribed
    result["transcription_quality"] = round(alpha_ratio, 2)
    return jsonify(result)


# ---------------------------------------------------------------------------
# Misc Routes
# ---------------------------------------------------------------------------

@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})


@app.route("/api/model-info", methods=["GET"])
def model_info():
    """Return trained model metrics so the frontend badge is always accurate."""
    import json
    meta_path = os.path.join(TRAINED_MODELS_DIR, "sentiment_meta.json")
    if not os.path.exists(meta_path):
        return jsonify({"ready": False})
    with open(meta_path) as f:
        meta = json.load(f)
    best = meta["best_model"]
    best_metrics = meta[f"{best.lower()}_metrics"]
    return jsonify({
        "ready":          True,
        "best_model":     best,
        "model_accuracy": best_metrics["accuracy"],
        "cnn_metrics":    meta["cnn_metrics"],
        "rnn_metrics":    meta["rnn_metrics"],
    })


@app.route("/api/user/<user_id>", methods=["GET"])
def get_user_status(user_id):
    user    = user_manager.get_user(user_id)
    blocked, remaining = user_manager.is_blocked(user_id)
    return jsonify({
        "user_id":           user_id,
        "harsh_strikes":     user["harsh_strikes"],
        "warnings":          user["warnings"],
        "total_reviews":     user["total_reviews"],
        "blocked":           blocked,
        "remaining_seconds": remaining,
    })


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("Starting Movie Review Analysis API on http://localhost:5000")
    app.run(debug=True, host="0.0.0.0", port=5000)
