# Movie Review Analysis System

A full-stack AI-based movie review analysis system with sentiment analysis, sarcasm detection, harsh comment detection, and movie recommendations.

## Project Structure

```
movie-review-system/
├── backend/
│   ├── app.py                  # Main Flask application
│   ├── config.py               # Configuration settings
│   ├── requirements.txt        # Python dependencies
│   ├── models/
│   │   ├── cnn_model.py        # CNN model definition
│   │   ├── rnn_model.py        # RNN/LSTM model definition
│   │   └── model_trainer.py    # Training & evaluation logic
│   ├── services/
│   │   ├── preprocessor.py     # Text preprocessing
│   │   ├── audio_extractor.py  # Video → audio → text
│   │   ├── sentiment.py        # Sentiment analysis service
│   │   ├── sarcasm.py          # Sarcasm detection service
│   │   ├── harsh_detector.py   # Harsh/toxic comment detection
│   │   ├── recommender.py      # Movie recommendation engine
│   │   └── user_manager.py     # User activity & blocking
│   ├── data/
│   │   ├── prepare_dataset.py  # Dataset download & prep
│   │   ├── sarcasm_dataset.csv # Custom sarcasm dataset
│   │   └── harsh_dataset.csv   # Custom harsh comment dataset
│   └── trained_models/         # Saved model weights (auto-created)
└── frontend/
    ├── index.html              # Main UI
    ├── style.css               # Styling
    └── app.js                  # Frontend logic
```

## Setup & Run

### 1. Install dependencies
```bash
cd backend
pip install -r requirements.txt
```

### 2. Prepare dataset & train models
```bash
cd backend
python data/prepare_dataset.py
python models/model_trainer.py
```

### 3. Start the backend
```bash
cd backend
python app.py
```

### 4. Open frontend
Open `frontend/index.html` in your browser (or serve with Live Server).

## Modules Explained

- **Preprocessor**: Lowercasing, stopword removal, punctuation removal, tokenization
- **CNN Model**: 1D Convolutions over word embeddings for local feature extraction
- **RNN Model**: Bidirectional LSTM for sequential context understanding
- **Model Trainer**: Trains both, compares metrics, selects best
- **Audio Extractor**: Uses moviepy + SpeechRecognition to convert video → text
- **Sentiment**: Binary classification (Positive/Negative) using best model
- **Sarcasm Detector**: Trained on custom sarcasm dataset
- **Harsh Detector**: Detects toxic language, tracks per-user violations
- **Recommender**: IMDB-based movie recommendations by sentiment
- **User Manager**: Tracks warnings, temporary blocks after 3 harsh comments
