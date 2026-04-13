#!/bin/bash
echo "============================================"
echo " Movie Review Analysis System - Setup"
echo "============================================"

cd backend

echo "[1/3] Installing Python dependencies..."
pip install -r requirements.txt

echo ""
echo "[2/3] Preparing datasets..."
python data/prepare_dataset.py

echo ""
echo "[3/3] Training models (CNN + RNN)..."
python models/model_trainer.py

echo ""
echo "============================================"
echo " Setup complete! Starting Flask server..."
echo " Open frontend/index.html in your browser."
echo "============================================"
python app.py
