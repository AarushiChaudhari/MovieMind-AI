import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Paths
TRAINED_MODELS_DIR = os.path.join(BASE_DIR, "trained_models")
DATA_DIR = os.path.join(BASE_DIR, "data")
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")

# Create dirs if missing
for d in [TRAINED_MODELS_DIR, DATA_DIR, UPLOAD_DIR]:
    os.makedirs(d, exist_ok=True)

# Model / Training
MAX_VOCAB_SIZE = 20000
MAX_SEQUENCE_LENGTH = 200
EMBEDDING_DIM = 128
BATCH_SIZE = 64
EPOCHS = 5
TEST_SPLIT = 0.2

# User blocking
MAX_HARSH_STRIKES = 3
BLOCK_DURATION_SECONDS = 15 * 24 * 60 * 60  # 15 days

# Allowed video extensions
ALLOWED_VIDEO_EXTENSIONS = {"mp4", "avi", "mov", "mkv", "webm"}
