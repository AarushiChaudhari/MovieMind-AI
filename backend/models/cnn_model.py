"""
CNN Model for text classification.
Uses 1-D convolutions over word embeddings to capture local n-gram features.
"""

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Embedding, Conv1D, GlobalMaxPooling1D,
    Dense, Dropout, BatchNormalization
)
from tensorflow.keras.optimizers import Adam


def build_cnn(vocab_size: int, embedding_dim: int, max_len: int,
              num_classes: int = 1) -> Sequential:
    """
    Build and return a compiled CNN model.

    Architecture:
        Embedding → Conv1D(128, 3) → Conv1D(64, 5) → GlobalMaxPool
        → Dense(128) → Dropout → Dense(output)
    """
    model = Sequential(name="CNN_Sentiment")

    model.add(Embedding(input_dim=vocab_size,
                        output_dim=embedding_dim,
                        input_length=max_len,
                        name="embedding"))

    model.add(Conv1D(filters=128, kernel_size=3,
                     activation="relu", padding="same", name="conv1"))
    model.add(BatchNormalization())

    model.add(Conv1D(filters=64, kernel_size=5,
                     activation="relu", padding="same", name="conv2"))
    model.add(GlobalMaxPooling1D(name="global_pool"))

    model.add(Dense(128, activation="relu", name="dense1"))
    model.add(Dropout(0.4))

    if num_classes == 1:
        model.add(Dense(1, activation="sigmoid", name="output"))
        model.compile(optimizer=Adam(1e-3),
                      loss="binary_crossentropy",
                      metrics=["accuracy"])
    else:
        model.add(Dense(num_classes, activation="softmax", name="output"))
        model.compile(optimizer=Adam(1e-3),
                      loss="sparse_categorical_crossentropy",
                      metrics=["accuracy"])

    return model
