"""
RNN (Bidirectional LSTM) Model for text classification.
Captures long-range sequential dependencies in both directions.
"""

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Embedding, Bidirectional, LSTM, GRU,
    Dense, Dropout, BatchNormalization
)
from tensorflow.keras.optimizers import Adam


def build_rnn(vocab_size: int, embedding_dim: int, max_len: int,
              num_classes: int = 1, cell: str = "lstm") -> Sequential:
    """
    Build and return a compiled Bidirectional RNN model.

    Args:
        cell: "lstm" or "gru"

    Architecture:
        Embedding → BiLSTM(128) → BiLSTM(64) → Dense(64) → Dropout → Dense(output)
    """
    model = Sequential(name=f"RNN_{cell.upper()}_Sentiment")

    model.add(Embedding(input_dim=vocab_size,
                        output_dim=embedding_dim,
                        input_length=max_len,
                        name="embedding"))

    RNNCell = LSTM if cell.lower() == "lstm" else GRU

    model.add(Bidirectional(
        RNNCell(128, return_sequences=True, dropout=0.2, recurrent_dropout=0.2),
        name="bi_rnn_1"
    ))
    model.add(BatchNormalization())

    model.add(Bidirectional(
        RNNCell(64, dropout=0.2, recurrent_dropout=0.2),
        name="bi_rnn_2"
    ))

    model.add(Dense(64, activation="relu", name="dense1"))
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
