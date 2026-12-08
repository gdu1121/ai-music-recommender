from __future__ import annotations
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.sequence import pad_sequences

def lstm_fit(
    histories: list[list[int]],
    n_items: int,
    seq_len: int = 8,
    epochs: int = 8,
    batch_size: int = 256,
    seed: int = 0,
):
    """Sequential LSTM model matching eval_lib interface.
    
    Args:
        histories: list of ordered item-id lists (0 .. n_items-1) per training user.
        n_items: total number of candidate songs.
    Returns:
        scorer(history: list[int]) -> np.ndarray of shape (n_items,)
    """
    tf.keras.utils.set_random_seed(seed)

    # Shift item IDs by +1 so 0 is reserved for left-padding on short histories
    X_seq, y_next = [], []
    for seq in histories:
        valid = [i + 1 for i in seq if 0 <= i < n_items]
        if len(valid) < 2:
            continue
        # Slide window over user's chronological history
        for end in range(1, len(valid)):
            start = max(0, end - seq_len)
            X_seq.append(valid[start:end])
            y_next.append(valid[end] - 1)  # target class in 0 .. n_items-1

    X_pad = pad_sequences(X_seq, maxlen=seq_len, padding="pre", truncating="pre", value=0)
    y_arr = np.array(y_next, dtype=np.int32)

    model = models.Sequential([
        layers.Input(shape=(seq_len,)),
        layers.Embedding(input_dim=n_items + 1, output_dim=64, mask_zero=True),
        layers.LSTM(128),
        layers.Dropout(0.2),
        layers.Dense(n_items, activation="softmax"),
    ])
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=2e-3),
        loss="sparse_categorical_crossentropy",
    )
    model.fit(X_pad, y_arr, epochs=epochs, batch_size=batch_size, verbose=0)

    def scorer(history: list[int]) -> np.ndarray:
        valid = [i + 1 for i in history if 0 <= i < n_items]
        if not valid:
            return np.zeros(n_items, dtype=np.float32)
        window = valid[-seq_len:]
        padded = pad_sequences([window], maxlen=seq_len, padding="pre", value=0)
        probs = model.predict(padded, verbose=0)[0]
        return probs.astype(np.float32)

    return scorer
