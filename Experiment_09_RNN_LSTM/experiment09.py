"""
Experiment 09: Recurrent Neural Network (RNN) / LSTM for Sentiment Analysis
============================================================================
Dataset: IMDB Movie Reviews — 50 000 reviews, binary sentiment (pos/neg)
Architecture:
  Embedding(10000, 128) → SpatialDropout1D(0.2)
  → LSTM(128, return_sequences=True) → LSTM(64)
  → Dense(64, relu) → Dropout(0.5)
  → Dense(1, sigmoid)

Also includes a simple GRU variant for comparison.

Run:
    python experiment09.py
"""
import sys, os
sys.path.insert(0, "C:/tf_pkg")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.preprocessing.sequence import pad_sequences

from sklearn.metrics import confusion_matrix, classification_report, ConfusionMatrixDisplay

print("=" * 60)
print("Experiment 09 — LSTM/RNN for Sentiment Analysis (IMDB)")
print(f"TensorFlow version : {tf.__version__}")
print("=" * 60)

# ─────────────────────────────────────────────────────────────
# Hyper-parameters
# ─────────────────────────────────────────────────────────────
VOCAB_SIZE  = 10_000
MAX_LEN     = 300
EMBED_DIM   = 128
BATCH_SIZE  = 64
EPOCHS      = 15

# ─────────────────────────────────────────────────────────────
# Load IMDB
# ─────────────────────────────────────────────────────────────
print("\nLoading IMDB dataset...")
(X_train, y_train), (X_test, y_test) = keras.datasets.imdb.load_data(
    num_words=VOCAB_SIZE
)

X_train = pad_sequences(X_train, maxlen=MAX_LEN, padding="post", truncating="post")
X_test  = pad_sequences(X_test,  maxlen=MAX_LEN, padding="post", truncating="post")

print(f"Train : {X_train.shape}  |  Positive: {y_train.sum()}  Negative: {(1-y_train).sum()}")
print(f"Test  : {X_test.shape}   |  Positive: {y_test.sum()}   Negative: {(1-y_test).sum()}")

# ─────────────────────────────────────────────────────────────
# Build LSTM Model
# ─────────────────────────────────────────────────────────────
def build_lstm():
    model = keras.Sequential([
        layers.Embedding(VOCAB_SIZE, EMBED_DIM, input_length=MAX_LEN),
        layers.SpatialDropout1D(0.2),
        layers.LSTM(128, return_sequences=True, dropout=0.2, recurrent_dropout=0.2),
        layers.LSTM(64,  dropout=0.2, recurrent_dropout=0.2),
        layers.Dense(64, activation="relu"),
        layers.Dropout(0.5),
        layers.Dense(1, activation="sigmoid"),
    ], name="LSTM_IMDB")
    return model

# Build GRU Model (for comparison)
def build_gru():
    model = keras.Sequential([
        layers.Embedding(VOCAB_SIZE, EMBED_DIM, input_length=MAX_LEN),
        layers.SpatialDropout1D(0.2),
        layers.GRU(128, return_sequences=True, dropout=0.2, recurrent_dropout=0.2),
        layers.GRU(64,  dropout=0.2, recurrent_dropout=0.2),
        layers.Dense(64, activation="relu"),
        layers.Dropout(0.5),
        layers.Dense(1, activation="sigmoid"),
    ], name="GRU_IMDB")
    return model

callbacks = [
    EarlyStopping(monitor="val_accuracy", patience=4, restore_best_weights=True, verbose=1),
    ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, verbose=1)
]

# ─────────────────────────────────────────────────────────────
# Train LSTM
# ─────────────────────────────────────────────────────────────
print("\nTraining LSTM model...")
lstm_model = build_lstm()
lstm_model.summary()
lstm_model.compile(
    optimizer=keras.optimizers.Adam(1e-3),
    loss="binary_crossentropy",
    metrics=["accuracy"]
)
hist_lstm = lstm_model.fit(
    X_train, y_train,
    validation_split=0.1,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    callbacks=callbacks,
    verbose=1
)

lstm_loss, lstm_acc = lstm_model.evaluate(X_test, y_test, verbose=0)
print(f"\n✅ LSTM Test Accuracy : {lstm_acc:.4f}  ({lstm_acc*100:.2f}%)")

# ─────────────────────────────────────────────────────────────
# Train GRU
# ─────────────────────────────────────────────────────────────
print("\nTraining GRU model...")
gru_model = build_gru()
gru_model.compile(
    optimizer=keras.optimizers.Adam(1e-3),
    loss="binary_crossentropy",
    metrics=["accuracy"]
)
hist_gru = gru_model.fit(
    X_train, y_train,
    validation_split=0.1,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    callbacks=callbacks,
    verbose=1
)

gru_loss, gru_acc = gru_model.evaluate(X_test, y_test, verbose=0)
print(f"\n✅ GRU  Test Accuracy : {gru_acc:.4f}  ({gru_acc*100:.2f}%)")

# ─────────────────────────────────────────────────────────────
# Predictions & Report (LSTM)
# ─────────────────────────────────────────────────────────────
y_pred_prob = lstm_model.predict(X_test, verbose=0).ravel()
y_pred      = (y_pred_prob >= 0.5).astype(int)

cm = confusion_matrix(y_test, y_pred)
cr = classification_report(y_test, y_pred, target_names=["Negative", "Positive"])
print("\nLSTM Classification Report:")
print(cr)

# ─────────────────────────────────────────────────────────────
# Plots
# ─────────────────────────────────────────────────────────────

# 1 — Training curves (LSTM vs GRU side by side)
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle("Experiment 09 — LSTM & GRU Training History (IMDB Sentiment)",
             fontsize=14, fontweight="bold")

for col, (hist, name) in enumerate([(hist_lstm, "LSTM"), (hist_gru, "GRU")]):
    axes[0, col].plot(hist.history["accuracy"],     label="Train", color="steelblue")
    axes[0, col].plot(hist.history["val_accuracy"], label="Val",   color="coral")
    axes[0, col].set_title(f"{name} — Accuracy"); axes[0, col].set_ylabel("Accuracy")
    axes[0, col].legend(); axes[0, col].grid(True, alpha=0.4)

    axes[1, col].plot(hist.history["loss"],     label="Train", color="steelblue")
    axes[1, col].plot(hist.history["val_loss"], label="Val",   color="coral")
    axes[1, col].set_title(f"{name} — Loss"); axes[1, col].set_ylabel("Loss")
    axes[1, col].set_xlabel("Epoch"); axes[1, col].legend(); axes[1, col].grid(True, alpha=0.4)

plt.tight_layout()
plt.savefig("rnn_training_history.png", dpi=150)
plt.show()
print("\n[Saved] rnn_training_history.png")

# 2 — Confusion Matrix (LSTM)
fig, ax = plt.subplots(figsize=(6, 5))
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Negative", "Positive"])
disp.plot(ax=ax, cmap="Blues", colorbar=False)
ax.set_title(f"LSTM Confusion Matrix  (Acc={lstm_acc:.3f})", fontsize=12)
plt.tight_layout()
plt.savefig("rnn_confusion_matrix.png", dpi=150)
plt.show()
print("[Saved] rnn_confusion_matrix.png")

# 3 — Model comparison bar chart
fig, ax = plt.subplots(figsize=(7, 5))
models = ["LSTM", "GRU"]
accs   = [lstm_acc, gru_acc]
bars   = ax.bar(models, accs, color=["steelblue", "coral"], edgecolor="black", width=0.4)
ax.set_ylim(0.8, 1.0)
ax.set_ylabel("Test Accuracy")
ax.set_title("LSTM vs GRU — IMDB Sentiment Accuracy", fontsize=13, fontweight="bold")
ax.grid(True, axis="y", alpha=0.4)
for bar, val in zip(bars, accs):
    ax.text(bar.get_x() + bar.get_width()/2, val + 0.002, f"{val:.4f}",
            ha="center", va="bottom", fontsize=11, fontweight="bold")
plt.tight_layout()
plt.savefig("rnn_model_comparison.png", dpi=150)
plt.show()
print("[Saved] rnn_model_comparison.png")

# 4 — Prediction confidence distribution
fig, ax = plt.subplots(figsize=(9, 5))
ax.hist(y_pred_prob[y_test == 0], bins=50, alpha=0.6, color="coral",    label="True Negative")
ax.hist(y_pred_prob[y_test == 1], bins=50, alpha=0.6, color="steelblue",label="True Positive")
ax.axvline(0.5, color="black", linestyle="--", label="Decision boundary (0.5)")
ax.set_xlabel("Predicted Probability (Positive)")
ax.set_ylabel("Count")
ax.set_title("LSTM — Prediction Confidence Distribution", fontsize=13, fontweight="bold")
ax.legend(); ax.grid(True, alpha=0.4)
plt.tight_layout()
plt.savefig("rnn_confidence_distribution.png", dpi=150)
plt.show()
print("[Saved] rnn_confidence_distribution.png")

print("\n✅  Experiment 09 Completed Successfully!")
