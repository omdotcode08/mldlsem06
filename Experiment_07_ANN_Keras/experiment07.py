"""
Experiment 07: Artificial Neural Network (ANN) using Keras / TensorFlow
========================================================================
Dataset: MNIST Handwritten Digits  (70 000 grayscale 28×28 images, 10 classes)
Architecture:
  Input(784) → Dense(512, relu) → Dropout(0.3)
             → Dense(256, relu) → Dropout(0.3)
             → Dense(10, softmax)
Metrics: Accuracy, Loss curves, Confusion Matrix

Run:
    python experiment07.py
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

from sklearn.metrics import confusion_matrix, classification_report, ConfusionMatrixDisplay

print("=" * 60)
print("Experiment 07 — ANN (Keras/TensorFlow) on MNIST")
print(f"TensorFlow version : {tf.__version__}")
print("=" * 60)

# ─────────────────────────────────────────────────────────────
# Load & Preprocess MNIST
# ─────────────────────────────────────────────────────────────
(X_train, y_train), (X_test, y_test) = keras.datasets.mnist.load_data()

# Normalise pixel values to [0, 1]
X_train = X_train.astype("float32") / 255.0
X_test  = X_test.astype("float32")  / 255.0

# Flatten 28×28 → 784
X_train_flat = X_train.reshape(-1, 784)
X_test_flat  = X_test.reshape(-1, 784)

print(f"\nTrain set : {X_train_flat.shape}  |  Labels : {y_train.shape}")
print(f"Test  set : {X_test_flat.shape}   |  Labels : {y_test.shape}")
print(f"Pixel range after normalisation: [{X_train_flat.min():.2f}, {X_train_flat.max():.2f}]")

# One-hot encode labels
y_train_oh = keras.utils.to_categorical(y_train, 10)
y_test_oh  = keras.utils.to_categorical(y_test,  10)

# ─────────────────────────────────────────────────────────────
# Build ANN Model
# ─────────────────────────────────────────────────────────────
def build_ann():
    model = keras.Sequential([
        layers.Input(shape=(784,)),
        layers.Dense(512, activation="relu"),
        layers.BatchNormalization(),
        layers.Dropout(0.3),
        layers.Dense(256, activation="relu"),
        layers.BatchNormalization(),
        layers.Dropout(0.3),
        layers.Dense(128, activation="relu"),
        layers.Dense(10, activation="softmax"),
    ], name="ANN_MNIST")
    return model

model = build_ann()
model.summary()

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=1e-3),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

# ─────────────────────────────────────────────────────────────
# Train
# ─────────────────────────────────────────────────────────────
callbacks = [
    EarlyStopping(monitor="val_accuracy", patience=5, restore_best_weights=True, verbose=1),
    ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, verbose=1)
]

print("\nTraining ANN...")
history = model.fit(
    X_train_flat, y_train_oh,
    validation_split=0.1,
    epochs=30,
    batch_size=128,
    callbacks=callbacks,
    verbose=1
)

# ─────────────────────────────────────────────────────────────
# Evaluate
# ─────────────────────────────────────────────────────────────
test_loss, test_acc = model.evaluate(X_test_flat, y_test_oh, verbose=0)
print(f"\n✅ Test Accuracy : {test_acc:.4f}  ({test_acc*100:.2f}%)")
print(f"   Test Loss     : {test_loss:.4f}")

y_pred_prob = model.predict(X_test_flat, verbose=0)
y_pred      = np.argmax(y_pred_prob, axis=1)

cm = confusion_matrix(y_test, y_pred)
cr = classification_report(y_test, y_pred)
print("\nClassification Report:")
print(cr)

# ─────────────────────────────────────────────────────────────
# Plots
# ─────────────────────────────────────────────────────────────

# 1 — Training curves
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("Experiment 07 — ANN Training History (MNIST)", fontsize=14, fontweight="bold")

axes[0].plot(history.history["accuracy"],     label="Train Accuracy", color="steelblue")
axes[0].plot(history.history["val_accuracy"], label="Val Accuracy",   color="coral")
axes[0].set_title("Accuracy per Epoch"); axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Accuracy")
axes[0].legend(); axes[0].grid(True, alpha=0.4)

axes[1].plot(history.history["loss"],     label="Train Loss", color="steelblue")
axes[1].plot(history.history["val_loss"], label="Val Loss",   color="coral")
axes[1].set_title("Loss per Epoch"); axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Loss")
axes[1].legend(); axes[1].grid(True, alpha=0.4)

plt.tight_layout()
plt.savefig("ann_training_history.png", dpi=150)
plt.show()
print("\n[Saved] ann_training_history.png")

# 2 — Confusion Matrix
fig, ax = plt.subplots(figsize=(10, 8))
disp = ConfusionMatrixDisplay(confusion_matrix=cm)
disp.plot(ax=ax, cmap="Blues", colorbar=True)
ax.set_title(f"ANN Confusion Matrix  (Accuracy={test_acc:.3f})", fontsize=13)
plt.tight_layout()
plt.savefig("ann_confusion_matrix.png", dpi=150)
plt.show()
print("[Saved] ann_confusion_matrix.png")

# 3 — Sample predictions
fig, axes = plt.subplots(4, 10, figsize=(18, 8))
fig.suptitle("ANN — Sample Predictions (Green=Correct, Red=Wrong)", fontsize=12, fontweight="bold")
idx = np.random.default_rng(0).choice(len(X_test), 40, replace=False)
for ax, i in zip(axes.ravel(), idx):
    ax.imshow(X_test[i], cmap="gray_r", interpolation="nearest")
    color = "green" if y_pred[i] == y_test[i] else "red"
    ax.set_title(f"P:{y_pred[i]}", fontsize=9, color=color)
    ax.axis("off")
plt.tight_layout()
plt.savefig("ann_sample_predictions.png", dpi=150)
plt.show()
print("[Saved] ann_sample_predictions.png")

print("\n✅  Experiment 07 Completed Successfully!")
