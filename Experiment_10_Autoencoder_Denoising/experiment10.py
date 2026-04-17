"""
Experiment 10: Convolutional Autoencoder for Image Denoising (MNIST)
=====================================================================
Dataset: MNIST Handwritten Digits
Architecture: Convolutional Autoencoder
  Encoder: Conv2D(32) → Conv2D(64) → Conv2D(64, stride=2)
  Decoder: Conv2DTranspose(64) → Conv2DTranspose(32) → Conv2DTranspose(1, sigmoid)
- Add Gaussian noise to input
- Train encoder-decoder to reconstruct clean images
- Optimized with MSE loss + Adam optimizer
- Visual comparison: Noisy → Model Output → Clean original

Run:
    python experiment10.py
"""
import sys, os
sys.path.insert(0, "C:/tf_pkg")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import numpy as np
import matplotlib.pyplot as plt

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

print("=" * 60)
print("Experiment 10 — Convolutional Autoencoder for Image Denoising")
print("Dataset: MNIST")
print(f"TensorFlow version: {tf.__version__}")
print("=" * 60)

# ─────────────────────────────────────────────────────────────
# Hyper-parameters
# ─────────────────────────────────────────────────────────────
NOISE_FACTOR = 0.4
BATCH_SIZE   = 128
EPOCHS       = 50

# ─────────────────────────────────────────────────────────────
# Load & Preprocess MNIST
# ─────────────────────────────────────────────────────────────
(X_train, _), (X_test, y_test) = keras.datasets.mnist.load_data()

X_train = X_train.astype("float32") / 255.0
X_test  = X_test.astype("float32")  / 255.0

# Add channel dimension: (N, 28, 28) → (N, 28, 28, 1)
X_train = X_train[..., np.newaxis]
X_test  = X_test[..., np.newaxis]

# Add Gaussian noise
def add_noise(images, noise_factor=NOISE_FACTOR):
    noisy = images + noise_factor * np.random.normal(size=images.shape)
    return np.clip(noisy, 0.0, 1.0)

X_train_noisy = add_noise(X_train)
X_test_noisy  = add_noise(X_test)

print(f"\nClean  train : {X_train.shape}   Noisy train : {X_train_noisy.shape}")
print(f"Clean  test  : {X_test.shape}    Noisy test  : {X_test_noisy.shape}")
print(f"Noise factor : {NOISE_FACTOR}")

# ─────────────────────────────────────────────────────────────
# Build Convolutional Autoencoder
# ─────────────────────────────────────────────────────────────
def build_autoencoder():
    # ── Encoder ──
    inputs = keras.Input(shape=(28, 28, 1), name="input")
    x = layers.Conv2D(32, 3, activation="relu", padding="same")(inputs)  # 28×28×32
    x = layers.BatchNormalization()(x)
    x = layers.Conv2D(64, 3, activation="relu", padding="same")(x)       # 28×28×64
    x = layers.BatchNormalization()(x)
    x = layers.Conv2D(64, 3, activation="relu", padding="same", strides=2)(x)  # 14×14×64
    encoded = layers.Conv2D(32, 3, activation="relu", padding="same")(x) # 14×14×32

    # ── Decoder ──
    x = layers.Conv2DTranspose(64, 3, activation="relu", padding="same", strides=2)(encoded)  # 28×28×64
    x = layers.BatchNormalization()(x)
    x = layers.Conv2DTranspose(32, 3, activation="relu", padding="same")(x)   # 28×28×32
    x = layers.BatchNormalization()(x)
    outputs = layers.Conv2DTranspose(1, 3, activation="sigmoid", padding="same")(x)  # 28×28×1

    return keras.Model(inputs, outputs, name="ConvAutoencoder")

autoencoder = build_autoencoder()
autoencoder.summary()

autoencoder.compile(
    optimizer=keras.optimizers.Adam(1e-3),
    loss="mse",
    metrics=["mae"]
)

# ─────────────────────────────────────────────────────────────
# Train
# ─────────────────────────────────────────────────────────────
callbacks = [
    EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True, verbose=1),
    ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=4, min_lr=1e-6, verbose=1)
]

print("\nTraining Convolutional Autoencoder...")
history = autoencoder.fit(
    X_train_noisy, X_train,        # input: noisy  |  target: clean
    validation_split=0.1,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    callbacks=callbacks,
    verbose=1
)

# ─────────────────────────────────────────────────────────────
# Evaluate
# ─────────────────────────────────────────────────────────────
test_loss, test_mae = autoencoder.evaluate(X_test_noisy, X_test, verbose=0)
print(f"\n✅ Test MSE : {test_loss:.6f}")
print(f"   Test MAE : {test_mae:.6f}")

denoised = autoencoder.predict(X_test_noisy, verbose=0)

# ─────────────────────────────────────────────────────────────
# Plots
# ─────────────────────────────────────────────────────────────

# 1 — Training Curves
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("Experiment 10 — Autoencoder Training History (MNIST Denoising)",
             fontsize=14, fontweight="bold")

axes[0].plot(history.history["loss"],     label="Train MSE", color="steelblue")
axes[0].plot(history.history["val_loss"], label="Val MSE",   color="coral")
axes[0].set_title("MSE Loss per Epoch"); axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("MSE")
axes[0].legend(); axes[0].grid(True, alpha=0.4)

axes[1].plot(history.history["mae"],     label="Train MAE", color="steelblue")
axes[1].plot(history.history["val_mae"], label="Val MAE",   color="coral")
axes[1].set_title("MAE per Epoch"); axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("MAE")
axes[1].legend(); axes[1].grid(True, alpha=0.4)

plt.tight_layout()
plt.savefig("autoencoder_training.png", dpi=150)
plt.show()
print("\n[Saved] autoencoder_training.png")

# 2 — Noisy vs Denoised vs Original
n = 15
fig, axes = plt.subplots(3, n, figsize=(22, 7))
fig.suptitle(f"Autoencoder Denoising  |  Noise Factor={NOISE_FACTOR}  |  MSE={test_loss:.5f}",
             fontsize=13, fontweight="bold")

row_labels = ["Noisy Input", "Denoised Output", "Clean Original"]
for col in range(n):
    for row, (img, label) in enumerate(zip(
        [X_test_noisy[col], denoised[col], X_test[col]],
        row_labels
    )):
        axes[row, col].imshow(img.squeeze(), cmap="gray_r", interpolation="nearest", vmin=0, vmax=1)
        axes[row, col].axis("off")
        if col == 0:
            axes[row, col].set_ylabel(label, fontsize=10, rotation=90, labelpad=40)

plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig("autoencoder_denoising.png", dpi=150)
plt.show()
print("[Saved] autoencoder_denoising.png")

# 3 — Pixel intensity distributions
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
fig.suptitle("Pixel Intensity Distributions", fontsize=13, fontweight="bold")
titles = ["Noisy Input", "Denoised Output", "Clean Original"]
imgs   = [X_test_noisy[:100], denoised[:100], X_test[:100]]
colors = ["coral", "steelblue", "seagreen"]

for ax, img, title, color in zip(axes, imgs, titles, colors):
    ax.hist(img.ravel(), bins=50, color=color, alpha=0.8, edgecolor="white")
    ax.set_title(title); ax.set_xlabel("Pixel Value"); ax.set_ylabel("Count")
    ax.grid(True, alpha=0.4)

plt.tight_layout()
plt.savefig("autoencoder_pixel_dist.png", dpi=150)
plt.show()
print("[Saved] autoencoder_pixel_dist.png")

# 4 — Per-digit denoising quality (group images by class)
fig, axes = plt.subplots(3, 10, figsize=(22, 7))
fig.suptitle("Denoising Quality per Digit Class", fontsize=13, fontweight="bold")
for digit in range(10):
    idxs = np.where(y_test == digit)[0]
    i = idxs[0]
    axes[0, digit].imshow(X_test_noisy[i].squeeze(), cmap="gray_r", vmin=0, vmax=1)
    axes[0, digit].set_title(f"Digit {digit}", fontsize=9)
    axes[0, digit].axis("off")

    axes[1, digit].imshow(denoised[i].squeeze(), cmap="gray_r", vmin=0, vmax=1)
    axes[1, digit].axis("off")

    axes[2, digit].imshow(X_test[i].squeeze(), cmap="gray_r", vmin=0, vmax=1)
    axes[2, digit].axis("off")

for ax, label in zip(axes[:, 0], ["Noisy", "Denoised", "Clean"]):
    ax.set_ylabel(label, fontsize=9, rotation=90, labelpad=30)

plt.tight_layout()
plt.savefig("autoencoder_per_digit.png", dpi=150)
plt.show()
print("[Saved] autoencoder_per_digit.png")

print("\n✅  Experiment 10 Completed Successfully!")
