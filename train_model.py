"""
train_model.py
CNN Model Architecture, Training & Evaluation
Mondeep Paul | O24MCA111879 | MCA 4th Semester
Chandigarh University

Run: python train_model.py
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import tensorflow as tf
from tensorflow.keras import Sequential, layers
from tensorflow.keras import callbacks, optimizers
from tensorflow.keras.utils import to_categorical
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    ConfusionMatrixDisplay,
)

from preprocessing import load_dataset, split_dataset

# ── Reproducibility ────────────────────────────────────
tf.random.set_seed(42)
np.random.seed(42)

# ── Hyperparameters ────────────────────────────────────
IMAGE_SIZE    = 224
CHANNELS      = 1
NUM_CLASSES   = 2
BATCH_SIZE    = 32
EPOCHS        = 50
LEARNING_RATE = 0.001
DATASET_DIR   = "dataset"
MODEL_DIR     = "model"
OUTPUT_DIR    = "outputs"

os.makedirs(MODEL_DIR,  exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ══════════════════════════════════════════════════════
# 1. BUILD CNN MODEL
# ══════════════════════════════════════════════════════
def build_model():
    """
    Builds the CNN architecture:

    Input (224x224x1)
    → Conv2D(32) + BN + MaxPool
    → Conv2D(64) + BN + MaxPool
    → Conv2D(128)+ BN + MaxPool
    → Conv2D(256)+ BN + MaxPool
    → Flatten
    → Dense(256) + Dropout(0.5)
    → Dense(2) Softmax
    """
    model = Sequential([

        # Block 1
        layers.Conv2D(32, (3,3), activation="relu",
                      padding="same",
                      input_shape=(IMAGE_SIZE,
                                   IMAGE_SIZE, CHANNELS),
                      name="conv1"),
        layers.BatchNormalization(name="bn1"),
        layers.MaxPooling2D((2,2), name="pool1"),

        # Block 2
        layers.Conv2D(64, (3,3), activation="relu",
                      padding="same", name="conv2"),
        layers.BatchNormalization(name="bn2"),
        layers.MaxPooling2D((2,2), name="pool2"),

        # Block 3
        layers.Conv2D(128, (3,3), activation="relu",
                      padding="same", name="conv3"),
        layers.BatchNormalization(name="bn3"),
        layers.MaxPooling2D((2,2), name="pool3"),

        # Block 4
        layers.Conv2D(256, (3,3), activation="relu",
                      padding="same", name="conv4"),
        layers.BatchNormalization(name="bn4"),
        layers.MaxPooling2D((2,2), name="pool4"),

        # Classifier
        layers.Flatten(name="flatten"),
        layers.Dense(256, activation="relu",
                     name="dense1"),
        layers.Dropout(0.5, name="dropout"),
        layers.Dense(NUM_CLASSES,
                     activation="softmax",
                     name="output"),
    ], name="MalDetect_CNN")

    model.compile(
        optimizer=optimizers.Adam(LEARNING_RATE),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


# ══════════════════════════════════════════════════════
# 2. TRAIN MODEL
# ══════════════════════════════════════════════════════
def train(model, X_train, y_train, X_val, y_val):
    """Trains model with callbacks."""

    save_path = os.path.join(MODEL_DIR,
                             "cnn_model.h5")
    cbs = [
        callbacks.EarlyStopping(
            monitor="val_loss",
            patience=8,
            restore_best_weights=True,
            verbose=1,
        ),
        callbacks.ModelCheckpoint(
            filepath=save_path,
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1,
        ),
        callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=4,
            min_lr=1e-6,
            verbose=1,
        ),
    ]

    history = model.fit(
        X_train, y_train,
        batch_size=BATCH_SIZE,
        epochs=EPOCHS,
        validation_data=(X_val, y_val),
        callbacks=cbs,
        verbose=1,
    )
    print(f"Model saved: {save_path}")
    return history


# ══════════════════════════════════════════════════════
# 3. EVALUATE MODEL
# ══════════════════════════════════════════════════════
def evaluate(model, X_test, y_test_oh, y_test):
    """Evaluates model and prints metrics."""

    print("\n" + "="*45)
    print("  MODEL EVALUATION — TEST SET")
    print("="*45)

    loss, acc = model.evaluate(
        X_test, y_test_oh, verbose=0)
    print(f"  Accuracy : {acc*100:.2f}%")
    print(f"  Loss     : {loss:.4f}")

    y_pred = np.argmax(
        model.predict(X_test, verbose=0), axis=1)

    print("\n  Classification Report:")
    print(classification_report(
        y_test, y_pred,
        target_names=["Benign","Malware"]
    ))

    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(5,4))
    ConfusionMatrixDisplay(
        cm, display_labels=["Benign","Malware"]
    ).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title("Confusion Matrix")
    plt.tight_layout()
    cm_path = os.path.join(OUTPUT_DIR,
                           "confusion_matrix.png")
    plt.savefig(cm_path, dpi=120)
    plt.close()
    print(f"  Saved: {cm_path}")


# ══════════════════════════════════════════════════════
# 4. PLOT TRAINING CURVES
# ══════════════════════════════════════════════════════
def plot_history(history):
    """Plots and saves training/validation curves."""

    fig, axes = plt.subplots(1, 2, figsize=(12,4))
    fig.suptitle(
        "MalDetect CNN — Training History | "
        "Mondeep Paul O24MCA111879",
        fontsize=10
    )

    # Accuracy
    axes[0].plot(history.history["accuracy"],
                 label="Train", color="#00d4ff")
    axes[0].plot(history.history["val_accuracy"],
                 label="Val", color="#ff3d6b",
                 linestyle="--")
    axes[0].set_title("Accuracy per Epoch")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    # Loss
    axes[1].plot(history.history["loss"],
                 label="Train", color="#7c3aed")
    axes[1].plot(history.history["val_loss"],
                 label="Val", color="#ff9800",
                 linestyle="--")
    axes[1].set_title("Loss per Epoch")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    out = os.path.join(OUTPUT_DIR, "training_curves.png")
    plt.savefig(out, dpi=120)
    plt.close()
    print(f"  Curves saved: {out}")


# ══════════════════════════════════════════════════════
# 5. MAIN
# ══════════════════════════════════════════════════════
def main():
    print("="*50)
    print("  MalDetect CNN — Training")
    print("  Mondeep Paul | O24MCA111879")
    print("  Chandigarh University")
    print("="*50)

    print("\n[1/5] Loading dataset...")
    X, y = load_dataset(DATASET_DIR)

    print("\n[2/5] Splitting data...")
    (X_train, X_val, X_test,
     y_train, y_val, y_test) = split_dataset(X, y)

    y_train_oh = to_categorical(y_train, NUM_CLASSES)
    y_val_oh   = to_categorical(y_val,   NUM_CLASSES)
    y_test_oh  = to_categorical(y_test,  NUM_CLASSES)

    print("\n[3/5] Building CNN model...")
    model = build_model()
    model.summary()

    print("\n[4/5] Training model...")
    history = train(model,
                    X_train, y_train_oh,
                    X_val,   y_val_oh)
    plot_history(history)

    print("\n[5/5] Evaluating model...")
    evaluate(model, X_test, y_test_oh, y_test)

    print("\n✅ Done! Model saved to model/cnn_model.h5")


if __name__ == "__main__":
    main()