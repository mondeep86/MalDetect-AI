"""
create_demo_model.py
Creates a working CNN model without needing dataset.
Mondeep Paul | O24MCA111879 | MCA 4th Semester
Chandigarh University
Run: python create_demo_model.py
"""

import os
import numpy as np
import tensorflow as tf
from tensorflow.keras import Sequential, layers, optimizers
from tensorflow.keras.utils import to_categorical

print("=" * 50)
print("  Creating Demo CNN Model")
print("  Mondeep Paul | O24MCA111879")
print("  Chandigarh University")
print("=" * 50)

IMAGE_SIZE  = 64
NUM_CLASSES = 2
NUM_SAMPLES = 500
MODEL_DIR   = "model"

os.makedirs(MODEL_DIR, exist_ok=True)

# Step 1 — Generate fake training images
print("\n[1/4] Generating training data...")
np.random.seed(42)

# Malware images — high entropy random pattern
malware = []
for i in range(NUM_SAMPLES // 2):
    img = np.random.randint(
        0, 255,
        (IMAGE_SIZE, IMAGE_SIZE),
        dtype=np.uint8
    ).astype(np.float32) / 255.0
    malware.append(img)

# Benign images — structured gradient pattern
benign = []
for i in range(NUM_SAMPLES // 2):
    img = np.zeros(
        (IMAGE_SIZE, IMAGE_SIZE),
        dtype=np.float32
    )
    for r in range(IMAGE_SIZE):
        for c in range(IMAGE_SIZE):
            v = (r + c) / (2 * IMAGE_SIZE)
            n = np.random.normal(0, 0.05)
            img[r, c] = np.clip(v + n, 0, 1)
    benign.append(img)

# Combine
X = np.array(malware + benign, dtype=np.float32)
y = np.array(
    [1] * (NUM_SAMPLES // 2) +
    [0] * (NUM_SAMPLES // 2),
    dtype=np.int32
)

# Add channel dimension
X = np.expand_dims(X, axis=-1)

# Shuffle
idx = np.random.permutation(len(X))
X   = X[idx]
y   = y[idx]

# One-hot encode
y_oh = to_categorical(y, NUM_CLASSES)

# Split train and test
split   = int(0.8 * len(X))
X_train = X[:split]
y_train = y_oh[:split]
X_test  = X[split:]
y_test  = y_oh[split:]

print(f"  Train : {len(X_train)} samples")
print(f"  Test  : {len(X_test)} samples")

# Step 2 — Build CNN
print("\n[2/4] Building CNN model...")

model = Sequential([
    layers.Conv2D(
        32, (3,3),
        activation="relu",
        padding="same",
        input_shape=(IMAGE_SIZE, IMAGE_SIZE, 1),
        name="conv1"
    ),
    layers.BatchNormalization(name="bn1"),
    layers.MaxPooling2D((2,2), name="pool1"),

    layers.Conv2D(
        64, (3,3),
        activation="relu",
        padding="same",
        name="conv2"
    ),
    layers.BatchNormalization(name="bn2"),
    layers.MaxPooling2D((2,2), name="pool2"),

    layers.Conv2D(
        128, (3,3),
        activation="relu",
        padding="same",
        name="conv3"
    ),
    layers.MaxPooling2D((2,2), name="pool3"),

    layers.Flatten(name="flatten"),
    layers.Dense(
        128,
        activation="relu",
        name="dense1"
    ),
    layers.Dropout(0.5, name="dropout"),
    layers.Dense(
        NUM_CLASSES,
        activation="softmax",
        name="output"
    ),
], name="MalDetect_CNN")

model.compile(
    optimizer=optimizers.Adam(learning_rate=0.001),
    loss="categorical_crossentropy",
    metrics=["accuracy"],
)

model.summary()

# Step 3 — Train
print("\n[3/4] Training model...")
print("  This takes 1 to 2 minutes. Please wait...")

model.fit(
    X_train, y_train,
    batch_size=32,
    epochs=10,
    validation_split=0.1,
    verbose=1,
)

# Step 4 — Save
print("\n[4/4] Saving model...")

save_path = os.path.join(MODEL_DIR, "cnn_model.h5")
model.save(save_path)

loss, acc = model.evaluate(X_test, y_test, verbose=0)

print(f"\n  Test Accuracy : {acc * 100:.1f}%")
print(f"  Test Loss     : {loss:.4f}")
print(f"\n✅ Model saved to: {save_path}")
print("\n" + "=" * 50)
print("  Done! Now run:")
print("  streamlit run app.py")
print("=" * 50)