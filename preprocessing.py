"""
preprocessing.py
Image Preprocessing for CNN Training & Inference
Mondeep Paul | O24MCA111879 | MCA 4th Semester
Chandigarh University
"""

import numpy as np
import cv2
import os
from sklearn.model_selection import train_test_split

IMAGE_SIZE   = 224
RANDOM_STATE = 42


def normalize_image(image: np.ndarray) -> np.ndarray:
    """
    Normalizes pixel values from [0,255] to [0.0, 1.0]

    Args:
        image : Raw uint8 NumPy array

    Returns:
        float32 array with values in [0, 1]
    """
    return image.astype(np.float32) / 255.0


def expand_dims(image: np.ndarray) -> np.ndarray:
    """
    Adds channel dimension for CNN.
    Shape: (224, 224) → (224, 224, 1)

    Args:
        image : 2D grayscale array

    Returns:
        3D array with channel axis
    """
    return np.expand_dims(image, axis=-1)


def prepare_single_image(image: np.ndarray) -> np.ndarray:
    """
    Fully prepares one image for CNN prediction.
    (224,224) → (1, 224, 224, 1)

    Pipeline:
    1. Normalize to [0, 1]
    2. Add channel: (224,224,1)
    3. Add batch:   (1,224,224,1)

    Args:
        image : Raw 2D grayscale array

    Returns:
        4D batch array for model.predict()
    """
    img = normalize_image(image)    # normalize
    img = expand_dims(img)          # (224,224,1)
    img = np.expand_dims(img, 0)    # (1,224,224,1)
    return img


def load_image(path: str,
               size: int = IMAGE_SIZE) -> np.ndarray:
    """
    Loads one image from disk and normalizes it.

    Args:
        path : Image file path
        size : Target resize dimension

    Returns:
        Normalized float32 array (size, size)
    """
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Cannot load: {path}")
    img = cv2.resize(img, (size, size),
                     interpolation=cv2.INTER_AREA)
    return img.astype(np.float32) / 255.0


def load_dataset(dataset_dir: str,
                 image_size: int = IMAGE_SIZE):
    """
    Loads full dataset from folder structure:

        dataset/
        ├── malware/   → label 1
        └── benign/    → label 0

    Args:
        dataset_dir : Root dataset folder
        image_size  : Target image size

    Returns:
        X : Images array (N, size, size, 1)
        y : Labels array (N,)
    """
    X, y = [], []
    classes = {"benign": 0, "malware": 1}

    for cls_name, label in classes.items():
        cls_dir = os.path.join(dataset_dir, cls_name)
        if not os.path.exists(cls_dir):
            print(f"Warning: {cls_dir} not found")
            continue

        files = [
            f for f in os.listdir(cls_dir)
            if f.lower().endswith(
                (".png", ".jpg", ".jpeg", ".bmp"))
        ]
        print(f"Loading {cls_name}: {len(files)} images")

        for fname in files:
            fpath = os.path.join(cls_dir, fname)
            try:
                img = load_image(fpath, image_size)
                img = expand_dims(img)  # (H,W,1)
                X.append(img)
                y.append(label)
            except Exception as e:
                print(f"  Skip {fname}: {e}")

    if not X:
        raise RuntimeError(
            "No images found! Check dataset/ folder."
        )

    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.int32)
    print(f"Total: {len(X)} samples loaded")
    return X, y


def split_dataset(X, y,
                  test_size=0.2,
                  val_size=0.1):
    """
    Splits dataset into train / val / test.

    Args:
        X         : Images
        y         : Labels
        test_size : Test fraction (default 20%)
        val_size  : Validation fraction (default 10%)

    Returns:
        X_train, X_val, X_test,
        y_train, y_val, y_test
    """
    X_tv, X_test, y_tv, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=RANDOM_STATE,
        stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_tv, y_tv,
        test_size=val_size,
        random_state=RANDOM_STATE,
        stratify=y_tv
    )
    print(f"Train: {len(X_train)} | "
          f"Val: {len(X_val)} | "
          f"Test: {len(X_test)}")
    return X_train, X_val, X_test, y_train, y_val, y_test


# ── Quick test ─────────────────────────────────────────
if __name__ == "__main__":
    dummy = np.random.randint(0, 255, (224,224),
                              dtype=np.uint8)
    out   = prepare_single_image(dummy)
    print(f"Input  shape : (224, 224)")
    print(f"Output shape : {out.shape}")
    print(f"Value range  : {out.min():.2f} – {out.max():.2f}")
    print("preprocessing.py working correctly!")