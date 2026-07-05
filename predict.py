"""
predict.py
Malware Prediction Engine
Mondeep Paul | O24MCA111879 | MCA 4th Semester
Chandigarh University

Usage: python predict.py sample.exe
"""

import os
import sys
import hashlib
import numpy as np

from visualization  import binary_to_image
from preprocessing  import prepare_single_image

MODEL_PATH  = os.path.join("model", "cnn_model.h5")
CLASS_NAMES = {0: "Benign", 1: "Malware"}


def load_model(path=MODEL_PATH):
    """Loads trained CNN model from disk."""
    import tensorflow as tf
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Model not found: {path}\n"
            "Run train_model.py first!"
        )
    return tf.keras.models.load_model(path)


def sha256_hash(file_path: str) -> str:
    """Computes SHA-256 hash of a file."""
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(
            lambda: f.read(8192), b""
        ):
            h.update(chunk)
    return h.hexdigest()


def predict_file(file_path: str,
                 model=None) -> dict:
    """
    Full prediction pipeline for one file.

    Steps:
    1. Validate file exists
    2. Compute SHA-256 hash
    3. Convert binary → grayscale image
    4. Preprocess: (224,224) → (1,224,224,1)
    5. model.predict()
    6. Return result dict

    Args:
        file_path : Path to binary file
        model     : Pre-loaded model (optional)

    Returns:
        dict with filename, sha256, label,
        confidence, is_malware, all_probs
    """
    if model is None:
        model = load_model()

    if not os.path.exists(file_path):
        raise FileNotFoundError(
            f"File not found: {file_path}"
        )

    # File info
    size     = os.path.getsize(file_path)
    name     = os.path.basename(file_path)
    sha      = sha256_hash(file_path)

    # Binary → image
    image    = binary_to_image(file_path)

    # Preprocess for CNN
    batch    = prepare_single_image(image)

    # Predict
    probs    = model.predict(batch, verbose=0)[0]
    idx      = int(np.argmax(probs))
    conf     = float(probs[idx])
    label    = CLASS_NAMES[idx]

    return {
        "filename":    name,
        "sha256":      sha,
        "file_size":   f"{size/1024:.2f} KB",
        "label":       label,
        "confidence":  round(conf * 100, 2),
        "is_malware":  idx == 1,
        "all_probs": {
            "Benign":  round(float(probs[0])*100, 2),
            "Malware": round(float(probs[1])*100, 2),
        },
    }


def print_result(result: dict):
    """Prints prediction result to terminal."""
    print("\n" + "="*45)
    print("  MALWARE DETECTION RESULT")
    print("="*45)
    print(f"  File      : {result['filename']}")
    print(f"  Size      : {result['file_size']}")
    print(f"  SHA-256   : {result['sha256'][:28]}...")
    print("-"*45)
    status = ("🚨 MALWARE"
              if result["is_malware"]
              else "✅ CLEAN")
    print(f"  Status    : {status}")
    print(f"  Label     : {result['label']}")
    print(f"  Confidence: {result['confidence']}%")
    print(f"  Benign %  : {result['all_probs']['Benign']}%")
    print(f"  Malware % : {result['all_probs']['Malware']}%")
    print("="*45)


# ── CLI ────────────────────────────────────────────────
if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python predict.py <file.exe>")
        sys.exit(1)

    result = predict_file(sys.argv[1])
    print_result(result)