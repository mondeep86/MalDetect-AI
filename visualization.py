"""
visualization.py
Binary File → Grayscale Image Converter
Mondeep Paul | O24MCA111879 | MCA 4th Semester
Chandigarh University
"""

import numpy as np
import cv2
import math


def binary_to_image(file_path: str,
                    image_size: int = 224) -> np.ndarray:
    """
    Reads a binary file and converts it to a
    normalized grayscale NumPy image array.

    Steps:
    1. Read file as bytes
    2. Convert to uint8 NumPy array
    3. Calculate width = sqrt(file_size)
    4. Reshape into 2D matrix
    5. Resize to image_size x image_size
    6. Normalize to [0.0, 1.0]

    Args:
        file_path  : Path to .exe/.dll/.bin file
        image_size : Output image dimensions (default 224)

    Returns:
        NumPy float32 array of shape (image_size, image_size)
    """
    # Step 1 — Read binary bytes
    with open(file_path, "rb") as f:
        binary_data = f.read()

    if len(binary_data) == 0:
        raise ValueError(f"File is empty: {file_path}")

    # Step 2 — Convert to NumPy uint8 array
    byte_array = np.frombuffer(binary_data, dtype=np.uint8)

    # Step 3 — Calculate image width
    total_bytes = len(byte_array)
    width = int(math.sqrt(total_bytes))
    if width == 0:
        width = 1

    # Step 4 — Reshape to 2D matrix (square)
    trimmed  = byte_array[: width * width]
    image_2d = trimmed.reshape(width, width)

    # Step 5 — Resize to 224x224
    image_resized = cv2.resize(
        image_2d,
        (image_size, image_size),
        interpolation=cv2.INTER_AREA
    )

    # Step 6 — Normalize to [0, 1]
    image_norm = image_resized.astype(np.float32) / 255.0

    return image_norm


def binary_to_image_bytes(file_bytes: bytes,
                           image_size: int = 224) -> np.ndarray:
    """
    Same as binary_to_image() but takes raw bytes.
    Used by Streamlit file uploader.

    Args:
        file_bytes : Raw bytes from uploaded file
        image_size : Output image dimensions

    Returns:
        NumPy float32 array of shape (image_size, image_size)
    """
    byte_array = np.frombuffer(file_bytes, dtype=np.uint8)

    if len(byte_array) == 0:
        raise ValueError("Uploaded file is empty.")

    total_bytes = len(byte_array)
    width = int(math.sqrt(total_bytes))
    if width == 0:
        width = 1

    trimmed  = byte_array[: width * width]
    image_2d = trimmed.reshape(width, width)

    image_resized = cv2.resize(
        image_2d,
        (image_size, image_size),
        interpolation=cv2.INTER_AREA
    )

    return image_resized.astype(np.float32) / 255.0


# ── Quick Test ─────────────────────────────────────────
if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        img = binary_to_image(sys.argv[1])
        print(f"Shape : {img.shape}")
        print(f"Min   : {img.min():.4f}")
        print(f"Max   : {img.max():.4f}")
        print("visualization.py working correctly!")
    else:
        print("Usage: python visualization.py sample.exe")