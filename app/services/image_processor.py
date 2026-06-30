import numpy as np
import cv2
from PIL import Image
import os

def load_image(path: str) -> np.ndarray:
    """Loads an image (RGB/BGR or multispectral/GeoTIFF)."""
    if path.endswith(('.tif', '.tiff')):
        try:
            import rasterio
            with rasterio.open(path) as src:
                # Read all bands, transpose to (H, W, C)
                img = src.read()
                return np.transpose(img, (1, 2, 0))
        except ImportError:
            # Fallback to OpenCV if rasterio is not installed
            return cv2.imread(path)
    else:
        return cv2.imread(path)

def preprocess_for_model(img: np.ndarray, target_size=(256, 256)) -> np.ndarray:
    """Resizes and normalizes the image for deep learning model input."""
    # Resize
    img_resized = cv2.resize(img, target_size)
    # Normalize to [-1, 1] or [0, 1]
    img_normalized = img_resized.astype(np.float32) / 127.5 - 1.0
    return img_normalized

def postprocess_from_model(model_output: np.ndarray, original_size=None) -> np.ndarray:
    """Converts model output back to standard range [0, 255] and original size."""
    # Convert from [-1, 1] to [0, 255]
    img = ((model_output + 1.0) * 127.5).clip(0, 255).astype(np.uint8)
    if original_size:
        img = cv2.resize(img, (original_size[1], original_size[0]))
    return img
