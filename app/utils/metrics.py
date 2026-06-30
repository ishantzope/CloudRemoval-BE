import numpy as np
import cv2
from skimage.metrics import structural_similarity as ssim

def calculate_psnr(img1: np.ndarray, img2: np.ndarray) -> float:
    """Calculates Peak Signal-to-Noise Ratio (PSNR)."""
    # Convert to float32
    i1 = img1.astype(np.float32)
    i2 = img2.astype(np.float32)
    
    mse = np.mean((i1 - i2) ** 2)
    if mse == 0:
        return float('inf')
        
    max_pixel = 255.0
    psnr = 20 * np.log10(max_pixel / np.sqrt(mse))
    return psnr

def calculate_ssim(img1: np.ndarray, img2: np.ndarray) -> float:
    """Calculates Structural Similarity Index (SSIM)."""
    # If image is multichannel (e.g. RGB)
    if len(img1.shape) == 3:
        # Calculate channel-wise average ssim
        ch_ssims = []
        for c in range(img1.shape[2]):
            s_val, _ = ssim(img1[:, :, c], img2[:, :, c], full=True)
            ch_ssims.append(s_val)
        return np.mean(ch_ssims)
    else:
        s_val, _ = ssim(img1, img2, full=True)
        return s_val

def calculate_sam(img1: np.ndarray, img2: np.ndarray) -> float:
    """
    Calculates Spectral Angle Mapper (SAM) in radians.
    SAM measures the spectral similarity between two multispectral/RGB vectors.
    """
    # Flatten spatial dimensions
    i1 = img1.astype(np.float32).reshape(-1, img1.shape[-1])
    i2 = img2.astype(np.float32).reshape(-1, img2.shape[-1])
    
    # Compute dot products and norms
    dot_product = np.sum(i1 * i2, axis=1)
    norm_i1 = np.linalg.norm(i1, axis=1)
    norm_i2 = np.linalg.norm(i2, axis=1)
    
    # Avoid division by zero
    denominator = norm_i1 * norm_i2
    valid_mask = denominator > 0
    
    cos_theta = np.zeros(dot_product.shape)
    cos_theta[valid_mask] = dot_product[valid_mask] / denominator[valid_mask]
    
    # Clip to avoid numerical precision errors outside [-1, 1]
    cos_theta = np.clip(cos_theta, -1.0, 1.0)
    
    # Spectral angle in radians
    theta = np.arccos(cos_theta)
    
    return np.mean(theta)
