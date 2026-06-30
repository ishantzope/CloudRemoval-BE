import numpy as np
import cv2
import matplotlib.pyplot as plt

def create_comparison_image(
    original: np.ndarray,
    mask: np.ndarray,
    reconstructed: np.ndarray,
    output_path: str = None
) -> np.ndarray:
    """
    Creates a side-by-side comparison image:
    [ Cloudy Original ]  |  [ Cloud Mask Overlay ]  |  [ Reconstructed Clear ]
    """
    # Ensure images have same height/width
    h, w = original.shape[:2]
    
    # 1. Cloudy original (ensure 3 channels BGR)
    orig_bgr = original.copy()
    if len(orig_bgr.shape) == 2:
        orig_bgr = cv2.cvtColor(orig_bgr, cv2.COLOR_GRAY2BGR)
        
    # 2. Mask overlay (red translucent mask)
    mask_bgr = orig_bgr.copy()
    # Mask is binary, make it red where mask > 0
    red_overlay = np.zeros_like(orig_bgr)
    red_overlay[:, :] = [0, 0, 255] # Red in BGR
    
    # Mask condition
    binary_mask = (mask > 0).astype(np.uint8)
    if len(binary_mask.shape) == 3:
        binary_mask = binary_mask[:, :, 0]
        
    # Overlay with opacity 0.5
    mask_indices = binary_mask == 1
    mask_bgr[mask_indices] = cv2.addWeighted(
        orig_bgr[mask_indices], 0.5, 
        red_overlay[mask_indices], 0.5, 0
    )
    
    # 3. Reconstructed (ensure 3 channels BGR)
    recon_bgr = reconstructed.copy()
    if len(recon_bgr.shape) == 2:
        recon_bgr = cv2.cvtColor(recon_bgr, cv2.COLOR_GRAY2BGR)
        
    # Concatenate horizontally
    comparison = np.hstack([orig_bgr, mask_bgr, recon_bgr])
    
    # Add borders
    divider = np.ones((h, 5, 3), dtype=np.uint8) * 255 # White line
    comparison = np.hstack([orig_bgr, divider, mask_bgr, divider, recon_bgr])
    
    if output_path:
        cv2.imwrite(output_path, comparison)
        
    return comparison
