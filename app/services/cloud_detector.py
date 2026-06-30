import numpy as np
import cv2

def detect_clouds_threshold(image_path: str) -> np.ndarray:
    """
    Detect clouds using classical threshold-based methods (brightness, whiteness, and saturation).
    For multispectral/RGB imagery, clouds are characterized by high reflectance in visible bands 
    (high whiteness) and low saturation.
    """
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Could not read image from path: {image_path}")
        
    # Convert BGR to HSV
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    
    # Calculate Whiteness: standard deviation of RGB bands should be low (clouds are gray/white)
    bgr_float = img.astype(np.float32)
    mean_val = np.mean(bgr_float, axis=2)
    std_val = np.std(bgr_float, axis=2)
    
    # Whiteness index: low standard deviation (flat spectrum) and high overall brightness
    whiteness_mask = (std_val < 25) & (mean_val > 175)
    
    # Saturation threshold: clouds have very low saturation
    low_saturation_mask = s < 55
    
    # Brightness threshold (Value in HSV)
    high_value_mask = v > 185
    
    # Combine masks
    cloud_mask = (whiteness_mask | high_value_mask) & low_saturation_mask
    
    # Post-processing: Morphological close to fill holes, open to remove noise
    kernel = np.ones((5, 5), np.uint8)
    cloud_mask_cleaned = cv2.morphologyEx(cloud_mask.astype(np.uint8) * 255, cv2.MORPH_CLOSE, kernel)
    cloud_mask_cleaned = cv2.morphologyEx(cloud_mask_cleaned, cv2.MORPH_OPEN, kernel)
    
    return cloud_mask_cleaned

def detect_clouds_satellite(img_data: np.ndarray, bands_mapping: dict = None) -> np.ndarray:
    """
    Detect clouds directly from a multi-band NumPy array (such as GeoTIFF LISS-IV).
    Bands mapping example: {'green': 0, 'red': 1, 'nir': 2}
    Calculates NDSI-like index and whiteness to identify clouds.
    """
    if bands_mapping is None or len(img_data.shape) < 3:
        # Fallback to mean thresholding
        mean_img = np.mean(img_data, axis=2) if len(img_data.shape) == 3 else img_data
        return (mean_img > 180).astype(np.uint8) * 255
        
    green = img_data[:, :, bands_mapping['green']].astype(np.float32)
    red = img_data[:, :, bands_mapping['red']].astype(np.float32)
    nir = img_data[:, :, bands_mapping['nir']].astype(np.float32)
    
    # LISS-IV Cloud Index (LCI):
    # Clouds typically have high reflectance in Green and Red, and moderate in NIR.
    # Whiteness in LISS-IV bands:
    mean_vis = (green + red) / 2.0
    vis_diff = np.abs(green - red)
    
    # Clouds: high visible mean and low difference between green and red bands
    whiteness = (mean_vis > 170) & (vis_diff < 20)
    
    # NDVI can help filter out highly reflective vegetation (which is bright in NIR but low in Red)
    ndvi = (nir - red) / (nir + red + 1e-6)
    not_vegetation = ndvi < 0.2
    
    cloud_mask = whiteness & not_vegetation
    
    # Clean mask using morphological operations
    kernel = np.ones((3, 3), np.uint8)
    mask_cleaned = cv2.morphologyEx(cloud_mask.astype(np.uint8) * 255, cv2.MORPH_CLOSE, kernel)
    
    return mask_cleaned
