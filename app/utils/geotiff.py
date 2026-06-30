import numpy as np

try:
    import rasterio
    from rasterio.crs import CRS
    RASTERIO_AVAILABLE = True
except ImportError:
    RASTERIO_AVAILABLE = False

def read_geotiff(file_path: str):
    """
    Reads a GeoTIFF file and returns its multi-band image array, 
    coordinate reference system (CRS), and affine transform.
    """
    if not RASTERIO_AVAILABLE:
        raise ImportError("rasterio package is required to read GeoTIFF metadata. Install rasterio first.")
        
    with rasterio.open(file_path) as src:
        # Read all bands (Bands, Height, Width)
        data = src.read()
        # Transpose to (Height, Width, Bands)
        data_hwc = np.transpose(data, (1, 2, 0))
        
        meta = {
            "crs": src.crs.to_string() if src.crs else None,
            "transform": list(src.transform),
            "width": src.width,
            "height": src.height,
            "count": src.count,
            "dtype": str(src.dtypes[0])
        }
        return data_hwc, meta

def write_geotiff(output_path: str, data: np.ndarray, meta: dict):
    """
    Writes a NumPy array as a GeoTIFF image preserving the CRS, 
    affine transform, and geospatial properties.
    """
    if not RASTERIO_AVAILABLE:
        raise ImportError("rasterio package is required to write GeoTIFF. Install rasterio first.")
        
    # data is (Height, Width, Bands)
    if len(data.shape) == 2:
        # If single band, expand dimensions
        data = np.expand_dims(data, axis=-1)
        
    height, width, bands = data.shape
    
    # Transpose back to (Bands, Height, Width) for rasterio
    data_chw = np.transpose(data, (2, 0, 1))
    
    crs_obj = CRS.from_string(meta["crs"]) if meta.get("crs") else None
    
    with rasterio.open(
        output_path,
        'w',
        driver='GTiff',
        height=height,
        width=width,
        count=bands,
        dtype=data.dtype,
        crs=crs_obj,
        transform=rasterio.Affine(*meta["transform"]) if meta.get("transform") else None,
    ) as dst:
        dst.write(data_chw)
        
    return output_path
