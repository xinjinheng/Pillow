# Multi-Spectral Image Fusion and Format Conversion Engine
# This module provides support for multi-spectral image processing, fusion, and format conversion

from __future__ import annotations

import numpy as np
from typing import Sequence, Dict, Any, Tuple, Optional
from . import Image


class MultiSpectralImage:
    """
    Represents a multi-spectral image with multiple bands and metadata
    """
    
    def __init__(self, bands: Sequence[Image.Image], metadata: Optional[Dict[str, Any]] = None):
        """
        Initialize a multi-spectral image from a sequence of bands
        
        :param bands: Sequence of single-band images (all must have the same size)
        :param metadata: Optional metadata dictionary containing wavelength, sensor parameters, etc.
        """
        # Validate all bands have the same size
        if not bands:
            raise ValueError("At least one band is required")
        
        size = bands[0].size
        for band in bands[1:]:
            if band.size != size:
                raise ValueError("All bands must have the same size")
        
        self.bands = list(bands)
        self.metadata = metadata or {}
        self.size = size
    
    def __len__(self) -> int:
        """Return the number of bands"""
        return len(self.bands)
    
    def __getitem__(self, index: int) -> Image.Image:
        """Get a specific band"""
        return self.bands[index]
    
    def split(self) -> Sequence[Image.Image]:
        """Return all bands"""
        return self.bands.copy()
    
    @classmethod
    def from_image(cls, image: Image.Image, metadata: Optional[Dict[str, Any]] = None) -> MultiSpectralImage:
        """
        Create a multi-spectral image from a multi-band image
        
        :param image: Multi-band image (e.g., RGB, RGBA, or other multi-band modes)
        :param metadata: Optional metadata dictionary
        """
        if image.mode in ['L', '1']:
            # Single band image
            return cls([image], metadata)
        else:
            # Multi-band image - split into individual bands
            bands = list(image.split())
            return cls(bands, metadata)


def parse_band_info(image: Image.Image) -> Dict[str, Any]:
    """
    Parse band information and metadata from an image
    
    :param image: Input image
    :return: Dictionary containing band information and metadata
    """
    metadata = {}
    
    # Extract EXIF metadata if available
    if hasattr(image, '_getexif'):
        exif = image._getexif()
        if exif:
            metadata['exif'] = exif
    
    # Extract format-specific metadata
    if hasattr(image, 'info'):
        metadata.update(image.info)
    
    # Extract band information
    metadata['bands'] = image.mode
    metadata['band_count'] = len(image.mode)
    metadata['size'] = image.size
    
    return metadata


def pca_fusion(bands: Sequence[Image.Image], num_components: int = 3) -> Tuple[np.ndarray, np.ndarray]:
    """
    Perform PCA fusion on multi-spectral bands
    
    :param bands: Sequence of single-band images
    :param num_components: Number of principal components to retain
    :return: Tuple of (fusion_result, eigenvectors)
    """
    # Convert bands to numpy arrays
    band_arrays = []
    for band in bands:
        band_arrays.append(np.array(band, dtype=np.float32))
    
    # Stack bands into a 3D array (height, width, bands)
    data = np.stack(band_arrays, axis=2)
    height, width, num_bands = data.shape
    
    # Reshape to 2D array (pixels, bands)
    data_2d = data.reshape(-1, num_bands)
    
    # Normalize data
    mean = np.mean(data_2d, axis=0)
    std = np.std(data_2d, axis=0)
    data_normalized = (data_2d - mean) / (std + 1e-8)
    
    # Compute covariance matrix
    covariance = np.cov(data_normalized, rowvar=False)
    
    # Compute eigenvalues and eigenvectors
    eigenvalues, eigenvectors = np.linalg.eig(covariance)
    
    # Sort eigenvectors by eigenvalues in descending order
    sorted_indices = np.argsort(eigenvalues)[::-1]
    eigenvectors = eigenvectors[:, sorted_indices]
    eigenvalues = eigenvalues[sorted_indices]
    
    # Select top num_components eigenvectors
    eigenvectors = eigenvectors[:, :num_components]
    
    # Project data onto principal components
    projected = np.dot(data_normalized, eigenvectors)
    
    # Reshape back to 3D array
    fused = projected.reshape(height, width, num_components)
    
    return fused, eigenvectors


def wavelet_fusion(bands: Sequence[Image.Image]) -> np.ndarray:
    """
    Perform wavelet fusion on multi-spectral bands
    
    :param bands: Sequence of single-band images
    :return: Fusion result as numpy array
    """
    # This is a simplified implementation - in real-world scenarios,
    # we would use a proper wavelet transform library like PyWavelets
    
    # For demonstration purposes, we'll use a simple average fusion
    # of the high-frequency components and select the best low-frequency component
    
    band_arrays = []
    for band in bands:
        band_arrays.append(np.array(band, dtype=np.float32))
    
    # Stack bands
    data = np.stack(band_arrays, axis=2)
    height, width, num_bands = data.shape
    
    # Simple fusion: average all bands
    fused = np.mean(data, axis=2)
    
    return fused


def weighted_fusion(bands: Sequence[Image.Image], weights: Optional[Sequence[float]] = None) -> Image.Image:
    """
    Perform weighted fusion of multi-spectral bands
    
    :param bands: Sequence of single-band images
    :param weights: Optional sequence of weights (one per band)
    :return: Fused image
    """
    if weights is None:
        # Equal weights if not provided
        weights = [1.0 / len(bands)] * len(bands)
    
    if len(weights) != len(bands):
        raise ValueError("Number of weights must match number of bands")
    
    # Convert bands to numpy arrays
    band_arrays = []
    for band in bands:
        band_arrays.append(np.array(band, dtype=np.float32))
    
    # Apply weights and sum
    fused = np.zeros_like(band_arrays[0])
    for i, (band, weight) in enumerate(zip(band_arrays, weights)):
        fused += band * weight
    
    # Normalize to 0-255 range
    fused_min = np.min(fused)
    fused_max = np.max(fused)
    if fused_max > fused_min:
        fused = ((fused - fused_min) / (fused_max - fused_min)) * 255
    
    # Convert back to Image
    return Image.fromarray(fused.astype(np.uint8), mode='L')


def fuse_and_convert(ms_image: MultiSpectralImage, target_format: str, **kwargs) -> Tuple[Image.Image, Dict[str, Any]]:
    """
    Fuse multi-spectral image bands and convert to target format
    
    :param ms_image: Multi-spectral image to process
    :param target_format: Target format (e.g., 'TIFF', 'JPEG2000', 'HDF5')
    :param kwargs: Additional parameters for fusion and conversion
    :return: Tuple of (converted_image, quality_report)
    """
    # Extract parameters
    fusion_method = kwargs.get('fusion_method', 'weighted')
    weights = kwargs.get('weights', None)
    compression = kwargs.get('compression', 'LZW')
    
    # Perform fusion based on selected method
    if fusion_method == 'pca':
        num_components = kwargs.get('num_components', 3)
        fused_array, eigenvectors = pca_fusion(ms_image.bands, num_components)
        
        # Convert to Image object
        if num_components == 1:
            fused_image = Image.fromarray(fused_array[:, :, 0].astype(np.uint8), mode='L')
        elif num_components == 3:
            fused_image = Image.fromarray(fused_array.astype(np.uint8), mode='RGB')
        else:
            # For more than 3 components, use multi-band mode
            fused_image = Image.merge(f'RGB{num_components-3}', [Image.fromarray(fused_array[:, :, i].astype(np.uint8)) for i in range(num_components)])
    
    elif fusion_method == 'wavelet':
        fused_array = wavelet_fusion(ms_image.bands)
        fused_image = Image.fromarray(fused_array.astype(np.uint8), mode='L')
    
    elif fusion_method == 'weighted':
        fused_image = weighted_fusion(ms_image.bands, weights)
        if len(ms_image.bands) == 3:
            # If 3 bands, merge into RGB
            fused_image = Image.merge('RGB', ms_image.bands)
    
    else:
        raise ValueError(f"Unknown fusion method: {fusion_method}")
    
    # Apply format-specific compression
    save_kwargs = {}
    if target_format == 'TIFF':
        save_kwargs['compression'] = compression
    elif target_format == 'JPEG2000':
        # JPEG2000 specific options
        save_kwargs['quality_mode'] = kwargs.get('quality_mode', 'dB')
        save_kwargs['quality_layers'] = kwargs.get('quality_layers', None)
    
    # Generate quality report
    quality_report = {
        'original_bands': len(ms_image),
        'fused_bands': len(fused_image.mode),
        'fusion_method': fusion_method,
        'target_format': target_format,
        'compression': compression,
        'image_size': fused_image.size
    }
    
    return fused_image, quality_report


def reverse_conversion(fused_image: Image.Image, original_bands: int, eigenvectors: Optional[np.ndarray] = None) -> MultiSpectralImage:
    """
    Reverse the fusion process to recover original bands
    
    :param fused_image: Fused image
    :param original_bands: Number of original bands
    :param eigenvectors: Eigenvectors from PCA fusion (if applicable)
    :return: Recovered multi-spectral image
    """
    # This is a simplified implementation
    # For PCA, we would use the eigenvectors to reverse the projection
    
    if eigenvectors is not None:
        # PCA reverse conversion
        fused_array = np.array(fused_image, dtype=np.float32)
        height, width, num_components = fused_array.shape
        
        # Reshape to 2D
        fused_2d = fused_array.reshape(-1, num_components)
        
        # Reverse projection
        recovered_2d = np.dot(fused_2d, eigenvectors.T)
        
        # Reshape back to 3D
        recovered = recovered_2d.reshape(height, width, original_bands)
        
        # Convert to Image objects
        bands = []
        for i in range(original_bands):
            band = recovered[:, :, i]
            # Normalize to 0-255
            band_min = np.min(band)
            band_max = np.max(band)
            if band_max > band_min:
                band = ((band - band_min) / (band_max - band_min)) * 255
            bands.append(Image.fromarray(band.astype(np.uint8), mode='L'))
        
        return MultiSpectralImage(bands)
    
    else:
        # For other fusion methods, we'll create dummy bands
        # This is a placeholder - real implementation would vary
        bands = [fused_image.copy() for _ in range(original_bands)]
        return MultiSpectralImage(bands)
