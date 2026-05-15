"""
Data Augmentations for Left Atrium Segmentation.

This module provides augmentation pipelines using Albumentations library.
Includes standard medical imaging augmentations and ultrasound-specific
augmentations like speckle noise.
"""

from typing import Any, Callable, Dict, List, Optional, Tuple

import albumentations as A
from albumentations.pytorch import ToTensorV2
import cv2
import numpy as np


class SpeckleNoise(A.ImageOnlyTransform):
    """
    Apply speckle noise to simulate ultrasound artifacts.
    
    Speckle noise is multiplicative noise following:
        noisy = image + image * noise
    where noise ~ N(0, variance)
    
    Args:
        variance: Variance of the Gaussian noise.
    """
    
    def __init__(
        self,
        variance: float = 0.05,
        always_apply: bool = False,
        p: float = 0.5,
    ):
        # Use keyword args to avoid positional-argument mismatch across
        # different albumentations versions (some reorder p/always_apply).
        super().__init__(always_apply=always_apply, p=p)
        self.variance = variance
    
    def apply(self, img: np.ndarray, **params) -> np.ndarray:
        """Apply speckle noise to image."""
        noise = np.random.randn(*img.shape) * np.sqrt(self.variance)
        noisy_img = img + img * noise
        noisy_img = np.clip(noisy_img, 0, 1 if img.max() <= 1 else 255)
        return noisy_img.astype(img.dtype)
    
    def get_transform_init_args_names(self) -> Tuple[str, ...]:
        return ("variance",)


class UltrasoundIntensityShift(A.ImageOnlyTransform):
    """
    Simulate ultrasound gain variations by shifting intensities.
    
    Args:
        shift_limit: Maximum shift as fraction of image range.
    """
    
    def __init__(
        self,
        shift_limit: float = 0.1,
        always_apply: bool = False,
        p: float = 0.5,
    ):
        super().__init__(always_apply=always_apply, p=p)
        self.shift_limit = shift_limit
    
    def apply(self, img: np.ndarray, **params) -> np.ndarray:
        """Apply intensity shift."""
        shift = np.random.uniform(-self.shift_limit, self.shift_limit)
        max_val = 1 if img.max() <= 1 else 255
        shifted = img + shift * max_val
        return np.clip(shifted, 0, max_val).astype(img.dtype)
    
    def get_transform_init_args_names(self) -> Tuple[str, ...]:
        return ("shift_limit",)


class ShadowAugmentation(A.ImageOnlyTransform):
    """
    Simulate ultrasound shadows by darkening random regions.
    
    Args:
        num_shadows: Maximum number of shadow regions.
        shadow_intensity: Intensity reduction factor (0-1).
    """
    
    def __init__(
        self,
        num_shadows: int = 3,
        shadow_intensity: float = 0.3,
        always_apply: bool = False,
        p: float = 0.3,
    ):
        super().__init__(always_apply=always_apply, p=p)
        self.num_shadows = num_shadows
        self.shadow_intensity = shadow_intensity
    
    def apply(self, img: np.ndarray, **params) -> np.ndarray:
        """Apply shadow augmentation."""
        h, w = img.shape[:2]
        n_shadows = np.random.randint(1, self.num_shadows + 1)
        
        mask = np.ones((h, w), dtype=np.float32)
        
        for _ in range(n_shadows):
            # Random ellipse shadow
            center_x = np.random.randint(0, w)
            center_y = np.random.randint(0, h)
            axis_x = np.random.randint(w // 8, w // 3)
            axis_y = np.random.randint(h // 8, h // 3)
            angle = np.random.randint(0, 180)
            
            shadow_mask = np.zeros((h, w), dtype=np.uint8)
            cv2.ellipse(
                shadow_mask,
                (center_x, center_y),
                (axis_x, axis_y),
                angle,
                0, 360,
                255,
                -1
            )
            
            # Gaussian blur for soft edges
            shadow_mask = cv2.GaussianBlur(shadow_mask, (31, 31), 0)
            shadow_mask = shadow_mask.astype(np.float32) / 255.0
            
            intensity = np.random.uniform(self.shadow_intensity, 1.0)
            mask = mask * (1 - shadow_mask * (1 - intensity))
        
        if img.ndim == 3:
            mask = mask[:, :, np.newaxis]
        
        return (img * mask).astype(img.dtype)
    
    def get_transform_init_args_names(self) -> Tuple[str, ...]:
        return ("num_shadows", "shadow_intensity")


def get_train_transforms(config: Dict[str, Any]) -> A.Compose:
    """
    Get training augmentation pipeline.
    
    Args:
        config: Configuration dictionary with augmentation settings.
        
    Returns:
        Albumentations Compose transform.
    """
    aug_config = config.get("augmentation", {})
    image_config = config.get("image", {})
    
    transforms_list = []
    
    # Resize (always applied)
    height = image_config.get("height", 256)
    width = image_config.get("width", 256)
    transforms_list.append(A.Resize(height=height, width=width))
    
    if not aug_config.get("enabled", True):
        transforms_list.append(ToTensorV2())
        return A.Compose(transforms_list)
    
    # Horizontal flip
    hflip = aug_config.get("horizontal_flip", {})
    if hflip.get("enabled", True):
        transforms_list.append(A.HorizontalFlip(p=hflip.get("p", 0.5)))
    
    # Vertical flip
    vflip = aug_config.get("vertical_flip", {})
    if vflip.get("enabled", True):
        transforms_list.append(A.VerticalFlip(p=vflip.get("p", 0.3)))
    
    # Rotation
    rotation = aug_config.get("rotation", {})
    if rotation.get("enabled", True):
        transforms_list.append(
            A.Rotate(
                limit=rotation.get("limit", 15),
                p=rotation.get("p", 0.3),
                border_mode=cv2.BORDER_CONSTANT,
            )
        )
    
    # Scale/Zoom augmentation - use Affine to maintain size
    scale = aug_config.get("scale", {})
    if scale.get("enabled", False):
        scale_limit = scale.get("scale_limit", 0.15)
        transforms_list.append(
            A.Affine(
                scale=(1 - scale_limit, 1 + scale_limit),
                p=scale.get("p", 0.3),
                mode=cv2.BORDER_CONSTANT,
            )
        )
    
    # Elastic deformation
    elastic = aug_config.get("elastic_transform", {})
    if elastic.get("enabled", True):
        transforms_list.append(
            A.ElasticTransform(
                alpha=elastic.get("alpha", 120),
                sigma=elastic.get("sigma", 6),
                p=elastic.get("p", 0.3),
            )
        )
    
    # Brightness/Contrast
    bc = aug_config.get("brightness_contrast", {})
    if bc.get("enabled", True):
        transforms_list.append(
            A.RandomBrightnessContrast(
                brightness_limit=bc.get("brightness_limit", 0.2),
                contrast_limit=bc.get("contrast_limit", 0.2),
                p=bc.get("p", 0.3),
            )
        )
    
    # Speckle noise (ultrasound-specific)
    speckle = aug_config.get("speckle_noise", {})
    if speckle.get("enabled", True):
        transforms_list.append(
            SpeckleNoise(
                variance=speckle.get("variance", 0.05),
                p=speckle.get("p", 0.3),
            )
        )
    
    # Coarse dropout (updated API for newer albumentations versions)
    dropout = aug_config.get("coarse_dropout", {})
    if dropout.get("enabled", True):
        import albumentations
        from packaging import version
        
        # Check albumentations version for correct API
        if version.parse(albumentations.__version__) >= version.parse("2.0.0"):
            # Albumentations >= 2.0.0 uses new parameter names
            transforms_list.append(
                A.CoarseDropout(
                    num_holes_range=(1, dropout.get("max_holes", 8)),
                    hole_height_range=(8, dropout.get("max_height", 32)),
                    hole_width_range=(8, dropout.get("max_width", 32)),
                    fill=dropout.get("fill_value", 0),
                    p=dropout.get("p", 0.2),
                )
            )
        elif version.parse(albumentations.__version__) >= version.parse("1.4.0"):
            # Albumentations >= 1.4.0 but < 2.0.0
            transforms_list.append(
                A.CoarseDropout(
                    num_holes_range=(1, dropout.get("max_holes", 8)),
                    hole_height_range=(8, dropout.get("max_height", 32)),
                    hole_width_range=(8, dropout.get("max_width", 32)),
                    fill_value=dropout.get("fill_value", 0),
                    p=dropout.get("p", 0.2),
                )
            )
        else:
            # Fall back to older API (< 1.4.0)
            transforms_list.append(
                A.CoarseDropout(
                    max_holes=dropout.get("max_holes", 8),
                    max_height=dropout.get("max_height", 32),
                    max_width=dropout.get("max_width", 32),
                    fill_value=dropout.get("fill_value", 0),
                    p=dropout.get("p", 0.2),
                )
            )
    
    # Grid distortion
    grid = aug_config.get("grid_distortion", {})
    if grid.get("enabled", False):
        transforms_list.append(
            A.GridDistortion(
                num_steps=grid.get("num_steps", 5),
                distort_limit=grid.get("distort_limit", 0.3),
                p=grid.get("p", 0.3),
            )
        )
    
    # Gaussian blur
    transforms_list.append(A.GaussianBlur(blur_limit=(3, 5), p=0.1))
    
    # To tensor
    transforms_list.append(ToTensorV2())
    
    return A.Compose(transforms_list)


def get_val_transforms(config: Dict[str, Any]) -> A.Compose:
    """
    Get validation/test augmentation pipeline (only resize and normalize).
    
    Args:
        config: Configuration dictionary.
        
    Returns:
        Albumentations Compose transform.
    """
    image_config = config.get("image", {})
    height = image_config.get("height", 256)
    width = image_config.get("width", 256)
    
    return A.Compose([
        A.Resize(height=height, width=width),
        ToTensorV2(),
    ])


def get_preprocessing(config: Dict[str, Any]) -> Callable:
    """
    Get preprocessing function.
    
    Args:
        config: Configuration dictionary with preprocessing settings.
        
    Returns:
        Preprocessing function that takes an image array.
    """
    preprocess_config = config.get("preprocessing", {})
    
    def preprocess(image: np.ndarray) -> np.ndarray:
        """Apply preprocessing to image."""
        # Normalize to [0, 1]
        if preprocess_config.get("normalize", True):
            if image.max() > 1.0:
                image = image / 255.0
        
        # CLAHE (Contrast Limited Adaptive Histogram Equalization)
        clahe_config = preprocess_config.get("clahe", {})
        if clahe_config.get("enabled", True):
            # Convert to uint8 for CLAHE
            img_uint8 = (image * 255).astype(np.uint8)
            clahe = cv2.createCLAHE(
                clipLimit=clahe_config.get("clip_limit", 2.0),
                tileGridSize=tuple(clahe_config.get("tile_grid_size", [8, 8])),
            )
            img_uint8 = clahe.apply(img_uint8)
            image = img_uint8.astype(np.float32) / 255.0
        
        return image
    
    return preprocess


def smooth_mask(
    mask: np.ndarray, 
    kernel_size: int = 3
) -> np.ndarray:
    """
    Smooth binary mask using morphological operations.
    
    Args:
        mask: Binary mask array.
        kernel_size: Size of morphological kernel.
        
    Returns:
        Smoothed binary mask.
    """
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, 
        (kernel_size, kernel_size)
    )
    
    # Convert to uint8
    mask_uint8 = (mask * 255).astype(np.uint8)
    
    # Opening then closing to smooth
    mask_uint8 = cv2.morphologyEx(mask_uint8, cv2.MORPH_OPEN, kernel)
    mask_uint8 = cv2.morphologyEx(mask_uint8, cv2.MORPH_CLOSE, kernel)
    
    return (mask_uint8 > 127).astype(np.float32)
