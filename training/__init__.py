"""
Training module for Left Atrium Segmentation Pipeline.

This module provides:
- Loss functions (Dice, BCE, Focal, Boundary)
- Combined loss computation
- Training loop with all features
- Augmentations integration
"""

from training.losses import (
    DiceLoss,
    BCEWithLogitsLoss,
    FocalLoss,
    BoundaryLoss,
    DiffusionLoss,
    CombinedLoss,
)
from training.train import Trainer, TrainingConfig
from training.augmentations import get_train_transforms, get_val_transforms

__all__ = [
    "DiceLoss",
    "BCEWithLogitsLoss",
    "FocalLoss",
    "BoundaryLoss",
    "DiffusionLoss",
    "CombinedLoss",
    "Trainer",
    "TrainingConfig",
    "get_train_transforms",
    "get_val_transforms",
]
