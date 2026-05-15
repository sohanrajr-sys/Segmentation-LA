"""
DataLoader utilities for Left Atrium Segmentation.

This module provides functions to create PyTorch DataLoaders for training,
validation, and testing, with support for contrastive learning.
"""

from typing import Any, Dict, List, Optional, Tuple, Union
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

from data.dataset import (
    CAMUSDataset,
    CAMUSContrastiveDataset,
    get_patient_split,
)
from data.augmentations import (
    get_train_transforms,
    get_val_transforms,
    get_preprocessing,
)


def get_dataloaders(
    config: Dict[str, Any],
    return_datasets: bool = False,
) -> Union[
    Tuple[DataLoader, DataLoader, DataLoader],
    Tuple[DataLoader, DataLoader, DataLoader, 
          CAMUSDataset, CAMUSDataset, CAMUSDataset],
]:
    """
    Create DataLoaders for training, validation, and testing.
    
    Args:
        config: Configuration dictionary.
        return_datasets: If True, also return the dataset objects.
        
    Returns:
        Tuple of (train_loader, val_loader, test_loader) and optionally
        the corresponding dataset objects.
    """
    dataset_config = config.get("dataset", {})
    training_config = config.get("training", {})
    
    root_dir = dataset_config.get("root_dir", "./data/CAMUS")
    seed = config.get("experiment", {}).get("seed", 42)
    
    # Get patient splits
    splits = get_patient_split(
        root_dir=root_dir,
        train_ratio=dataset_config.get("train_split", 0.8),
        val_ratio=dataset_config.get("val_split", 0.1),
        test_ratio=dataset_config.get("test_split", 0.1),
        seed=seed,
    )
    
    # Get transforms
    train_transforms = get_train_transforms(config)
    val_transforms = get_val_transforms(config)
    preprocess_fn = get_preprocessing(config)
    
    # Common dataset kwargs
    common_kwargs = {
        "root_dir": root_dir,
        "views": dataset_config.get("views", ["A2C", "A4C"]),
        "phases": dataset_config.get("phases", ["ED", "ES"]),
        "target_structure": dataset_config.get("target_structure", "LA"),
        "image_size": (
            config.get("image", {}).get("height", 256),
            config.get("image", {}).get("width", 256),
        ),
        "preprocess_fn": preprocess_fn,
    }
    
    # Create datasets
    train_dataset = CAMUSDataset(
        **common_kwargs,
        split="train",
        transform=train_transforms,
        patient_ids=splits["train"],
    )
    
    val_dataset = CAMUSDataset(
        **common_kwargs,
        split="val",
        transform=val_transforms,
        patient_ids=splits["val"],
    )
    
    test_dataset = CAMUSDataset(
        **common_kwargs,
        split="test",
        transform=val_transforms,
        patient_ids=splits["test"],
    )
    
    # Create DataLoaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=training_config.get("batch_size", 8),
        shuffle=True,
        num_workers=training_config.get("num_workers", 4),
        pin_memory=training_config.get("pin_memory", True),
        drop_last=True,
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.get("evaluation", {}).get("batch_size", 16),
        shuffle=False,
        num_workers=training_config.get("num_workers", 4),
        pin_memory=training_config.get("pin_memory", True),
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=config.get("evaluation", {}).get("batch_size", 16),
        shuffle=False,
        num_workers=training_config.get("num_workers", 4),
        pin_memory=training_config.get("pin_memory", True),
    )
    
    if return_datasets:
        return (
            train_loader, val_loader, test_loader,
            train_dataset, val_dataset, test_dataset,
        )
    
    return train_loader, val_loader, test_loader


def get_contrastive_dataloaders(
    config: Dict[str, Any],
    return_datasets: bool = False,
) -> Union[
    Tuple[DataLoader, DataLoader, DataLoader],
    Tuple[DataLoader, DataLoader, DataLoader,
          CAMUSContrastiveDataset, CAMUSContrastiveDataset, CAMUSContrastiveDataset],
]:
    """
    Create DataLoaders for contrastive learning with A2C/A4C pairs.
    
    Args:
        config: Configuration dictionary.
        return_datasets: If True, also return the dataset objects.
        
    Returns:
        Tuple of (train_loader, val_loader, test_loader) and optionally
        the corresponding dataset objects.
    """
    dataset_config = config.get("dataset", {})
    training_config = config.get("training", {})
    
    root_dir = dataset_config.get("root_dir", "./data/CAMUS")
    seed = config.get("experiment", {}).get("seed", 42)
    
    # Get patient splits
    splits = get_patient_split(
        root_dir=root_dir,
        train_ratio=dataset_config.get("train_split", 0.8),
        val_ratio=dataset_config.get("val_split", 0.1),
        test_ratio=dataset_config.get("test_split", 0.1),
        seed=seed,
    )
    
    # Get transforms
    train_transforms = get_train_transforms(config)
    val_transforms = get_val_transforms(config)
    preprocess_fn = get_preprocessing(config)
    
    # Common dataset kwargs
    common_kwargs = {
        "root_dir": root_dir,
        "phases": dataset_config.get("phases", ["ED", "ES"]),
        "target_structure": dataset_config.get("target_structure", "LA"),
        "image_size": (
            config.get("image", {}).get("height", 256),
            config.get("image", {}).get("width", 256),
        ),
        "preprocess_fn": preprocess_fn,
    }
    
    # Create datasets
    train_dataset = CAMUSContrastiveDataset(
        **common_kwargs,
        split="train",
        transform=train_transforms,
        patient_ids=splits["train"],
    )
    
    val_dataset = CAMUSContrastiveDataset(
        **common_kwargs,
        split="val",
        transform=val_transforms,
        patient_ids=splits["val"],
    )
    
    test_dataset = CAMUSContrastiveDataset(
        **common_kwargs,
        split="test",
        transform=val_transforms,
        patient_ids=splits["test"],
    )
    
    # Custom collate function for contrastive batches
    def contrastive_collate_fn(batch: List[Dict]) -> Dict[str, torch.Tensor]:
        """Collate function for contrastive batches."""
        a2c_images = torch.stack([item["a2c_image"] for item in batch])
        a2c_masks = torch.stack([item["a2c_mask"] for item in batch])
        a4c_images = torch.stack([item["a4c_image"] for item in batch])
        a4c_masks = torch.stack([item["a4c_mask"] for item in batch])
        patient_ids = [item["patient_id"] for item in batch]
        phases = [item["phase"] for item in batch]
        
        return {
            "a2c_image": a2c_images,
            "a2c_mask": a2c_masks,
            "a4c_image": a4c_images,
            "a4c_mask": a4c_masks,
            "patient_id": patient_ids,
            "phase": phases,
        }
    
    # Create DataLoaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=training_config.get("batch_size", 8),
        shuffle=True,
        num_workers=training_config.get("num_workers", 4),
        pin_memory=training_config.get("pin_memory", True),
        drop_last=True,
        collate_fn=contrastive_collate_fn,
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.get("evaluation", {}).get("batch_size", 16),
        shuffle=False,
        num_workers=training_config.get("num_workers", 4),
        pin_memory=training_config.get("pin_memory", True),
        collate_fn=contrastive_collate_fn,
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=config.get("evaluation", {}).get("batch_size", 16),
        shuffle=False,
        num_workers=training_config.get("num_workers", 4),
        pin_memory=training_config.get("pin_memory", True),
        collate_fn=contrastive_collate_fn,
    )
    
    if return_datasets:
        return (
            train_loader, val_loader, test_loader,
            train_dataset, val_dataset, test_dataset,
        )
    
    return train_loader, val_loader, test_loader


def get_inference_dataloader(
    config: Dict[str, Any],
    image_paths: Optional[List[str]] = None,
) -> DataLoader:
    """
    Create DataLoader for inference on new images.
    
    Args:
        config: Configuration dictionary.
        image_paths: Optional list of image paths for inference.
        
    Returns:
        DataLoader for inference.
    """
    from data.augmentations import get_val_transforms, get_preprocessing
    
    transforms = get_val_transforms(config)
    preprocess_fn = get_preprocessing(config)
    
    if image_paths is not None:
        # Create simple dataset for provided images
        from data.dataset import SimpleInferenceDataset
        dataset = SimpleInferenceDataset(
            image_paths=image_paths,
            transform=transforms,
            preprocess_fn=preprocess_fn,
            image_size=(
                config.get("image", {}).get("height", 256),
                config.get("image", {}).get("width", 256),
            ),
        )
    else:
        # Use test set
        dataset_config = config.get("dataset", {})
        splits = get_patient_split(
            root_dir=dataset_config.get("root_dir", "./data/CAMUS"),
            seed=config.get("experiment", {}).get("seed", 42),
        )
        
        dataset = CAMUSDataset(
            root_dir=dataset_config.get("root_dir", "./data/CAMUS"),
            split="test",
            transform=transforms,
            preprocess_fn=preprocess_fn,
            patient_ids=splits["test"],
            image_size=(
                config.get("image", {}).get("height", 256),
                config.get("image", {}).get("width", 256),
            ),
        )
    
    return DataLoader(
        dataset,
        batch_size=config.get("evaluation", {}).get("batch_size", 16),
        shuffle=False,
        num_workers=config.get("training", {}).get("num_workers", 4),
        pin_memory=True,
    )
