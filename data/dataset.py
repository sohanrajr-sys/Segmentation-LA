"""
CAMUS Dataset Loader for Left Atrium Segmentation.

This module provides PyTorch Dataset classes for loading the CAMUS
(Cardiac Acquisitions for Multi-structure Ultrasound Segmentation) dataset.

The CAMUS dataset contains:
- 2D echocardiographic images
- A2C (Apical 2-Chamber) and A4C (Apical 4-Chamber) views
- ED (End-Diastole) and ES (End-Systole) phases
- Ground truth segmentations for LV, MYO, and LA

Dataset structure expected (NIfTI format):
    CAMUS/
    ├── database_nifti/
    │   ├── patient0001/
    │   │   ├── patient0001_2CH_ED.nii.gz
    │   │   ├── patient0001_2CH_ED_gt.nii.gz
    │   │   ├── patient0001_2CH_ES.nii.gz
    │   │   ├── patient0001_2CH_ES_gt.nii.gz
    │   │   ├── patient0001_4CH_ED.nii.gz
    │   │   ├── patient0001_4CH_ED_gt.nii.gz
    │   │   ├── patient0001_4CH_ES.nii.gz
    │   │   └── patient0001_4CH_ES_gt.nii.gz
    │   ├── patient0002/
    │   │   └── ...
    │   └── ...
    └── ...

Also supports legacy MHD/RAW format.
"""

import os
import re
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

# Try to import nibabel for NIfTI support
try:
    import nibabel as nib
    NIBABEL_AVAILABLE = True
except ImportError:
    NIBABEL_AVAILABLE = False

# Try to import SimpleITK for MHD support
try:
    import SimpleITK as sitk
    SITK_AVAILABLE = True
except ImportError:
    SITK_AVAILABLE = False


class CAMUSDataset(Dataset):
    """
    PyTorch Dataset for CAMUS echocardiography data.
    
    This dataset loads 2D ultrasound images and their corresponding
    segmentation masks for the Left Atrium (LA).
    
    Args:
        root_dir: Root directory of the CAMUS dataset.
        split: Data split to use ('train', 'val', 'test').
        views: List of views to include ('A2C', 'A4C', or both).
        phases: List of cardiac phases to include ('ED', 'ES', or both).
        target_structure: Target structure for segmentation ('LA', 'LV', 'MYO').
        transform: Optional transform to apply to images and masks.
        image_size: Target size for images (height, width).
        preprocess_fn: Optional preprocessing function.
        patient_ids: Optional list of specific patient IDs to include.
    """
    
    # Label mapping for CAMUS ground truth
    # 0: Background, 1: LV cavity, 2: Myocardium, 3: LA cavity
    LABEL_MAP = {
        "background": 0,
        "LV": 1,
        "MYO": 2,
        "LA": 3,
    }
    
    def __init__(
        self,
        root_dir: Union[str, Path],
        split: str = "train",
        views: List[str] = ["A2C", "A4C"],
        phases: List[str] = ["ED", "ES"],
        target_structure: str = "LA",
        transform: Optional[Callable] = None,
        image_size: Tuple[int, int] = (256, 256),
        preprocess_fn: Optional[Callable] = None,
        patient_ids: Optional[List[str]] = None,
    ):
        super().__init__()
        
        self.root_dir = Path(root_dir)
        
        # Check for database_nifti subdirectory (standard CAMUS structure)
        if (self.root_dir / "database_nifti").exists():
            self.data_dir = self.root_dir / "database_nifti"
            self.file_format = "nifti"
        elif any(self.root_dir.glob("patient*/*.nii.gz")):
            self.data_dir = self.root_dir
            self.file_format = "nifti"
        elif any(self.root_dir.glob("patient*/*.mhd")):
            self.data_dir = self.root_dir
            self.file_format = "mhd"
        else:
            # Default to root_dir
            self.data_dir = self.root_dir
            self.file_format = "nifti"
        
        self.split = split
        self.views = views
        self.phases = phases
        self.target_structure = target_structure
        self.transform = transform
        self.image_size = image_size
        self.preprocess_fn = preprocess_fn
        
        # Get label value for target structure
        self.target_label = self.LABEL_MAP.get(target_structure, 3)
        
        # Collect all samples
        self.samples = self._collect_samples(patient_ids)
        
        if len(self.samples) == 0:
            raise ValueError(
                f"No samples found in {root_dir}. "
                f"Checked data directory: {self.data_dir}. "
                "Please check the dataset path and structure."
            )
    
    def _collect_samples(
        self, 
        patient_ids: Optional[List[str]] = None
    ) -> List[Dict[str, str]]:
        """
        Collect all valid image-mask pairs from the dataset.
        
        Supports two CAMUS formats:
        1. Sequence format: patient0001_2CH_half_sequence.nii.gz (multiple frames) - PREFERRED
        2. Standard format: patient0001_2CH_ED.nii.gz (single frame per file)
        
        Returns:
            List of dictionaries containing paths to images and masks.
        """
        samples = []
        
        # Get all patient directories from data_dir
        if patient_ids is not None:
            patient_dirs = [self.data_dir / pid for pid in patient_ids]
        else:
            patient_dirs = sorted([
                d for d in self.data_dir.iterdir() 
                if d.is_dir() and d.name.startswith("patient")
            ])
        
        # View mapping (2CH = A2C, 4CH = A4C)
        view_map = {"A2C": "2CH", "A4C": "4CH"}
        
        # File extension based on format
        ext = ".nii.gz" if self.file_format == "nifti" else ".mhd"
        
        for patient_dir in patient_dirs:
            patient_id = patient_dir.name
            
            for view in self.views:
                view_code = view_map.get(view, view)
                
                # FIRST try sequence format (preferred - more data)
                found_sequence = False
                sequence_patterns = [
                    f"{patient_id}_{view_code}_half_sequence{ext}",
                    f"{patient_id}_{view_code}_sequence{ext}",
                    f"{patient_id}_{view_code}{ext}",
                ]
                
                for seq_pattern in sequence_patterns:
                    image_path = patient_dir / seq_pattern
                    mask_path = patient_dir / seq_pattern.replace(ext, f"_gt{ext}")
                    
                    if image_path.exists() and mask_path.exists():
                        # Load to get number of frames
                        if NIBABEL_AVAILABLE:
                            img = nib.load(str(image_path))
                            num_frames = img.shape[-1] if len(img.shape) == 3 else 1
                        else:
                            num_frames = 1
                        
                        # Only use sequence if it has multiple frames
                        if num_frames > 1:
                            found_sequence = True
                            # Add each frame as a separate sample
                            for frame_idx in range(num_frames):
                                samples.append({
                                    "patient_id": patient_id,
                                    "view": view,
                                    "phase": f"frame_{frame_idx}",
                                    "image_path": str(image_path),
                                    "mask_path": str(mask_path),
                                    "frame_idx": frame_idx,
                                })
                            break  # Found sequence file
                
                # Fall back to standard format (ED/ES) only if no sequence found
                if not found_sequence:
                    for phase in self.phases:
                        image_name = f"{patient_id}_{view_code}_{phase}{ext}"
                        mask_name = f"{patient_id}_{view_code}_{phase}_gt{ext}"
                        
                        image_path = patient_dir / image_name
                        mask_path = patient_dir / mask_name
                        
                        if image_path.exists() and mask_path.exists():
                            samples.append({
                                "patient_id": patient_id,
                                "view": view,
                                "phase": phase,
                                "image_path": str(image_path),
                                "mask_path": str(mask_path),
                                "frame_idx": None,  # Single frame
                            })
        
        return samples
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def _load_image(self, path: str, frame_idx: Optional[int] = None) -> np.ndarray:
        """Load image from NIfTI or MHD/RAW format.
        
        Args:
            path: Path to the image file.
            frame_idx: Optional frame index for 3D sequences. If None, takes first frame.
        """
        if self.file_format == "nifti" and NIBABEL_AVAILABLE:
            img = nib.load(path)
            image_array = img.get_fdata()
        elif SITK_AVAILABLE:
            image = sitk.ReadImage(path)
            image_array = sitk.GetArrayFromImage(image)
        else:
            raise RuntimeError("Neither nibabel nor SimpleITK available for loading images")
        
        # Handle 3D images (sequences)
        if image_array.ndim == 3:
            if frame_idx is not None:
                # Extract specific frame from sequence
                image_array = image_array[:, :, frame_idx]
            elif image_array.shape[-1] == 1:
                image_array = image_array[:, :, 0]
            elif image_array.shape[0] == 1:
                image_array = image_array[0]
            else:
                image_array = image_array[:, :, 0]  # Take first frame by default
        
        return image_array.astype(np.float32)
    
    def _load_mask(self, path: str, frame_idx: Optional[int] = None) -> np.ndarray:
        """Load segmentation mask and extract target structure.
        
        Args:
            path: Path to the mask file.
            frame_idx: Optional frame index for 3D sequences. If None, takes first frame.
        """
        if self.file_format == "nifti" and NIBABEL_AVAILABLE:
            img = nib.load(path)
            mask_array = img.get_fdata()
        elif SITK_AVAILABLE:
            mask = sitk.ReadImage(path)
            mask_array = sitk.GetArrayFromImage(mask)
        else:
            raise RuntimeError("Neither nibabel nor SimpleITK available for loading masks")
        
        # Handle 3D masks (sequences)
        if mask_array.ndim == 3:
            if frame_idx is not None:
                # Extract specific frame from sequence
                mask_array = mask_array[:, :, frame_idx]
            elif mask_array.shape[-1] == 1:
                mask_array = mask_array[:, :, 0]
            elif mask_array.shape[0] == 1:
                mask_array = mask_array[0]
            else:
                mask_array = mask_array[:, :, 0]  # Take first frame by default
        
        # Extract target structure (binary mask)
        binary_mask = (mask_array == self.target_label).astype(np.float32)
        
        return binary_mask
    
    def _resize(
        self, 
        image: np.ndarray, 
        mask: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Resize image and mask to target size."""
        image = cv2.resize(
            image, 
            (self.image_size[1], self.image_size[0]),
            interpolation=cv2.INTER_LINEAR
        )
        mask = cv2.resize(
            mask,
            (self.image_size[1], self.image_size[0]),
            interpolation=cv2.INTER_NEAREST
        )
        return image, mask
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Get a sample from the dataset.
        
        Returns:
            Dictionary containing:
                - image: Tensor of shape (1, H, W)
                - mask: Tensor of shape (1, H, W)
                - patient_id: Patient identifier
                - view: View type (A2C or A4C)
                - phase: Cardiac phase (ED or ES) or frame index
        """
        sample = self.samples[idx]
        
        # Get frame index if available (for sequence format)
        frame_idx = sample.get("frame_idx", None)
        
        # Load image and mask
        image = self._load_image(sample["image_path"], frame_idx)
        mask = self._load_mask(sample["mask_path"], frame_idx)
        
        # Resize
        image, mask = self._resize(image, mask)
        
        # Apply preprocessing
        if self.preprocess_fn is not None:
            image = self.preprocess_fn(image)
        
        # Apply augmentations
        if self.transform is not None:
            transformed = self.transform(image=image, mask=mask)
            image = transformed["image"]
            mask = transformed["mask"]
        
        # Normalization is handled by preprocess_fn (CLAHE) if provided
        # Otherwise apply simple [0,1] normalization
        if isinstance(image, np.ndarray) and image.max() > 1.0:
            image = image / 255.0
        
        # Convert to tensors
        if isinstance(image, np.ndarray):
            image = torch.from_numpy(image).float()
        if isinstance(mask, np.ndarray):
            mask = torch.from_numpy(mask).float()
        
        # Add channel dimension if needed
        if image.ndim == 2:
            image = image.unsqueeze(0)
        if mask.ndim == 2:
            mask = mask.unsqueeze(0)
        
        return {
            "image": image,
            "mask": mask,
            "patient_id": sample["patient_id"],
            "view": sample["view"],
            "phase": sample["phase"],
        }


class CAMUSContrastiveDataset(Dataset):
    """
    Dataset for contrastive learning with A2C/A4C view pairs.
    
    This dataset groups A2C and A4C views of the same patient together
    to form positive pairs for contrastive learning.
    
    Args:
        root_dir: Root directory of the CAMUS dataset.
        split: Data split to use ('train', 'val', 'test').
        phases: List of cardiac phases to include.
        target_structure: Target structure for segmentation.
        transform: Optional transform to apply.
        image_size: Target size for images.
        preprocess_fn: Optional preprocessing function.
        patient_ids: Optional list of specific patient IDs.
    """
    
    LABEL_MAP = {"background": 0, "LV": 1, "MYO": 2, "LA": 3}
    
    def __init__(
        self,
        root_dir: Union[str, Path],
        split: str = "train",
        phases: List[str] = ["ED", "ES"],
        target_structure: str = "LA",
        transform: Optional[Callable] = None,
        image_size: Tuple[int, int] = (256, 256),
        preprocess_fn: Optional[Callable] = None,
        patient_ids: Optional[List[str]] = None,
    ):
        super().__init__()
        
        self.root_dir = Path(root_dir)
        
        # Check for database_nifti subdirectory (standard CAMUS structure)
        if (self.root_dir / "database_nifti").exists():
            self.data_dir = self.root_dir / "database_nifti"
            self.file_format = "nifti"
        elif any(self.root_dir.glob("patient*/*.nii.gz")):
            self.data_dir = self.root_dir
            self.file_format = "nifti"
        elif any(self.root_dir.glob("patient*/*.mhd")):
            self.data_dir = self.root_dir
            self.file_format = "mhd"
        else:
            self.data_dir = self.root_dir
            self.file_format = "nifti"
        
        self.split = split
        self.phases = phases
        self.target_structure = target_structure
        self.transform = transform
        self.image_size = image_size
        self.preprocess_fn = preprocess_fn
        self.target_label = self.LABEL_MAP.get(target_structure, 3)
        
        # Collect paired samples
        self.pairs = self._collect_pairs(patient_ids)
        
        if len(self.pairs) == 0:
            raise ValueError(
                f"No valid A2C/A4C pairs found in the dataset at {self.data_dir}. "
                f"File format: {self.file_format}"
            )
    
    def _collect_pairs(
        self,
        patient_ids: Optional[List[str]] = None
    ) -> List[Dict]:
        """
        Collect A2C/A4C view pairs for each patient and phase.
        Supports both sequence (preferred) and standard (ED/ES) formats.
        """
        pairs = []
        
        # File extension based on format
        ext = ".nii.gz" if self.file_format == "nifti" else ".mhd"
        
        if patient_ids is not None:
            patient_dirs = [self.data_dir / pid for pid in patient_ids]
        else:
            patient_dirs = sorted([
                d for d in self.data_dir.iterdir()
                if d.is_dir() and d.name.startswith("patient")
            ])
        
        for patient_dir in patient_dirs:
            patient_id = patient_dir.name
            
            # FIRST try sequence format (preferred - more data)
            found_sequence = False
            sequence_patterns = ["half_sequence", "sequence", ""]
            
            for seq_suffix in sequence_patterns:
                if seq_suffix:
                    a2c_image = patient_dir / f"{patient_id}_2CH_{seq_suffix}{ext}"
                    a2c_mask = patient_dir / f"{patient_id}_2CH_{seq_suffix}_gt{ext}"
                    a4c_image = patient_dir / f"{patient_id}_4CH_{seq_suffix}{ext}"
                    a4c_mask = patient_dir / f"{patient_id}_4CH_{seq_suffix}_gt{ext}"
                else:
                    a2c_image = patient_dir / f"{patient_id}_2CH{ext}"
                    a2c_mask = patient_dir / f"{patient_id}_2CH_gt{ext}"
                    a4c_image = patient_dir / f"{patient_id}_4CH{ext}"
                    a4c_mask = patient_dir / f"{patient_id}_4CH_gt{ext}"
                
                if all(p.exists() for p in [a2c_image, a2c_mask, a4c_image, a4c_mask]):
                    # Get number of frames from BOTH sequences and use minimum
                    if NIBABEL_AVAILABLE:
                        a2c_img = nib.load(str(a2c_image))
                        a4c_img = nib.load(str(a4c_image))
                        a2c_frames = a2c_img.shape[-1] if len(a2c_img.shape) == 3 else 1
                        a4c_frames = a4c_img.shape[-1] if len(a4c_img.shape) == 3 else 1
                        num_frames = min(a2c_frames, a4c_frames)
                    else:
                        num_frames = 1
                    
                    # Only use sequence if it has multiple frames
                    if num_frames > 1:
                        found_sequence = True
                        # Add each frame as a separate pair
                        for frame_idx in range(num_frames):
                            pairs.append({
                                "patient_id": patient_id,
                                "phase": f"frame_{frame_idx}",
                                "a2c_image": str(a2c_image),
                                "a2c_mask": str(a2c_mask),
                                "a4c_image": str(a4c_image),
                                "a4c_mask": str(a4c_mask),
                                "frame_idx": frame_idx,
                            })
                        break
            
            # Fall back to standard format (ED/ES) only if no sequence found
            if not found_sequence:
                for phase in self.phases:
                    a2c_image = patient_dir / f"{patient_id}_2CH_{phase}{ext}"
                    a2c_mask = patient_dir / f"{patient_id}_2CH_{phase}_gt{ext}"
                    a4c_image = patient_dir / f"{patient_id}_4CH_{phase}{ext}"
                    a4c_mask = patient_dir / f"{patient_id}_4CH_{phase}_gt{ext}"
                    
                    if all(p.exists() for p in [a2c_image, a2c_mask, a4c_image, a4c_mask]):
                        pairs.append({
                            "patient_id": patient_id,
                            "phase": phase,
                            "a2c_image": str(a2c_image),
                            "a2c_mask": str(a2c_mask),
                            "a4c_image": str(a4c_image),
                            "a4c_mask": str(a4c_mask),
                            "frame_idx": None,
                        })
        
        return pairs
    
    def _load_image(self, path: str, frame_idx: Optional[int] = None) -> np.ndarray:
        """Load image from NIfTI or MHD/RAW format."""
        if self.file_format == "nifti" and NIBABEL_AVAILABLE:
            img = nib.load(path)
            image_array = img.get_fdata()
        elif SITK_AVAILABLE:
            image = sitk.ReadImage(path)
            image_array = sitk.GetArrayFromImage(image)
        else:
            raise RuntimeError("Neither nibabel nor SimpleITK available")
        
        if image_array.ndim == 3:
            if frame_idx is not None:
                # Bounds check to prevent IndexError
                max_frames = image_array.shape[-1]
                if frame_idx >= max_frames:
                    frame_idx = max_frames - 1  # Use last frame if out of bounds
                image_array = image_array[:, :, frame_idx]
            elif image_array.shape[-1] == 1:
                image_array = image_array[:, :, 0]
            elif image_array.shape[0] == 1:
                image_array = image_array[0]
            else:
                image_array = image_array[:, :, 0]
        return image_array.astype(np.float32)

    def _load_mask(self, path: str, frame_idx: Optional[int] = None) -> np.ndarray:
        """Load and binarize mask."""
        if self.file_format == "nifti" and NIBABEL_AVAILABLE:
            img = nib.load(path)
            mask_array = img.get_fdata()
        elif SITK_AVAILABLE:
            mask = sitk.ReadImage(path)
            mask_array = sitk.GetArrayFromImage(mask)
        else:
            raise RuntimeError("Neither nibabel nor SimpleITK available")
        
        if mask_array.ndim == 3:
            if frame_idx is not None:
                # Bounds check to prevent IndexError
                max_frames = mask_array.shape[-1]
                if frame_idx >= max_frames:
                    frame_idx = max_frames - 1  # Use last frame if out of bounds
                mask_array = mask_array[:, :, frame_idx]
            elif mask_array.shape[-1] == 1:
                mask_array = mask_array[:, :, 0]
            elif mask_array.shape[0] == 1:
                mask_array = mask_array[0]
            else:
                mask_array = mask_array[:, :, 0]
        return (mask_array == self.target_label).astype(np.float32)
    
    def _process_sample(
        self, 
        image: np.ndarray, 
        mask: np.ndarray
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Process a single image-mask pair."""
        # Resize
        image = cv2.resize(
            image,
            (self.image_size[1], self.image_size[0]),
            interpolation=cv2.INTER_LINEAR
        )
        mask = cv2.resize(
            mask,
            (self.image_size[1], self.image_size[0]),
            interpolation=cv2.INTER_NEAREST
        )
        
        # Preprocess
        if self.preprocess_fn is not None:
            image = self.preprocess_fn(image)
        
        # Transform
        if self.transform is not None:
            transformed = self.transform(image=image, mask=mask)
            image = transformed["image"]
            mask = transformed["mask"]
        
        # Normalization is handled by preprocess_fn (CLAHE) if provided
        # Otherwise apply simple [0,1] normalization
        if isinstance(image, np.ndarray) and image.max() > 1.0:
            image = image / 255.0
        
        # To tensor
        if isinstance(image, np.ndarray):
            image = torch.from_numpy(image).float()
        if isinstance(mask, np.ndarray):
            mask = torch.from_numpy(mask).float()
        
        # Add channel dim
        if image.ndim == 2:
            image = image.unsqueeze(0)
        if mask.ndim == 2:
            mask = mask.unsqueeze(0)
        
        return image, mask
    
    def __len__(self) -> int:
        return len(self.pairs)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Get a pair of A2C and A4C views.
        
        Returns:
            Dictionary containing:
                - a2c_image, a2c_mask: A2C view data
                - a4c_image, a4c_mask: A4C view data
                - patient_id: Patient identifier
                - phase: Cardiac phase
        """
        pair = self.pairs[idx]
        
        # Get frame index if available
        frame_idx = pair.get("frame_idx", None)
        
        # Load A2C data
        a2c_image = self._load_image(pair["a2c_image"], frame_idx)
        a2c_mask = self._load_mask(pair["a2c_mask"], frame_idx)
        a2c_image, a2c_mask = self._process_sample(a2c_image, a2c_mask)
        
        # Load A4C data
        a4c_image = self._load_image(pair["a4c_image"], frame_idx)
        a4c_mask = self._load_mask(pair["a4c_mask"], frame_idx)
        a4c_image, a4c_mask = self._process_sample(a4c_image, a4c_mask)
        
        return {
            "a2c_image": a2c_image,
            "a2c_mask": a2c_mask,
            "a4c_image": a4c_image,
            "a4c_mask": a4c_mask,
            "patient_id": pair["patient_id"],
            "phase": pair["phase"],
        }


def get_patient_split(
    root_dir: Union[str, Path],
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42,
) -> Dict[str, List[str]]:
    """
    Split patients into train/val/test sets.
    
    Args:
        root_dir: Root directory of the CAMUS dataset.
        train_ratio: Proportion of patients for training.
        val_ratio: Proportion of patients for validation.
        test_ratio: Proportion of patients for testing.
        seed: Random seed for reproducibility.
        
    Returns:
        Dictionary with 'train', 'val', 'test' keys containing patient IDs.
    """
    root_dir = Path(root_dir)
    
    # Check for database_nifti subdirectory
    if (root_dir / "database_nifti").exists():
        data_dir = root_dir / "database_nifti"
    else:
        data_dir = root_dir
    
    # Get all patient directories
    patient_ids = sorted([
        d.name for d in data_dir.iterdir()
        if d.is_dir() and d.name.startswith("patient")
    ])
    
    if len(patient_ids) == 0:
        raise ValueError(f"No patient directories found in {data_dir}")
    
    # Shuffle with seed
    np.random.seed(seed)
    np.random.shuffle(patient_ids)
    
    # Calculate split indices
    n_total = len(patient_ids)
    n_train = int(n_total * train_ratio)
    n_val = int(n_total * val_ratio)
    
    splits = {
        "train": patient_ids[:n_train],
        "val": patient_ids[n_train:n_train + n_val],
        "test": patient_ids[n_train + n_val:],
    }
    
    return splits
