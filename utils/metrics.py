"""
Metrics Computation for Left Atrium Segmentation.

This module provides functions to compute various segmentation metrics:
- Dice coefficient
- IoU (Intersection over Union) / Jaccard Index
- Hausdorff Distance 95 (HD95)
- Boundary F1 score
"""

from typing import Dict, Optional, Tuple, Union

import numpy as np
import torch
from scipy.ndimage import distance_transform_edt, binary_erosion
from scipy.spatial.distance import directed_hausdorff


def compute_dice(
    pred: Union[np.ndarray, torch.Tensor],
    target: Union[np.ndarray, torch.Tensor],
    smooth: float = 1e-6,
) -> float:
    """
    Compute Dice coefficient.
    
    Dice = 2 * |A ∩ B| / (|A| + |B|)
    
    Args:
        pred: Predicted binary mask.
        target: Ground truth binary mask.
        smooth: Smoothing factor to avoid division by zero.
        
    Returns:
        Dice coefficient in [0, 1].
    """
    if isinstance(pred, torch.Tensor):
        pred = pred.cpu().numpy()
    if isinstance(target, torch.Tensor):
        target = target.cpu().numpy()
    
    pred = (pred > 0.5).astype(np.float32).flatten()
    target = target.astype(np.float32).flatten()
    
    intersection = (pred * target).sum()
    union = pred.sum() + target.sum()
    
    dice = (2.0 * intersection + smooth) / (union + smooth)
    
    return float(dice)


def compute_iou(
    pred: Union[np.ndarray, torch.Tensor],
    target: Union[np.ndarray, torch.Tensor],
    smooth: float = 1e-6,
) -> float:
    """
    Compute Intersection over Union (Jaccard Index).
    
    IoU = |A ∩ B| / |A ∪ B|
    
    Args:
        pred: Predicted binary mask.
        target: Ground truth binary mask.
        smooth: Smoothing factor.
        
    Returns:
        IoU in [0, 1].
    """
    if isinstance(pred, torch.Tensor):
        pred = pred.cpu().numpy()
    if isinstance(target, torch.Tensor):
        target = target.cpu().numpy()
    
    pred = (pred > 0.5).astype(np.float32).flatten()
    target = target.astype(np.float32).flatten()
    
    intersection = (pred * target).sum()
    union = pred.sum() + target.sum() - intersection
    
    iou = (intersection + smooth) / (union + smooth)
    
    return float(iou)


def compute_hd95(
    pred: Union[np.ndarray, torch.Tensor],
    target: Union[np.ndarray, torch.Tensor],
    voxel_spacing: Tuple[float, float] = (1.0, 1.0),
) -> float:
    """
    Compute 95th percentile Hausdorff Distance.
    
    The HD95 is more robust to outliers than the maximum Hausdorff distance.
    
    Args:
        pred: Predicted binary mask.
        target: Ground truth binary mask.
        voxel_spacing: Pixel/voxel spacing for physical distance computation.
        
    Returns:
        HD95 in pixels/mm (depending on spacing).
    """
    if isinstance(pred, torch.Tensor):
        pred = pred.cpu().numpy()
    if isinstance(target, torch.Tensor):
        target = target.cpu().numpy()
    
    pred = (pred > 0.5).astype(np.uint8)
    target = target.astype(np.uint8)
    
    # Handle edge cases
    if pred.sum() == 0 and target.sum() == 0:
        return 0.0
    if pred.sum() == 0 or target.sum() == 0:
        return np.inf
    
    # Get boundary points
    pred_boundary = _get_boundary(pred)
    target_boundary = _get_boundary(target)
    
    if pred_boundary.sum() == 0 or target_boundary.sum() == 0:
        return np.inf
    
    # Get coordinates of boundary points
    pred_coords = np.array(np.where(pred_boundary)).T
    target_coords = np.array(np.where(target_boundary)).T
    
    # Apply voxel spacing
    pred_coords = pred_coords * np.array(voxel_spacing)
    target_coords = target_coords * np.array(voxel_spacing)
    
    # Compute distances from pred to target and vice versa
    from scipy.spatial import cKDTree
    
    tree_target = cKDTree(target_coords)
    dist_pred_to_target, _ = tree_target.query(pred_coords)
    
    tree_pred = cKDTree(pred_coords)
    dist_target_to_pred, _ = tree_pred.query(target_coords)
    
    # Combine and get 95th percentile
    all_distances = np.concatenate([dist_pred_to_target, dist_target_to_pred])
    hd95 = np.percentile(all_distances, 95)
    
    return float(hd95)


def _get_boundary(mask: np.ndarray, connectivity: int = 1) -> np.ndarray:
    """Extract boundary of a binary mask."""
    if mask.ndim > 2:
        mask = mask.squeeze()
    
    eroded = binary_erosion(mask, iterations=connectivity)
    boundary = mask.astype(np.uint8) - eroded.astype(np.uint8)
    
    return boundary


def compute_boundary_f1(
    pred: Union[np.ndarray, torch.Tensor],
    target: Union[np.ndarray, torch.Tensor],
    tolerance: int = 2,
) -> float:
    """
    Compute Boundary F1 score.
    
    Measures how well predicted boundaries match ground truth boundaries,
    with a tolerance for small misalignments.
    
    Args:
        pred: Predicted binary mask.
        target: Ground truth binary mask.
        tolerance: Tolerance in pixels for boundary matching.
        
    Returns:
        Boundary F1 score in [0, 1].
    """
    if isinstance(pred, torch.Tensor):
        pred = pred.cpu().numpy()
    if isinstance(target, torch.Tensor):
        target = target.cpu().numpy()
    
    pred = (pred > 0.5).astype(np.uint8)
    target = target.astype(np.uint8)
    
    if pred.ndim > 2:
        pred = pred.squeeze()
    if target.ndim > 2:
        target = target.squeeze()
    
    # Get boundaries
    pred_boundary = _get_boundary(pred)
    target_boundary = _get_boundary(target)
    
    # Handle edge cases
    if pred_boundary.sum() == 0 and target_boundary.sum() == 0:
        return 1.0
    if pred_boundary.sum() == 0 or target_boundary.sum() == 0:
        return 0.0
    
    # Compute distance transforms
    pred_dist = distance_transform_edt(~pred_boundary.astype(bool))
    target_dist = distance_transform_edt(~target_boundary.astype(bool))
    
    # Count matched boundary pixels
    pred_matched = (target_dist[pred_boundary > 0] <= tolerance).sum()
    target_matched = (pred_dist[target_boundary > 0] <= tolerance).sum()
    
    # Compute precision, recall, F1
    precision = pred_matched / pred_boundary.sum() if pred_boundary.sum() > 0 else 0
    recall = target_matched / target_boundary.sum() if target_boundary.sum() > 0 else 0
    
    if precision + recall == 0:
        return 0.0
    
    f1 = 2 * precision * recall / (precision + recall)
    
    return float(f1)


def compute_metrics(
    pred: Union[np.ndarray, torch.Tensor],
    target: Union[np.ndarray, torch.Tensor],
) -> Dict[str, float]:
    """
    Compute all standard segmentation metrics.
    
    Args:
        pred: Predicted mask (can be batched).
        target: Ground truth mask (can be batched).
        
    Returns:
        Dictionary of metric values.
    """
    if isinstance(pred, torch.Tensor):
        pred = pred.cpu().numpy()
    if isinstance(target, torch.Tensor):
        target = target.cpu().numpy()
    
    # Handle batched input
    if pred.ndim == 4:
        # (B, C, H, W)
        dice_scores = []
        iou_scores = []
        
        for i in range(pred.shape[0]):
            p = pred[i]
            t = target[i]
            dice_scores.append(compute_dice(p, t))
            iou_scores.append(compute_iou(p, t))
        
        return {
            "dice": float(np.mean(dice_scores)),
            "iou": float(np.mean(iou_scores)),
        }
    
    return {
        "dice": compute_dice(pred, target),
        "iou": compute_iou(pred, target),
    }


def compute_all_metrics(
    pred: Union[np.ndarray, torch.Tensor],
    target: Union[np.ndarray, torch.Tensor],
    include_hd95: bool = True,
    include_boundary_f1: bool = True,
) -> Dict[str, float]:
    """
    Compute all available segmentation metrics.
    
    Args:
        pred: Predicted binary mask.
        target: Ground truth binary mask.
        include_hd95: Whether to compute HD95 (slower).
        include_boundary_f1: Whether to compute Boundary F1.
        
    Returns:
        Dictionary with all metric values.
    """
    metrics = {
        "dice": compute_dice(pred, target),
        "iou": compute_iou(pred, target),
    }
    
    if include_hd95:
        metrics["hd95"] = compute_hd95(pred, target)
    
    if include_boundary_f1:
        metrics["boundary_f1"] = compute_boundary_f1(pred, target)
    
    return metrics


class MetricTracker:
    """
    Track and aggregate metrics during training/evaluation.
    
    Supports running mean, standard deviation, and per-class metrics.
    """
    
    def __init__(self, metric_names: Optional[list] = None):
        if metric_names is None:
            metric_names = ["dice", "iou", "hd95", "boundary_f1"]
        self.metric_names = metric_names
        self.reset()
    
    def reset(self):
        """Reset all tracked metrics."""
        self.values = {name: [] for name in self.metric_names}
    
    def update(self, metrics: Dict[str, float]):
        """Update with new metric values."""
        for name, value in metrics.items():
            if name in self.values:
                self.values[name].append(value)
    
    def compute(self) -> Dict[str, Dict[str, float]]:
        """Compute aggregated statistics."""
        results = {}
        for name, values in self.values.items():
            if len(values) > 0:
                results[name] = {
                    "mean": float(np.mean(values)),
                    "std": float(np.std(values)),
                    "min": float(np.min(values)),
                    "max": float(np.max(values)),
                    "count": len(values),
                }
        return results
    
    def __str__(self) -> str:
        """String representation of current metrics."""
        stats = self.compute()
        lines = []
        for name, values in stats.items():
            lines.append(f"{name}: {values['mean']:.4f} ± {values['std']:.4f}")
        return " | ".join(lines)


# =============================================================================
# Alias functions for compatibility
# =============================================================================

def dice_coefficient(pred, target, smooth=1e-6):
    """Alias for compute_dice."""
    return compute_dice(pred, target, smooth)


def iou_score(pred, target, smooth=1e-6):
    """Alias for compute_iou."""
    return compute_iou(pred, target, smooth)


def hausdorff_distance_95(pred, target, spacing=(1.0, 1.0)):
    """Alias for compute_hd95."""
    return compute_hd95(pred, target, spacing)


def boundary_f1_score(pred, target, tolerance=2):
    """Alias for compute_boundary_f1."""
    return compute_boundary_f1(pred, target, tolerance)


def surface_distance(pred, target, spacing=(1.0, 1.0)):
    """
    Compute average symmetric surface distance (ASSD).
    
    Args:
        pred: Predicted binary mask.
        target: Ground truth binary mask.
        spacing: Pixel spacing.
        
    Returns:
        Average symmetric surface distance.
    """
    if isinstance(pred, torch.Tensor):
        pred = pred.cpu().numpy()
    if isinstance(target, torch.Tensor):
        target = target.cpu().numpy()
    
    pred = (pred > 0.5).astype(np.uint8)
    target = target.astype(np.uint8)
    
    # Handle empty masks
    if pred.sum() == 0 or target.sum() == 0:
        return float("nan")
    
    # Get surface points (boundary)
    pred_boundary = pred ^ binary_erosion(pred)
    target_boundary = target ^ binary_erosion(target)
    
    if pred_boundary.sum() == 0 or target_boundary.sum() == 0:
        return float("nan")
    
    # Compute distance transforms
    pred_dist = distance_transform_edt(~pred_boundary, sampling=spacing)
    target_dist = distance_transform_edt(~target_boundary, sampling=spacing)
    
    # Surface distances
    pred_to_target = pred_dist[target_boundary > 0]
    target_to_pred = target_dist[pred_boundary > 0]
    
    # Average symmetric surface distance
    assd = (pred_to_target.mean() + target_to_pred.mean()) / 2.0
    
    return float(assd)


if __name__ == "__main__":
    # Test metrics
    np.random.seed(42)
    
    # Create sample masks
    pred = np.zeros((256, 256))
    pred[50:200, 50:200] = 1
    
    target = np.zeros((256, 256))
    target[60:190, 60:190] = 1
    
    # Compute metrics
    metrics = compute_all_metrics(pred, target)
    
    print("Metrics:")
    for name, value in metrics.items():
        print(f"  {name}: {value:.4f}")
