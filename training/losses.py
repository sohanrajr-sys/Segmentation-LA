"""
Loss Functions for Left Atrium Segmentation.

This module provides various loss functions for training:
- Dice Loss: For overlap-based optimization
- BCE/Focal Loss: For pixel-wise classification
- Boundary Loss: For boundary-aware segmentation
- Diffusion Loss: For diffusion model training
- Combined Loss: Weighted combination of all losses
"""

from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import distance_transform_edt
import numpy as np


class DiceLoss(nn.Module):
    """
    Dice Loss for binary segmentation.
    
    Dice Loss = 1 - (2 * intersection + smooth) / (sum_pred + sum_target + smooth)
    
    Args:
        smooth: Smoothing factor to avoid division by zero.
        reduction: Reduction method ('mean', 'sum', 'none').
    """
    
    def __init__(self, smooth: float = 1e-6, reduction: str = "mean"):
        super().__init__()
        self.smooth = smooth
        self.reduction = reduction
    
    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute Dice loss.
        
        Args:
            pred: Predicted logits or probabilities of shape (B, 1, H, W).
            target: Ground truth masks of shape (B, 1, H, W).
            
        Returns:
            Dice loss value.
        """
        # Apply sigmoid if logits
        if pred.min() < 0 or pred.max() > 1:
            pred = torch.sigmoid(pred)
        
        # Flatten
        pred_flat = pred.view(pred.shape[0], -1)
        target_flat = target.view(target.shape[0], -1)
        
        # Compute Dice coefficient
        intersection = (pred_flat * target_flat).sum(dim=1)
        union = pred_flat.sum(dim=1) + target_flat.sum(dim=1)
        
        dice = (2.0 * intersection + self.smooth) / (union + self.smooth)
        loss = 1.0 - dice
        
        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        else:
            return loss


class BCEWithLogitsLoss(nn.Module):
    """
    Binary Cross Entropy Loss with optional class weighting.
    
    Args:
        pos_weight: Weight for positive class.
        reduction: Reduction method.
    """
    
    def __init__(
        self,
        pos_weight: Optional[float] = None,
        reduction: str = "mean",
    ):
        super().__init__()
        self.pos_weight = pos_weight
        self.reduction = reduction
        
        if pos_weight is not None:
            self.loss_fn = nn.BCEWithLogitsLoss(
                pos_weight=torch.tensor([pos_weight]),
                reduction=reduction,
            )
        else:
            self.loss_fn = nn.BCEWithLogitsLoss(reduction=reduction)
    
    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute BCE loss.
        
        Args:
            pred: Predicted logits of shape (B, 1, H, W).
            target: Ground truth masks of shape (B, 1, H, W).
            
        Returns:
            BCE loss value.
        """
        # Move pos_weight to correct device
        if self.pos_weight is not None:
            self.loss_fn.pos_weight = self.loss_fn.pos_weight.to(pred.device)
        
        return self.loss_fn(pred, target)


class FocalLoss(nn.Module):
    """
    Focal Loss for handling class imbalance.
    
    FL(p) = -α * (1 - p)^γ * log(p)
    
    Args:
        alpha: Weighting factor for positive class.
        gamma: Focusing parameter.
        reduction: Reduction method.
    """
    
    def __init__(
        self,
        alpha: float = 0.25,
        gamma: float = 2.0,
        reduction: str = "mean",
    ):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
    
    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute Focal loss.
        
        Args:
            pred: Predicted logits of shape (B, 1, H, W).
            target: Ground truth masks of shape (B, 1, H, W).
            
        Returns:
            Focal loss value.
        """
        # Apply sigmoid
        prob = torch.sigmoid(pred)
        
        # Compute focal weights
        ce_loss = F.binary_cross_entropy_with_logits(
            pred, target, reduction="none"
        )
        
        p_t = prob * target + (1 - prob) * (1 - target)
        alpha_t = self.alpha * target + (1 - self.alpha) * (1 - target)
        focal_weight = alpha_t * (1 - p_t) ** self.gamma
        
        loss = focal_weight * ce_loss
        
        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        else:
            return loss


class BoundaryLoss(nn.Module):
    """
    Boundary Loss using distance transform.
    
    This loss penalizes predictions based on their distance to the
    ground truth boundary, encouraging accurate boundary delineation.
    
    Args:
        theta0: Width parameter for boundary region.
        theta: Distance threshold for weighting.
    """
    
    def __init__(self, theta0: int = 3, theta: int = 5):
        super().__init__()
        self.theta0 = theta0
        self.theta = theta
    
    def _compute_distance_map(self, mask: torch.Tensor) -> torch.Tensor:
        """Compute distance transform for a batch of masks."""
        batch_size = mask.shape[0]
        dist_maps = []
        
        for i in range(batch_size):
            mask_np = mask[i, 0].cpu().numpy()
            
            # Distance transform from boundary
            if mask_np.sum() > 0:
                dist_in = distance_transform_edt(mask_np)
                dist_out = distance_transform_edt(1 - mask_np)
                dist = dist_in + dist_out
            else:
                dist = np.ones_like(mask_np) * self.theta
            
            dist_maps.append(torch.from_numpy(dist).float())
        
        return torch.stack(dist_maps, dim=0).unsqueeze(1).to(mask.device)
    
    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute boundary loss.
        
        Args:
            pred: Predicted logits of shape (B, 1, H, W).
            target: Ground truth masks of shape (B, 1, H, W).
            
        Returns:
            Boundary loss value.
        """
        # Apply sigmoid
        pred_prob = torch.sigmoid(pred)
        
        # Compute distance map from target boundary
        with torch.no_grad():
            dist_map = self._compute_distance_map(target)
        
        # Weight based on distance
        weight = torch.ones_like(dist_map)
        weight = torch.where(
            dist_map <= self.theta0,
            torch.ones_like(dist_map),
            torch.exp(-(dist_map - self.theta0) / self.theta)
        )
        
        # Compute weighted difference
        diff = torch.abs(pred_prob - target)
        loss = (weight * diff).mean()
        
        return loss


class DiffusionLoss(nn.Module):
    """
    Loss function for diffusion model training.
    
    Computes the reconstruction loss between predicted and actual noise.
    
    Args:
        loss_type: Type of loss ('l1', 'l2', 'huber').
        reduction: Reduction method.
    """
    
    def __init__(self, loss_type: str = "l2", reduction: str = "mean"):
        super().__init__()
        self.loss_type = loss_type
        self.reduction = reduction
        
        if loss_type == "l1":
            self.loss_fn = nn.L1Loss(reduction=reduction)
        elif loss_type == "l2":
            self.loss_fn = nn.MSELoss(reduction=reduction)
        elif loss_type == "huber":
            self.loss_fn = nn.SmoothL1Loss(reduction=reduction)
        else:
            raise ValueError(f"Unknown loss type: {loss_type}")
    
    def forward(
        self,
        noise_pred: torch.Tensor,
        noise: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute diffusion loss.
        
        Args:
            noise_pred: Predicted noise of shape (B, 1, H, W).
            noise: Actual noise of shape (B, 1, H, W).
            
        Returns:
            Diffusion loss value.
        """
        return self.loss_fn(noise_pred, noise)


class CombinedLoss(nn.Module):
    """
    Combined loss function for the full segmentation pipeline.
    
    Combines:
    - Dice loss
    - BCE or Focal loss
    - Boundary loss (optional)
    - Contrastive loss
    - Diffusion loss
    
    Total loss = dice_weight * dice + bce_weight * bce + boundary_weight * boundary
                 + contrastive_weight * contrastive + diffusion_weight * diffusion
    
    Args:
        config: Configuration dictionary with loss weights and settings.
    """
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__()
        
        loss_config = config.get("loss", {})
        
        # Dice loss
        dice_config = loss_config.get("dice", {})
        self.use_dice = dice_config.get("enabled", True)
        self.dice_weight = dice_config.get("weight", 1.0)
        if self.use_dice:
            self.dice_loss = DiceLoss(smooth=dice_config.get("smooth", 1e-6))
        
        # BCE loss
        bce_config = loss_config.get("bce", {})
        self.use_bce = bce_config.get("enabled", True)
        self.bce_weight = bce_config.get("weight", 0.5)
        if self.use_bce:
            self.bce_loss = BCEWithLogitsLoss()
        
        # Focal loss
        focal_config = loss_config.get("focal", {})
        self.use_focal = focal_config.get("enabled", False)
        self.focal_weight = focal_config.get("weight", 1.0)
        if self.use_focal:
            self.focal_loss = FocalLoss(
                alpha=focal_config.get("alpha", 0.25),
                gamma=focal_config.get("gamma", 2.0),
            )
        
        # Boundary loss
        boundary_config = loss_config.get("boundary", {})
        self.use_boundary = boundary_config.get("enabled", True)
        self.boundary_weight = boundary_config.get("weight", 0.5)
        if self.use_boundary:
            self.boundary_loss = BoundaryLoss(
                theta0=boundary_config.get("theta0", 3),
                theta=boundary_config.get("theta", 5),
            )
        
        # Contrastive loss weight
        contrastive_config = loss_config.get("contrastive", {})
        self.use_contrastive = contrastive_config.get("enabled", True)
        self.contrastive_weight = contrastive_config.get("weight", 0.1)
        
        # Diffusion loss
        diffusion_config = loss_config.get("diffusion", {})
        self.use_diffusion = diffusion_config.get("enabled", True)
        self.diffusion_weight = diffusion_config.get("weight", 1.0)
        # Segmentation loss weight on refiner's predicted x0
        self.refiner_seg_weight = diffusion_config.get("lambda_seg", 1.0)
        if self.use_diffusion:
            self.diffusion_loss = DiffusionLoss(
                loss_type=diffusion_config.get("loss_type", "l2")
            )
    
    def forward(
        self,
        outputs: Dict[str, torch.Tensor],
        is_contrastive: bool = True,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Compute combined loss.
        
        Args:
            outputs: Dictionary with model outputs.
            is_contrastive: Whether outputs are from contrastive batch.
            
        Returns:
            Total loss and dictionary of individual loss values.
        """
        total_loss = 0.0
        loss_dict = {}
        
        if is_contrastive:
            return self._forward_contrastive(outputs)
        else:
            return self._forward_single(outputs)
    
    def _forward_single(
        self,
        outputs: Dict[str, torch.Tensor],
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Compute loss for single-view batch."""
        total_loss = 0.0
        loss_dict = {}
        
        pred = outputs["coarse_logits"]
        target = outputs["gt_mask"]
        
        # Segmentation losses
        if self.use_dice:
            dice = self.dice_loss(pred, target)
            total_loss = total_loss + self.dice_weight * dice
            loss_dict["dice"] = dice.item()
        
        if self.use_bce:
            bce = self.bce_loss(pred, target)
            total_loss = total_loss + self.bce_weight * bce
            loss_dict["bce"] = bce.item()
        
        if self.use_focal:
            focal = self.focal_loss(pred, target)
            total_loss = total_loss + self.focal_weight * focal
            loss_dict["focal"] = focal.item()
        
        if self.use_boundary:
            boundary = self.boundary_loss(pred, target)
            total_loss = total_loss + self.boundary_weight * boundary
            loss_dict["boundary"] = boundary.item()
        
        # Diffusion loss
        if self.use_diffusion and outputs.get("noise_pred") is not None:
            diffusion = self.diffusion_loss(
                outputs["noise_pred"], outputs["noise"]
            )
            total_loss = total_loss + self.diffusion_weight * diffusion
            loss_dict["diffusion"] = diffusion.item()

        # Refiner segmentation loss (apply segmentation losses to predicted x0)
        if self.use_diffusion and outputs.get("x0_pred") is not None:
            refiner_seg_loss, refiner_loss_dict = self._compute_segmentation_loss(
                outputs["x0_pred"], target, prefix="refiner_"
            )
            total_loss = total_loss + self.refiner_seg_weight * refiner_seg_loss
            # Merge loss dicts
            loss_dict.update(refiner_loss_dict)
        
        loss_dict["total"] = total_loss.item()
        
        return total_loss, loss_dict
    
    def _forward_contrastive(
        self,
        outputs: Dict[str, torch.Tensor],
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Compute loss for contrastive A2C/A4C batch."""
        total_loss = 0.0
        loss_dict = {}
        
        # A2C segmentation losses
        if outputs.get("a2c_gt_mask") is not None:
            a2c_seg_loss, a2c_loss_dict = self._compute_segmentation_loss(
                outputs["a2c_coarse_logits"],
                outputs["a2c_gt_mask"],
                prefix="a2c_"
            )
            total_loss = total_loss + a2c_seg_loss
            loss_dict.update(a2c_loss_dict)
        
        # A4C segmentation losses
        if outputs.get("a4c_gt_mask") is not None:
            a4c_seg_loss, a4c_loss_dict = self._compute_segmentation_loss(
                outputs["a4c_coarse_logits"],
                outputs["a4c_gt_mask"],
                prefix="a4c_"
            )
            total_loss = total_loss + a4c_seg_loss
            loss_dict.update(a4c_loss_dict)
        
        # Contrastive loss
        if self.use_contrastive and outputs.get("contrastive_loss") is not None:
            contrastive = outputs["contrastive_loss"]
            total_loss = total_loss + self.contrastive_weight * contrastive
            loss_dict["contrastive"] = contrastive.item()
            
            if outputs.get("contrastive_metrics"):
                loss_dict.update({
                    f"contrastive_{k}": v 
                    for k, v in outputs["contrastive_metrics"].items()
                })
        
        # A2C diffusion loss
        if self.use_diffusion and outputs.get("a2c_noise_pred") is not None:
            a2c_diff = self.diffusion_loss(
                outputs["a2c_noise_pred"], outputs["a2c_noise"]
            )
            total_loss = total_loss + self.diffusion_weight * a2c_diff
            loss_dict["a2c_diffusion"] = a2c_diff.item()
        # A2C refiner segmentation loss
        if self.use_diffusion and outputs.get("a2c_x0_pred") is not None and outputs.get("a2c_gt_mask") is not None:
            a2c_refiner_seg, a2c_refiner_dict = self._compute_segmentation_loss(
                outputs["a2c_x0_pred"], outputs["a2c_gt_mask"], prefix="a2c_refiner_"
            )
            total_loss = total_loss + self.refiner_seg_weight * a2c_refiner_seg
            loss_dict.update(a2c_refiner_dict)
        
        # A4C diffusion loss
        if self.use_diffusion and outputs.get("a4c_noise_pred") is not None:
            a4c_diff = self.diffusion_loss(
                outputs["a4c_noise_pred"], outputs["a4c_noise"]
            )
            total_loss = total_loss + self.diffusion_weight * a4c_diff
            loss_dict["a4c_diffusion"] = a4c_diff.item()
        # A4C refiner segmentation loss
        if self.use_diffusion and outputs.get("a4c_x0_pred") is not None and outputs.get("a4c_gt_mask") is not None:
            a4c_refiner_seg, a4c_refiner_dict = self._compute_segmentation_loss(
                outputs["a4c_x0_pred"], outputs["a4c_gt_mask"], prefix="a4c_refiner_"
            )
            total_loss = total_loss + self.refiner_seg_weight * a4c_refiner_seg
            loss_dict.update(a4c_refiner_dict)
        
        loss_dict["total"] = total_loss.item()
        
        return total_loss, loss_dict
    
    def _compute_segmentation_loss(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        prefix: str = "",
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Compute segmentation losses for a single view."""
        total_loss = 0.0
        loss_dict = {}
        
        if self.use_dice:
            dice = self.dice_loss(pred, target)
            total_loss = total_loss + self.dice_weight * dice
            loss_dict[f"{prefix}dice"] = dice.item()
        
        if self.use_bce:
            bce = self.bce_loss(pred, target)
            total_loss = total_loss + self.bce_weight * bce
            loss_dict[f"{prefix}bce"] = bce.item()
        
        if self.use_focal:
            focal = self.focal_loss(pred, target)
            total_loss = total_loss + self.focal_weight * focal
            loss_dict[f"{prefix}focal"] = focal.item()
        
        if self.use_boundary:
            boundary = self.boundary_loss(pred, target)
            total_loss = total_loss + self.boundary_weight * boundary
            loss_dict[f"{prefix}boundary"] = boundary.item()
        
        return total_loss, loss_dict
    
    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> "CombinedLoss":
        """Create loss from configuration."""
        return cls(config)


if __name__ == "__main__":
    # Test loss functions
    batch_size = 4
    pred = torch.randn(batch_size, 1, 256, 256)
    target = torch.rand(batch_size, 1, 256, 256) > 0.5
    target = target.float()
    
    # Test individual losses
    dice_loss = DiceLoss()
    bce_loss = BCEWithLogitsLoss()
    focal_loss = FocalLoss()
    boundary_loss = BoundaryLoss()
    
    print(f"Dice loss: {dice_loss(pred, target).item():.4f}")
    print(f"BCE loss: {bce_loss(pred, target).item():.4f}")
    print(f"Focal loss: {focal_loss(pred, target).item():.4f}")
    print(f"Boundary loss: {boundary_loss(pred, target).item():.4f}")
    
    # Test combined loss
    config = {
        "loss": {
            "dice": {"enabled": True, "weight": 1.0},
            "bce": {"enabled": True, "weight": 0.5},
            "focal": {"enabled": False},
            "boundary": {"enabled": True, "weight": 0.5},
            "contrastive": {"enabled": True, "weight": 0.1},
            "diffusion": {"enabled": True, "weight": 1.0},
        }
    }
    
    combined_loss = CombinedLoss(config)
    
    outputs = {
        "coarse_logits": pred,
        "gt_mask": target,
    }
    
    total, loss_dict = combined_loss(outputs, is_contrastive=False)
    print(f"\nCombined loss: {total.item():.4f}")
    print(f"Loss breakdown: {loss_dict}")
