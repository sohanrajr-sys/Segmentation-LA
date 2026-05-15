"""
Full Left Atrium Segmentation Model.

This module integrates all components into a unified model:
1. ConvNeXt-UNet backbone for coarse segmentation
2. Latent encoder for feature extraction
3. Contrastive learning module
4. Diffusion-based refinement module

The full pipeline:
    Input Image
         ↓
    ConvNeXt-UNet → Coarse Mask + Features
         ↓
    Latent Encoder → Latent z
         ↓
    Contrastive Loss (A2C/A4C alignment)
         ↓
    Diffusion Refiner → Refined Mask
"""

from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.convnext_unet import ConvNeXtUNet
from models.latent_encoder import LatentEncoderWithProjection
from models.contrastive_loss import ContrastiveLoss
from models.diffusion_refiner import DiffusionRefiner


class LASegmentationModel(nn.Module):
    """
    Full Left Atrium Segmentation Model with all components.
    
    This model combines:
    - ConvNeXt-UNet for coarse segmentation
    - Latent encoder with projection head
    - Contrastive learning between A2C/A4C views
    - Diffusion-based mask refinement
    
    Args:
        config: Configuration dictionary with all model hyperparameters.
    """
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__()
        
        self.config = config
        
        # Initialize ConvNeXt-UNet backbone
        self.backbone = ConvNeXtUNet.from_config(config)
        
        # Initialize latent encoder with projection
        self.latent_encoder = LatentEncoderWithProjection.from_config(config)
        
        # Initialize contrastive loss module
        self.contrastive_loss = ContrastiveLoss.from_config(config)
        
        # Initialize diffusion refiner
        self.diffusion_refiner = DiffusionRefiner.from_config(config)
        
        # Store component configs
        self.use_contrastive = config.get("loss", {}).get("contrastive", {}).get("enabled", True)
        self.use_diffusion = config.get("loss", {}).get("diffusion", {}).get("enabled", True)
    
    def forward(
        self,
        image: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        return_all: bool = False,
    ) -> Union[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Forward pass for single-view inference.
        
        Args:
            image: Input image of shape (B, 1, H, W).
            mask: Optional ground truth mask for training.
            return_all: If True, return all intermediate outputs.
            
        Returns:
            If return_all=False: Final segmentation mask.
            If return_all=True: Dictionary with all outputs.
        """
        # Get coarse segmentation and features
        coarse_logits, encoder_features, decoder_features = self.backbone(
            image, return_features=True
        )
        coarse_mask = torch.sigmoid(coarse_logits)
        
        # Get latent vector (without projection for inference)
        z = self.latent_encoder.encode(decoder_features, coarse_logits)
        
        if not return_all:
            if self.use_diffusion:
                # Use diffusion to refine mask
                refined_mask = self.diffusion_refiner.sample(
                    image, coarse_mask, z, method="ddim"
                )
                return refined_mask
            else:
                return coarse_mask
        
        outputs = {
            "coarse_logits": coarse_logits,
            "coarse_mask": coarse_mask,
            "encoder_features": encoder_features,
            "decoder_features": decoder_features,
            "latent_z": z,
        }
        
        if self.use_diffusion and mask is not None:
            # For training: compute diffusion outputs (noise prediction and denoised x0)
            noise_pred, noise, x0_pred = self.diffusion_refiner(
                mask, image, coarse_mask, z
            )
            outputs["noise_pred"] = noise_pred
            outputs["noise"] = noise
            outputs["x0_pred"] = x0_pred
        
        return outputs
    
    def forward_contrastive(
        self,
        a2c_image: torch.Tensor,
        a4c_image: torch.Tensor,
        a2c_mask: Optional[torch.Tensor] = None,
        a4c_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass for contrastive learning with A2C/A4C pairs.
        
        Args:
            a2c_image: A2C view images of shape (B, 1, H, W).
            a4c_image: A4C view images of shape (B, 1, H, W).
            a2c_mask: Optional A2C ground truth masks.
            a4c_mask: Optional A4C ground truth masks.
            
        Returns:
            Dictionary with all outputs for loss computation.
        """
        # Process A2C view
        a2c_outputs = self.forward(a2c_image, a2c_mask, return_all=True)
        
        # Process A4C view  
        a4c_outputs = self.forward(a4c_image, a4c_mask, return_all=True)
        
        # Get projections for contrastive loss
        _, a2c_proj = self.latent_encoder(
            a2c_outputs["decoder_features"],
            a2c_outputs["coarse_logits"],
            return_projection=True,
        )
        _, a4c_proj = self.latent_encoder(
            a4c_outputs["decoder_features"],
            a4c_outputs["coarse_logits"],
            return_projection=True,
        )
        
        # Compute contrastive loss
        contrastive_loss, contrastive_metrics = self.contrastive_loss(
            a2c_proj, a4c_proj, return_metrics=True
        )
        
        return {
            "a2c": a2c_outputs,
            "a4c": a4c_outputs,
            "a2c_projection": a2c_proj,
            "a4c_projection": a4c_proj,
            "contrastive_loss": contrastive_loss,
            "contrastive_metrics": contrastive_metrics,
        }
    
    def training_step(
        self,
        batch: Dict[str, torch.Tensor],
        is_contrastive: bool = True,
    ) -> Dict[str, torch.Tensor]:
        """
        Complete training step.
        
        Args:
            batch: Batch dictionary with images and masks.
            is_contrastive: Whether batch contains A2C/A4C pairs.
            
        Returns:
            Dictionary with all outputs and intermediate values.
        """
        if is_contrastive:
            return self._training_step_contrastive(batch)
        else:
            return self._training_step_single(batch)
    
    def _training_step_single(
        self,
        batch: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        """Training step for single-view batches."""
        image = batch["image"]
        mask = batch["mask"]
        
        outputs = self.forward(image, mask, return_all=True)
        
        return {
            "coarse_logits": outputs["coarse_logits"],
            "coarse_mask": outputs["coarse_mask"],
            "latent_z": outputs["latent_z"],
            "noise_pred": outputs.get("noise_pred"),
            "noise": outputs.get("noise"),
            "x0_pred": outputs.get("x0_pred"),
            "gt_mask": mask,
        }
    
    def _training_step_contrastive(
        self,
        batch: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        """Training step for contrastive A2C/A4C batches."""
        outputs = self.forward_contrastive(
            a2c_image=batch["a2c_image"],
            a4c_image=batch["a4c_image"],
            a2c_mask=batch.get("a2c_mask"),
            a4c_mask=batch.get("a4c_mask"),
        )
        
        # Combine into flat structure for loss computation
        return {
            # A2C outputs
            "a2c_coarse_logits": outputs["a2c"]["coarse_logits"],
            "a2c_coarse_mask": outputs["a2c"]["coarse_mask"],
            "a2c_latent_z": outputs["a2c"]["latent_z"],
            "a2c_noise_pred": outputs["a2c"].get("noise_pred"),
            "a2c_noise": outputs["a2c"].get("noise"),
            "a2c_x0_pred": outputs["a2c"].get("x0_pred"),
            # A4C outputs
            "a4c_coarse_logits": outputs["a4c"]["coarse_logits"],
            "a4c_coarse_mask": outputs["a4c"]["coarse_mask"],
            "a4c_latent_z": outputs["a4c"]["latent_z"],
            "a4c_noise_pred": outputs["a4c"].get("noise_pred"),
            "a4c_noise": outputs["a4c"].get("noise"),
            "a4c_x0_pred": outputs["a4c"].get("x0_pred"),
            # Contrastive
            "contrastive_loss": outputs["contrastive_loss"],
            "contrastive_metrics": outputs["contrastive_metrics"],
            # Ground truth
            "a2c_gt_mask": batch.get("a2c_mask"),
            "a4c_gt_mask": batch.get("a4c_mask"),
        }
    
    @torch.no_grad()
    def predict(
        self,
        image: torch.Tensor,
        use_diffusion: bool = True,
        return_coarse: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """
        Inference method for prediction.
        
        Args:
            image: Input image of shape (B, 1, H, W).
            use_diffusion: Whether to use diffusion refinement.
            return_coarse: Whether to also return coarse mask.
            
        Returns:
            Final segmentation mask (and optionally coarse mask).
        """
        self.eval()
        
        # Get coarse segmentation
        coarse_logits, _, decoder_features = self.backbone(image, return_features=True)
        coarse_mask = torch.sigmoid(coarse_logits)
        
        if not use_diffusion or not self.use_diffusion:
            if return_coarse:
                return coarse_mask, coarse_mask
            return coarse_mask
        
        # Get latent vector
        z = self.latent_encoder.encode(decoder_features, coarse_logits)
        
        # Refine with diffusion
        refined_mask = self.diffusion_refiner.sample(
            image, coarse_mask, z, method="ddim"
        )
        
        if return_coarse:
            return refined_mask, coarse_mask
        return refined_mask
    
    def get_latent(self, image: torch.Tensor) -> torch.Tensor:
        """Extract latent vector for an image."""
        coarse_logits, _, decoder_features = self.backbone(image, return_features=True)
        z = self.latent_encoder.encode(decoder_features, coarse_logits)
        return z
    
    def freeze_backbone(self):
        """Freeze backbone weights (for fine-tuning diffusion only)."""
        for param in self.backbone.parameters():
            param.requires_grad = False
    
    def unfreeze_backbone(self):
        """Unfreeze backbone weights."""
        for param in self.backbone.parameters():
            param.requires_grad = True
    
    def get_optimizer_groups(
        self,
        lr: float = 1e-4,
        weight_decay: float = 0.01,
        backbone_lr_scale: float = 0.1,
    ) -> List[Dict[str, Any]]:
        """
        Get parameter groups with different learning rates.
        
        Args:
            lr: Base learning rate.
            weight_decay: Weight decay.
            backbone_lr_scale: Learning rate multiplier for pretrained backbone.
            
        Returns:
            List of parameter groups for optimizer.
        """
        # Backbone encoder (pretrained) - lower learning rate
        backbone_encoder_params = list(self.backbone.encoder.parameters())
        
        # Backbone decoder - full learning rate
        backbone_decoder_params = list(self.backbone.decoder.parameters())
        
        # Other modules - full learning rate
        other_params = (
            list(self.latent_encoder.parameters())
            + list(self.diffusion_refiner.parameters())
        )
        
        return [
            {
                "params": backbone_encoder_params,
                "lr": lr * backbone_lr_scale,
                "weight_decay": weight_decay,
            },
            {
                "params": backbone_decoder_params,
                "lr": lr,
                "weight_decay": weight_decay,
            },
            {
                "params": other_params,
                "lr": lr,
                "weight_decay": weight_decay,
            },
        ]
    
    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> "LASegmentationModel":
        """Create model from configuration dictionary."""
        return cls(config)
    
    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str,
        config: Optional[Dict[str, Any]] = None,
        device: str = "cpu",
    ) -> "LASegmentationModel":
        """
        Load model from checkpoint.
        
        Args:
            checkpoint_path: Path to checkpoint file.
            config: Optional config (will use checkpoint config if not provided).
            device: Device to load model on.
            
        Returns:
            Loaded model.
        """
        checkpoint = torch.load(checkpoint_path, map_location=device)
        
        if config is None:
            config = checkpoint.get("config", {})
        
        model = cls.from_config(config)
        model.load_state_dict(checkpoint["model_state_dict"])
        
        return model


def create_model(config: Dict[str, Any]) -> LASegmentationModel:
    """Factory function to create the full model."""
    return LASegmentationModel.from_config(config)


if __name__ == "__main__":
    # Test the full model
    from configs import load_config
    import os
    
    # Create a simple test config
    config = {
        "model": {
            "convnext_unet": {
                "encoder_name": "convnext_small",
                "pretrained": False,
                "in_channels": 1,
                "out_channels": 1,
                "decoder_channels": [256, 128, 64, 32],
                "use_attention": True,
                "dropout": 0.1,
            },
            "latent_encoder": {
                "latent_dim": 128,
                "hidden_dims": [512, 256],
                "use_batch_norm": True,
                "dropout": 0.1,
                "l2_normalize": True,
            },
            "contrastive": {
                "projection_dim": 64,
                "hidden_dim": 128,
                "temperature": 0.07,
                "use_hard_negatives": True,
            },
            "diffusion": {
                "num_train_timesteps": 100,
                "num_inference_timesteps": 10,
                "beta_start": 0.0001,
                "beta_end": 0.02,
                "beta_schedule": "linear",
                "unet_channels": 32,
                "channel_multipliers": [1, 2, 4],
                "num_res_blocks": 2,
                "attention_resolutions": [16, 8],
                "dropout": 0.1,
            },
        },
        "loss": {
            "contrastive": {"enabled": True},
            "diffusion": {"enabled": True},
        },
    }
    
    # Create model
    model = LASegmentationModel(config)
    print(f"Model created successfully")
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    # Test single-view forward
    batch_size = 2
    image = torch.randn(batch_size, 1, 256, 256)
    mask = torch.randn(batch_size, 1, 256, 256)
    
    outputs = model(image, mask, return_all=True)
    print(f"\nSingle-view outputs:")
    print(f"  Coarse logits shape: {outputs['coarse_logits'].shape}")
    print(f"  Coarse mask shape: {outputs['coarse_mask'].shape}")
    print(f"  Latent z shape: {outputs['latent_z'].shape}")
    
    # Test contrastive forward
    a2c_image = torch.randn(batch_size, 1, 256, 256)
    a4c_image = torch.randn(batch_size, 1, 256, 256)
    a2c_mask = torch.randn(batch_size, 1, 256, 256)
    a4c_mask = torch.randn(batch_size, 1, 256, 256)
    
    outputs = model.forward_contrastive(a2c_image, a4c_image, a2c_mask, a4c_mask)
    print(f"\nContrastive outputs:")
    print(f"  Contrastive loss: {outputs['contrastive_loss'].item():.4f}")
    print(f"  Contrastive metrics: {outputs['contrastive_metrics']}")
    
    # Test inference
    model.eval()
    with torch.no_grad():
        pred = model.predict(image, use_diffusion=True)
        print(f"\nPrediction shape: {pred.shape}")
