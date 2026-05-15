"""
Latent Space Encoder for Left Atrium Segmentation.

This module implements the latent encoder that takes image features and
coarse segmentation mask to produce an L2-normalized latent vector z.

The latent vector is used for:
1. Contrastive learning (InfoNCE loss between A2C/A4C views)
2. Conditioning the diffusion refinement module
"""

from typing import Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


class LatentEncoder(nn.Module):
    """
    Latent space encoder for multi-view cardiac segmentation.
    
    Takes image features and coarse mask as input, produces L2-normalized
    latent vector z.
    
    Args:
        feature_dim: Dimension of input image features.
        mask_channels: Number of mask channels.
        latent_dim: Dimension of output latent vector.
        hidden_dims: List of hidden layer dimensions.
        use_batch_norm: Whether to use batch normalization.
        dropout: Dropout probability.
        l2_normalize: Whether to L2-normalize the output.
    """
    
    def __init__(
        self,
        feature_dim: int = 32,  # Last decoder channel
        mask_channels: int = 1,
        latent_dim: int = 128,
        hidden_dims: List[int] = [512, 256],
        use_batch_norm: bool = True,
        dropout: float = 0.1,
        l2_normalize: bool = True,
    ):
        super().__init__()
        
        self.feature_dim = feature_dim
        self.mask_channels = mask_channels
        self.latent_dim = latent_dim
        self.l2_normalize = l2_normalize
        
        # Mask encoder
        self.mask_encoder = nn.Sequential(
            nn.Conv2d(mask_channels, 16, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(16) if use_batch_norm else nn.Identity(),
            nn.GELU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(32) if use_batch_norm else nn.Identity(),
            nn.GELU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64) if use_batch_norm else nn.Identity(),
            nn.GELU(),
            nn.AdaptiveAvgPool2d(1),
        )
        
        # Feature encoder (processes decoder features)
        self.feature_encoder = nn.Sequential(
            nn.Conv2d(feature_dim, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64) if use_batch_norm else nn.Identity(),
            nn.GELU(),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(128) if use_batch_norm else nn.Identity(),
            nn.GELU(),
            nn.AdaptiveAvgPool2d(1),
        )
        
        # Combined MLP
        combined_dim = 64 + 128  # mask_encoder + feature_encoder output
        
        layers = []
        in_dim = combined_dim
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(in_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim) if use_batch_norm else nn.Identity(),
                nn.GELU(),
                nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
            ])
            in_dim = hidden_dim
        
        layers.append(nn.Linear(in_dim, latent_dim))
        
        self.mlp = nn.Sequential(*layers)
    
    def forward(
        self,
        features: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Encode image features and mask into latent vector.
        
        Args:
            features: Decoder features of shape (B, C, H, W).
            mask: Coarse mask (logits or probabilities) of shape (B, 1, H, W).
            
        Returns:
            Latent vector z of shape (B, latent_dim).
        """
        # Encode mask
        mask_enc = self.mask_encoder(mask)  # (B, 64, 1, 1)
        mask_enc = mask_enc.flatten(1)  # (B, 64)
        
        # Encode features
        feat_enc = self.feature_encoder(features)  # (B, 128, 1, 1)
        feat_enc = feat_enc.flatten(1)  # (B, 128)
        
        # Combine and project
        combined = torch.cat([mask_enc, feat_enc], dim=1)  # (B, 192)
        z = self.mlp(combined)  # (B, latent_dim)
        
        # L2 normalize
        if self.l2_normalize:
            z = F.normalize(z, p=2, dim=1)
        
        return z
    
    @classmethod
    def from_config(cls, config: Dict) -> "LatentEncoder":
        """Create encoder from configuration dictionary."""
        model_config = config.get("model", {}).get("latent_encoder", {})
        decoder_config = config.get("model", {}).get("convnext_unet", {})
        
        # Get feature dimension from decoder config
        decoder_channels = decoder_config.get("decoder_channels", [256, 128, 64, 32])
        feature_dim = decoder_channels[-1]  # Last decoder channel
        
        return cls(
            feature_dim=feature_dim,
            mask_channels=decoder_config.get("out_channels", 1),
            latent_dim=model_config.get("latent_dim", 128),
            hidden_dims=model_config.get("hidden_dims", [512, 256]),
            use_batch_norm=model_config.get("use_batch_norm", True),
            dropout=model_config.get("dropout", 0.1),
            l2_normalize=model_config.get("l2_normalize", True),
        )


class LatentEncoderWithProjection(nn.Module):
    """
    Latent encoder with additional projection head for contrastive learning.
    
    The projection head projects the latent vector to a lower-dimensional
    space for computing the contrastive loss.
    
    Args:
        feature_dim: Dimension of input image features.
        mask_channels: Number of mask channels.
        latent_dim: Dimension of latent vector z.
        projection_dim: Dimension of projection output.
        hidden_dims: List of hidden layer dimensions for latent encoder.
        projection_hidden_dim: Hidden dimension for projection head.
        use_batch_norm: Whether to use batch normalization.
        dropout: Dropout probability.
    """
    
    def __init__(
        self,
        feature_dim: int = 32,
        mask_channels: int = 1,
        latent_dim: int = 128,
        projection_dim: int = 64,
        hidden_dims: List[int] = [512, 256],
        projection_hidden_dim: int = 128,
        use_batch_norm: bool = True,
        dropout: float = 0.1,
    ):
        super().__init__()
        
        self.latent_dim = latent_dim
        self.projection_dim = projection_dim
        
        # Main latent encoder
        self.latent_encoder = LatentEncoder(
            feature_dim=feature_dim,
            mask_channels=mask_channels,
            latent_dim=latent_dim,
            hidden_dims=hidden_dims,
            use_batch_norm=use_batch_norm,
            dropout=dropout,
            l2_normalize=True,
        )
        
        # Projection head for contrastive learning
        self.projection_head = nn.Sequential(
            nn.Linear(latent_dim, projection_hidden_dim),
            nn.BatchNorm1d(projection_hidden_dim) if use_batch_norm else nn.Identity(),
            nn.GELU(),
            nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
            nn.Linear(projection_hidden_dim, projection_dim),
        )
    
    def forward(
        self,
        features: torch.Tensor,
        mask: torch.Tensor,
        return_projection: bool = True,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """
        Encode features and mask into latent and projection spaces.
        
        Args:
            features: Decoder features of shape (B, C, H, W).
            mask: Coarse mask of shape (B, 1, H, W).
            return_projection: Whether to also return projection.
            
        Returns:
            Latent vector z of shape (B, latent_dim).
            If return_projection=True, also returns projection of shape (B, projection_dim).
        """
        # Get latent vector
        z = self.latent_encoder(features, mask)
        
        if not return_projection:
            return z
        
        # Project for contrastive loss
        projection = self.projection_head(z)
        projection = F.normalize(projection, p=2, dim=1)
        
        return z, projection
    
    def encode(
        self,
        features: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """Get latent vector only (for inference)."""
        return self.latent_encoder(features, mask)
    
    def project(self, z: torch.Tensor) -> torch.Tensor:
        """Project latent vector to contrastive space."""
        projection = self.projection_head(z)
        return F.normalize(projection, p=2, dim=1)
    
    @classmethod
    def from_config(cls, config: Dict) -> "LatentEncoderWithProjection":
        """Create encoder from configuration dictionary."""
        latent_config = config.get("model", {}).get("latent_encoder", {})
        contrastive_config = config.get("model", {}).get("contrastive", {})
        decoder_config = config.get("model", {}).get("convnext_unet", {})
        
        decoder_channels = decoder_config.get("decoder_channels", [256, 128, 64, 32])
        feature_dim = decoder_channels[-1]
        
        return cls(
            feature_dim=feature_dim,
            mask_channels=decoder_config.get("out_channels", 1),
            latent_dim=latent_config.get("latent_dim", 128),
            projection_dim=contrastive_config.get("projection_dim", 64),
            hidden_dims=latent_config.get("hidden_dims", [512, 256]),
            projection_hidden_dim=contrastive_config.get("hidden_dim", 128),
            use_batch_norm=latent_config.get("use_batch_norm", True),
            dropout=latent_config.get("dropout", 0.1),
        )


if __name__ == "__main__":
    # Test latent encoder
    encoder = LatentEncoderWithProjection(
        feature_dim=32,
        mask_channels=1,
        latent_dim=128,
        projection_dim=64,
    )
    
    # Test inputs
    features = torch.randn(4, 32, 64, 64)
    mask = torch.randn(4, 1, 256, 256)
    
    # Forward pass
    z, proj = encoder(features, mask)
    print(f"Features shape: {features.shape}")
    print(f"Mask shape: {mask.shape}")
    print(f"Latent z shape: {z.shape}")
    print(f"Projection shape: {proj.shape}")
    
    # Check normalization
    print(f"Z norm: {z.norm(dim=1)}")
    print(f"Projection norm: {proj.norm(dim=1)}")
