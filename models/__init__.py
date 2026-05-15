"""
Models module for Left Atrium Segmentation Pipeline.

This module provides all model architectures:
- ConvNeXt-UNet backbone for segmentation
- Latent encoder for feature extraction
- Contrastive loss and projection head
- Diffusion-based refinement model
- Full integrated model
"""

from models.convnext_unet import ConvNeXtUNet, ConvNeXtEncoder, UNetDecoder
from models.latent_encoder import LatentEncoder, LatentEncoderWithProjection
from models.contrastive_loss import ContrastiveLoss, ProjectionHead, InfoNCELoss
from models.diffusion_refiner import (
    DiffusionRefiner,
    ConditionalUNet,
    NoiseScheduler,
    DDPMSampler,
    DDIMSampler,
)
from models.full_model import LASegmentationModel

__all__ = [
    # ConvNeXt-UNet
    "ConvNeXtUNet",
    "ConvNeXtEncoder", 
    "UNetDecoder",
    # Latent Encoder
    "LatentEncoder",
    "LatentEncoderWithProjection",
    # Contrastive
    "ContrastiveLoss",
    "ProjectionHead",
    "InfoNCELoss",
    # Diffusion
    "DiffusionRefiner",
    "ConditionalUNet",
    "NoiseScheduler",
    "DDPMSampler",
    "DDIMSampler",
    # Full Model
    "LASegmentationModel",
]
