"""
ConvNeXt-UNet Architecture for Left Atrium Segmentation.

This module implements a UNet-style architecture with a ConvNeXt encoder backbone
(ImageNet pretrained) and a custom decoder with skip connections.

Architecture Overview:
    Input Image (1, H, W)
           ↓
    [ConvNeXt Encoder] (pretrained)
           ↓
    Features at multiple scales
           ↓
    [UNet Decoder with Skip Connections]
           ↓
    Coarse Segmentation Mask (1, H, W)
"""

from typing import Dict, List, Optional, Tuple, Union
import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import (
    convnext_tiny,
    convnext_small,
    convnext_base,
    ConvNeXt_Tiny_Weights,
    ConvNeXt_Small_Weights,
    ConvNeXt_Base_Weights,
)


class ConvBlock(nn.Module):
    """
    Convolutional block with Conv -> BatchNorm -> GELU.
    
    Args:
        in_channels: Number of input channels.
        out_channels: Number of output channels.
        kernel_size: Kernel size for convolution.
        dropout: Dropout probability.
    """
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        dropout: float = 0.0,
    ):
        super().__init__()
        
        self.conv = nn.Sequential(
            nn.Conv2d(
                in_channels, out_channels,
                kernel_size=kernel_size,
                padding=kernel_size // 2,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
            nn.Dropout2d(dropout) if dropout > 0 else nn.Identity(),
            nn.Conv2d(
                out_channels, out_channels,
                kernel_size=kernel_size,
                padding=kernel_size // 2,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class AttentionBlock(nn.Module):
    """
    Attention gate for skip connections.
    
    Applies attention to skip connection features based on decoder features.
    
    Args:
        gate_channels: Number of channels in gating signal.
        skip_channels: Number of channels in skip connection.
        inter_channels: Number of intermediate channels.
    """
    
    def __init__(
        self,
        gate_channels: int,
        skip_channels: int,
        inter_channels: Optional[int] = None,
    ):
        super().__init__()
        
        if inter_channels is None:
            inter_channels = skip_channels // 2
        
        self.W_gate = nn.Sequential(
            nn.Conv2d(gate_channels, inter_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(inter_channels),
        )
        
        self.W_skip = nn.Sequential(
            nn.Conv2d(skip_channels, inter_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(inter_channels),
        )
        
        self.psi = nn.Sequential(
            nn.Conv2d(inter_channels, 1, kernel_size=1, bias=False),
            nn.BatchNorm2d(1),
            nn.Sigmoid(),
        )
        
        self.relu = nn.ReLU(inplace=True)
    
    def forward(
        self,
        gate: torch.Tensor,
        skip: torch.Tensor,
    ) -> torch.Tensor:
        """
        Apply attention to skip connection.
        
        Args:
            gate: Gating signal from decoder (B, C_gate, H, W).
            skip: Skip connection from encoder (B, C_skip, H', W').
            
        Returns:
            Attention-weighted skip connection.
        """
        # Resize gate to match skip dimensions
        gate_resized = F.interpolate(
            gate, size=skip.shape[2:], mode="bilinear", align_corners=False
        )
        
        g = self.W_gate(gate_resized)
        s = self.W_skip(skip)
        
        attention = self.psi(self.relu(g + s))
        
        return skip * attention


class DecoderBlock(nn.Module):
    """
    Decoder block with upsampling and skip connection fusion.
    
    Args:
        in_channels: Number of input channels from previous decoder block.
        skip_channels: Number of channels from skip connection.
        out_channels: Number of output channels.
        use_attention: Whether to use attention gates.
        dropout: Dropout probability.
    """
    
    def __init__(
        self,
        in_channels: int,
        skip_channels: int,
        out_channels: int,
        use_attention: bool = True,
        dropout: float = 0.0,
    ):
        super().__init__()
        
        self.use_attention = use_attention
        
        # Upsampling
        self.up = nn.ConvTranspose2d(
            in_channels, in_channels // 2,
            kernel_size=2, stride=2,
        )
        
        # Attention gate
        if use_attention:
            self.attention = AttentionBlock(
                gate_channels=in_channels // 2,
                skip_channels=skip_channels,
            )
        
        # Convolution block
        self.conv = ConvBlock(
            in_channels=in_channels // 2 + skip_channels,
            out_channels=out_channels,
            dropout=dropout,
        )
    
    def forward(
        self,
        x: torch.Tensor,
        skip: torch.Tensor,
    ) -> torch.Tensor:
        """
        Forward pass through decoder block.
        
        Args:
            x: Input from previous decoder block.
            skip: Skip connection from encoder.
            
        Returns:
            Decoded features.
        """
        x = self.up(x)
        
        # Resize if needed
        if x.shape[2:] != skip.shape[2:]:
            x = F.interpolate(
                x, size=skip.shape[2:], mode="bilinear", align_corners=False
            )
        
        # Apply attention to skip connection
        if self.use_attention:
            skip = self.attention(x, skip)
        
        # Concatenate and convolve
        x = torch.cat([x, skip], dim=1)
        x = self.conv(x)
        
        return x


class ConvNeXtEncoder(nn.Module):
    """
    ConvNeXt encoder for feature extraction.
    
    Uses pretrained ConvNeXt backbone and extracts features at multiple scales
    for skip connections.
    
    Args:
        encoder_name: ConvNeXt variant ('convnext_tiny', 'convnext_small', 'convnext_base').
        pretrained: Whether to use ImageNet pretrained weights.
        in_channels: Number of input channels (will adapt first layer if != 3).
    """
    
    # Output channels for each ConvNeXt variant at each stage
    ENCODER_CHANNELS = {
        "convnext_tiny": [96, 192, 384, 768],
        "convnext_small": [96, 192, 384, 768],
        "convnext_base": [128, 256, 512, 1024],
    }
    
    def __init__(
        self,
        encoder_name: str = "convnext_small",
        pretrained: bool = True,
        in_channels: int = 1,
    ):
        super().__init__()
        
        self.encoder_name = encoder_name
        self.in_channels = in_channels
        
        # Load pretrained model
        if encoder_name == "convnext_tiny":
            weights = ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if pretrained else None
            backbone = convnext_tiny(weights=weights)
        elif encoder_name == "convnext_small":
            # Prefer loading a local cached state dict if available to avoid
            # torchvision triggering a network download on compute nodes.
            if pretrained:
                # Candidate filenames torchvision or our downloader might have placed
                candidates = [
                    os.path.join(os.environ.get("TORCH_HOME", "~/.cache/torch"), "hub", "checkpoints", "convnext_small_torchvision_imagenet1k_v1.pth"),
                    os.path.join(os.environ.get("TORCH_HOME", "~/.cache/torch"), "hub", "checkpoints", "convnext_small-0c510722.pth"),
                    os.path.join(os.environ.get("XDG_CACHE_HOME", "~/.cache"), "torch", "hub", "checkpoints", "convnext_small_torchvision_imagenet1k_v1.pth"),
                    os.path.join(os.environ.get("HOME", "~"), ".cache", "torch", "hub", "checkpoints", "convnext_small_torchvision_imagenet1k_v1.pth"),
                    os.path.join(os.getcwd(), "convnext_small_local.pth"),
                ]

                found_path = None
                for p in candidates:
                    p = os.path.expanduser(p)
                    if os.path.isfile(p):
                        found_path = p
                        break

                if found_path is not None:
                    # Instantiate model without automatic weight loading
                    backbone = convnext_small(weights=None)
                    try:
                        import torch as _torch

                        sd = _torch.load(found_path, map_location="cpu")
                        # unwrap common checkpoint wrappers
                        if isinstance(sd, dict):
                            # possible keys: model_state_dict, state_dict, or raw param dict
                            if "model_state_dict" in sd:
                                sd = sd["model_state_dict"]
                            elif "state_dict" in sd:
                                sd = sd["state_dict"]

                            # strip common prefixes
                            if any(k.startswith("model.") for k in list(sd.keys())):
                                sd = {k.replace("model.", ""): v for k, v in sd.items()}
                            if any(k.startswith("backbone.") for k in list(sd.keys())):
                                sd = {k.replace("backbone.", ""): v for k, v in sd.items()}

                        # Load permissively — allow missing keys or mismatches
                        missing, unexpected = backbone.load_state_dict(sd, strict=False)
                        if missing:
                            print(f"Warning: missing keys when loading ConvNeXt-small from {found_path}: {len(missing)}")
                        if unexpected:
                            print(f"Warning: unexpected keys when loading ConvNeXt-small from {found_path}: {len(unexpected)}")
                    except Exception as e:
                        print(f"Failed to load local ConvNeXt-small weights from {found_path}: {e}")
                        # Fall back to torchvision weight loader which may attempt download
                        weights = ConvNeXt_Small_Weights.IMAGENET1K_V1
                        backbone = convnext_small(weights=weights)
                else:
                    weights = ConvNeXt_Small_Weights.IMAGENET1K_V1
                    backbone = convnext_small(weights=weights)
            else:
                backbone = convnext_small(weights=None)
        elif encoder_name == "convnext_base":
            weights = ConvNeXt_Base_Weights.IMAGENET1K_V1 if pretrained else None
            backbone = convnext_base(weights=weights)
        else:
            raise ValueError(f"Unknown encoder: {encoder_name}")
        
        # Get feature stages
        self.features = backbone.features
        
        # Adapt first layer for different input channels
        if in_channels != 3:
            orig_conv = self.features[0][0]  # First conv in stem
            new_conv = nn.Conv2d(
                in_channels, orig_conv.out_channels,
                kernel_size=orig_conv.kernel_size,
                stride=orig_conv.stride,
                padding=orig_conv.padding,
                bias=orig_conv.bias is not None,
            )
            
            # Initialize with mean of original weights
            if pretrained:
                with torch.no_grad():
                    new_conv.weight[:] = orig_conv.weight.mean(dim=1, keepdim=True)
                    if orig_conv.bias is not None:
                        new_conv.bias[:] = orig_conv.bias
            
            self.features[0][0] = new_conv
        
        # Get output channels
        self.out_channels = self.ENCODER_CHANNELS[encoder_name]
    
    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        """
        Extract multi-scale features.
        
        Args:
            x: Input tensor of shape (B, C, H, W).
            
        Returns:
            List of feature maps at 4 different scales.
        """
        features = []
        
        # ConvNeXt features structure:
        # features[0]: stem (conv + layernorm)
        # features[1]: stage1
        # features[2]: downsample
        # features[3]: stage2
        # features[4]: downsample  
        # features[5]: stage3
        # features[6]: downsample
        # features[7]: stage4
        
        # Stem
        x = self.features[0](x)
        
        # Stage 1
        x = self.features[1](x)
        features.append(x)  # 1/4 scale
        
        # Stage 2
        x = self.features[2](x)  # downsample
        x = self.features[3](x)
        features.append(x)  # 1/8 scale
        
        # Stage 3
        x = self.features[4](x)  # downsample
        x = self.features[5](x)
        features.append(x)  # 1/16 scale
        
        # Stage 4
        x = self.features[6](x)  # downsample
        x = self.features[7](x)
        features.append(x)  # 1/32 scale
        
        return features


class UNetDecoder(nn.Module):
    """
    UNet-style decoder with skip connections.
    
    Args:
        encoder_channels: List of encoder channel counts at each scale.
        decoder_channels: List of decoder channel counts.
        out_channels: Number of output channels.
        use_attention: Whether to use attention gates.
        dropout: Dropout probability.
    """
    
    def __init__(
        self,
        encoder_channels: List[int] = [96, 192, 384, 768],
        decoder_channels: List[int] = [256, 128, 64, 32],
        out_channels: int = 1,
        use_attention: bool = True,
        dropout: float = 0.1,
    ):
        super().__init__()
        
        self.encoder_channels = encoder_channels
        self.decoder_channels = decoder_channels
        
        # Center block (process deepest features)
        self.center = ConvBlock(
            encoder_channels[-1], decoder_channels[0],
            dropout=dropout,
        )
        
        # Decoder blocks (from deep to shallow)
        self.decoder_blocks = nn.ModuleList()
        
        in_channels = decoder_channels[0]
        for i, (skip_ch, out_ch) in enumerate(
            zip(reversed(encoder_channels[:-1]), decoder_channels[1:])
        ):
            self.decoder_blocks.append(
                DecoderBlock(
                    in_channels=in_channels,
                    skip_channels=skip_ch,
                    out_channels=out_ch,
                    use_attention=use_attention,
                    dropout=dropout,
                )
            )
            in_channels = out_ch
        
        # Final upsampling and output
        self.final_up = nn.Sequential(
            nn.ConvTranspose2d(
                decoder_channels[-1], decoder_channels[-1] // 2,
                kernel_size=4, stride=4,  # 4x upsampling to reach original size
            ),
            nn.BatchNorm2d(decoder_channels[-1] // 2),
            nn.GELU(),
        )
        
        self.output_conv = nn.Conv2d(
            decoder_channels[-1] // 2, out_channels,
            kernel_size=1,
        )
    
    def forward(
        self,
        encoder_features: List[torch.Tensor],
        return_features: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """
        Decode encoder features to segmentation mask.
        
        Args:
            encoder_features: List of encoder feature maps (shallow to deep).
            return_features: If True, also return intermediate features.
            
        Returns:
            Segmentation logits (and optionally decoder features).
        """
        # Reverse features (deep to shallow for decoding)
        features = list(reversed(encoder_features))
        
        # Center block
        x = self.center(features[0])
        
        # Decoder blocks with skip connections
        for i, decoder_block in enumerate(self.decoder_blocks):
            x = decoder_block(x, features[i + 1])
        
        # Store features before final conv
        decoder_features = x
        
        # Final upsampling
        x = self.final_up(x)
        
        # Output
        logits = self.output_conv(x)
        
        if return_features:
            return logits, decoder_features
        
        return logits


class ConvNeXtUNet(nn.Module):
    """
    ConvNeXt-UNet: UNet with ConvNeXt encoder backbone.
    
    This architecture combines a pretrained ConvNeXt encoder with a custom
    UNet-style decoder for medical image segmentation.
    
    Args:
        encoder_name: ConvNeXt variant to use.
        pretrained: Whether to use ImageNet pretrained encoder.
        in_channels: Number of input image channels.
        out_channels: Number of output channels (classes).
        decoder_channels: Channel counts for decoder blocks.
        use_attention: Whether to use attention gates in decoder.
        dropout: Dropout probability.
    """
    
    def __init__(
        self,
        encoder_name: str = "convnext_small",
        pretrained: bool = True,
        in_channels: int = 1,
        out_channels: int = 1,
        decoder_channels: List[int] = [256, 128, 64, 32],
        use_attention: bool = True,
        dropout: float = 0.1,
    ):
        super().__init__()
        
        # Encoder
        self.encoder = ConvNeXtEncoder(
            encoder_name=encoder_name,
            pretrained=pretrained,
            in_channels=in_channels,
        )
        
        # Decoder
        self.decoder = UNetDecoder(
            encoder_channels=self.encoder.out_channels,
            decoder_channels=decoder_channels,
            out_channels=out_channels,
            use_attention=use_attention,
            dropout=dropout,
        )
        
        # Store config
        self.config = {
            "encoder_name": encoder_name,
            "pretrained": pretrained,
            "in_channels": in_channels,
            "out_channels": out_channels,
            "decoder_channels": decoder_channels,
            "use_attention": use_attention,
            "dropout": dropout,
        }
    
    def forward(
        self,
        x: torch.Tensor,
        return_features: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, List[torch.Tensor], torch.Tensor]]:
        """
        Forward pass through ConvNeXt-UNet.
        
        Args:
            x: Input tensor of shape (B, C, H, W).
            return_features: If True, return encoder and decoder features.
            
        Returns:
            Segmentation logits of shape (B, out_channels, H, W).
            If return_features=True, also returns (encoder_features, decoder_features).
        """
        # Encode
        encoder_features = self.encoder(x)
        
        # Decode
        if return_features:
            logits, decoder_features = self.decoder(
                encoder_features, return_features=True
            )
            return logits, encoder_features, decoder_features
        else:
            logits = self.decoder(encoder_features)
            return logits
    
    def get_encoder_features(self, x: torch.Tensor) -> List[torch.Tensor]:
        """Extract encoder features only."""
        return self.encoder(x)
    
    @classmethod
    def from_config(cls, config: Dict) -> "ConvNeXtUNet":
        """Create model from configuration dictionary."""
        model_config = config.get("model", {}).get("convnext_unet", {})
        return cls(
            encoder_name=model_config.get("encoder_name", "convnext_small"),
            pretrained=model_config.get("pretrained", True),
            in_channels=model_config.get("in_channels", 1),
            out_channels=model_config.get("out_channels", 1),
            decoder_channels=model_config.get("decoder_channels", [256, 128, 64, 32]),
            use_attention=model_config.get("use_attention", True),
            dropout=model_config.get("dropout", 0.1),
        )


if __name__ == "__main__":
    # Test the model
    model = ConvNeXtUNet(
        encoder_name="convnext_small",
        pretrained=False,  # Don't download weights for testing
        in_channels=1,
        out_channels=1,
    )
    
    # Test input
    x = torch.randn(2, 1, 256, 256)
    
    # Forward pass
    logits = model(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {logits.shape}")
    
    # With features
    logits, enc_feats, dec_feats = model(x, return_features=True)
    print(f"Encoder feature shapes: {[f.shape for f in enc_feats]}")
    print(f"Decoder feature shape: {dec_feats.shape}")
