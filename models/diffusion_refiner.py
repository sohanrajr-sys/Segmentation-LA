"""
Diffusion-Based Refinement Module for Left Atrium Segmentation.

This module implements a conditional diffusion model that refines coarse
segmentation masks. The diffusion model takes as input:
- Original ultrasound image
- Coarse segmentation mask from ConvNeXt-UNet
- Latent vector z from latent encoder

And outputs a refined segmentation mask.

Supports:
- DDPM (Denoising Diffusion Probabilistic Models) training
- DDIM (Denoising Diffusion Implicit Models) sampling for faster inference
"""

import math
from typing import Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


# =============================================================================
# Noise Scheduler
# =============================================================================

class NoiseScheduler:
    """
    Noise scheduler for diffusion models.
    
    Implements various beta schedules and provides methods for adding noise
    and computing training targets.
    
    Args:
        num_train_timesteps: Number of diffusion timesteps.
        beta_start: Starting value of beta.
        beta_end: Ending value of beta.
        beta_schedule: Schedule type ('linear', 'cosine', 'quadratic').
    """
    
    def __init__(
        self,
        num_train_timesteps: int = 1000,
        beta_start: float = 0.0001,
        beta_end: float = 0.02,
        beta_schedule: str = "linear",
    ):
        self.num_train_timesteps = num_train_timesteps
        self.beta_start = beta_start
        self.beta_end = beta_end
        self.beta_schedule = beta_schedule
        
        # Compute beta schedule
        if beta_schedule == "linear":
            self.betas = torch.linspace(beta_start, beta_end, num_train_timesteps)
        elif beta_schedule == "cosine":
            self.betas = self._cosine_beta_schedule(num_train_timesteps)
        elif beta_schedule == "quadratic":
            self.betas = torch.linspace(
                beta_start ** 0.5, beta_end ** 0.5, num_train_timesteps
            ) ** 2
        else:
            raise ValueError(f"Unknown beta schedule: {beta_schedule}")
        
        # Compute alpha values
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        self.alphas_cumprod_prev = F.pad(self.alphas_cumprod[:-1], (1, 0), value=1.0)
        
        # Computations for diffusion q(x_t | x_{t-1})
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alphas_cumprod)
        
        # Computations for posterior q(x_{t-1} | x_t, x_0)
        self.posterior_variance = (
            self.betas * (1.0 - self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)
        )
        self.posterior_log_variance_clipped = torch.log(
            torch.cat([self.posterior_variance[1:2], self.posterior_variance[1:]])
        )
        self.posterior_mean_coef1 = (
            self.betas * torch.sqrt(self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)
        )
        self.posterior_mean_coef2 = (
            (1.0 - self.alphas_cumprod_prev) * torch.sqrt(self.alphas) / (1.0 - self.alphas_cumprod)
        )
    
    def _cosine_beta_schedule(self, timesteps: int, s: float = 0.008) -> torch.Tensor:
        """Cosine schedule as proposed in Improved DDPM paper."""
        steps = timesteps + 1
        x = torch.linspace(0, timesteps, steps)
        alphas_cumprod = torch.cos(((x / timesteps) + s) / (1 + s) * math.pi * 0.5) ** 2
        alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
        betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
        return torch.clip(betas, 0.0001, 0.9999)
    
    def add_noise(
        self,
        x_0: torch.Tensor,
        noise: torch.Tensor,
        timesteps: torch.Tensor,
    ) -> torch.Tensor:
        """
        Add noise to clean data using the forward diffusion process.
        
        q(x_t | x_0) = N(x_t; sqrt(alpha_bar_t) * x_0, (1 - alpha_bar_t) * I)
        
        Args:
            x_0: Clean data of shape (B, C, H, W).
            noise: Noise of same shape as x_0.
            timesteps: Timesteps of shape (B,).
            
        Returns:
            Noisy data x_t.
        """
        device = x_0.device
        
        sqrt_alpha = self.sqrt_alphas_cumprod.to(device)[timesteps]
        sqrt_one_minus_alpha = self.sqrt_one_minus_alphas_cumprod.to(device)[timesteps]
        
        # Reshape for broadcasting
        while sqrt_alpha.dim() < x_0.dim():
            sqrt_alpha = sqrt_alpha.unsqueeze(-1)
            sqrt_one_minus_alpha = sqrt_one_minus_alpha.unsqueeze(-1)
        
        return sqrt_alpha * x_0 + sqrt_one_minus_alpha * noise
    
    def get_velocity(
        self,
        x_0: torch.Tensor,
        noise: torch.Tensor,
        timesteps: torch.Tensor,
    ) -> torch.Tensor:
        """Compute velocity target for v-prediction."""
        device = x_0.device
        
        sqrt_alpha = self.sqrt_alphas_cumprod.to(device)[timesteps]
        sqrt_one_minus_alpha = self.sqrt_one_minus_alphas_cumprod.to(device)[timesteps]
        
        while sqrt_alpha.dim() < x_0.dim():
            sqrt_alpha = sqrt_alpha.unsqueeze(-1)
            sqrt_one_minus_alpha = sqrt_one_minus_alpha.unsqueeze(-1)
        
        return sqrt_alpha * noise - sqrt_one_minus_alpha * x_0

    def predict_x0_from_noise(
        self,
        noisy: torch.Tensor,
        noise_pred: torch.Tensor,
        timesteps: torch.Tensor,
    ) -> torch.Tensor:
        """
        Given a noisy sample x_t and predicted noise, compute the predicted x_0.

        x_t = sqrt(alpha_bar_t) * x_0 + sqrt(1 - alpha_bar_t) * noise
        => x_0 = (x_t - sqrt(1 - alpha_bar_t) * noise) / sqrt(alpha_bar_t)
        """
        device = noisy.device

        sqrt_alpha = self.sqrt_alphas_cumprod.to(device)[timesteps]
        sqrt_one_minus_alpha = self.sqrt_one_minus_alphas_cumprod.to(device)[timesteps]

        # Reshape for broadcasting
        while sqrt_alpha.dim() < noisy.dim():
            sqrt_alpha = sqrt_alpha.unsqueeze(-1)
            sqrt_one_minus_alpha = sqrt_one_minus_alpha.unsqueeze(-1)

        x0_pred = (noisy - sqrt_one_minus_alpha * noise_pred) / (sqrt_alpha + 1e-12)
        return x0_pred


# =============================================================================
# Conditional Denoising UNet
# =============================================================================

class SinusoidalPositionEmbeddings(nn.Module):
    """Sinusoidal position embeddings for timesteps."""
    
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
    
    def forward(self, time: torch.Tensor) -> torch.Tensor:
        device = time.device
        half_dim = self.dim // 2
        embeddings = math.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        embeddings = time[:, None] * embeddings[None, :]
        embeddings = torch.cat([embeddings.sin(), embeddings.cos()], dim=-1)
        return embeddings


class ResBlock(nn.Module):
    """
    Residual block with time embedding.
    
    Args:
        in_channels: Input channels.
        out_channels: Output channels.
        time_emb_dim: Time embedding dimension.
        dropout: Dropout probability.
    """
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        time_emb_dim: int,
        dropout: float = 0.1,
    ):
        super().__init__()
        
        self.conv1 = nn.Sequential(
            nn.GroupNorm(32, in_channels),
            nn.SiLU(),
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
        )
        
        self.time_mlp = nn.Sequential(
            nn.SiLU(),
            nn.Linear(time_emb_dim, out_channels * 2),
        )
        
        self.conv2 = nn.Sequential(
            nn.GroupNorm(32, out_channels),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
        )
        
        if in_channels != out_channels:
            self.shortcut = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        else:
            self.shortcut = nn.Identity()
    
    def forward(
        self,
        x: torch.Tensor,
        time_emb: torch.Tensor,
    ) -> torch.Tensor:
        h = self.conv1(x)
        
        # Add time embedding
        time_emb = self.time_mlp(time_emb)
        scale, shift = time_emb.chunk(2, dim=1)
        h = h * (1 + scale[:, :, None, None]) + shift[:, :, None, None]
        
        h = self.conv2(h)
        
        return h + self.shortcut(x)


class AttentionBlock2D(nn.Module):
    """Self-attention block for 2D feature maps."""
    
    def __init__(self, channels: int, num_heads: int = 8):
        super().__init__()
        
        self.norm = nn.GroupNorm(32, channels)
        self.attention = nn.MultiheadAttention(
            channels, num_heads, batch_first=True
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        
        # Normalize and reshape
        h = self.norm(x)
        h = h.view(B, C, H * W).transpose(1, 2)  # (B, H*W, C)
        
        # Self-attention
        h, _ = self.attention(h, h, h)
        
        # Reshape back
        h = h.transpose(1, 2).view(B, C, H, W)
        
        return x + h


class DownBlock(nn.Module):
    """Downsampling block for UNet."""
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        time_emb_dim: int,
        num_res_blocks: int = 2,
        use_attention: bool = False,
        dropout: float = 0.1,
    ):
        super().__init__()
        
        self.res_blocks = nn.ModuleList()
        self.attention_blocks = nn.ModuleList()
        
        for i in range(num_res_blocks):
            self.res_blocks.append(
                ResBlock(
                    in_channels if i == 0 else out_channels,
                    out_channels,
                    time_emb_dim,
                    dropout,
                )
            )
            if use_attention:
                self.attention_blocks.append(AttentionBlock2D(out_channels))
            else:
                self.attention_blocks.append(nn.Identity())
        
        self.downsample = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=2, padding=1)
    
    def forward(
        self,
        x: torch.Tensor,
        time_emb: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return x after downsample and skip (before downsample)."""
        for res_block, attn_block in zip(self.res_blocks, self.attention_blocks):
            x = res_block(x, time_emb)
            x = attn_block(x)
        
        skip = x  # Save skip connection before downsampling
        x = self.downsample(x)
        
        return x, skip


class UpBlock(nn.Module):
    """Upsampling block for UNet."""
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        skip_channels: int,
        time_emb_dim: int,
        num_res_blocks: int = 2,
        use_attention: bool = False,
        dropout: float = 0.1,
    ):
        super().__init__()
        
        self.upsample = nn.ConvTranspose2d(in_channels, in_channels, kernel_size=2, stride=2)
        
        self.res_blocks = nn.ModuleList()
        self.attention_blocks = nn.ModuleList()
        
        for i in range(num_res_blocks):
            # First block takes concatenated input + skip
            in_ch = in_channels + skip_channels if i == 0 else out_channels
            self.res_blocks.append(
                ResBlock(in_ch, out_channels, time_emb_dim, dropout)
            )
            if use_attention:
                self.attention_blocks.append(AttentionBlock2D(out_channels))
            else:
                self.attention_blocks.append(nn.Identity())
    
    def forward(
        self,
        x: torch.Tensor,
        skip: torch.Tensor,
        time_emb: torch.Tensor,
    ) -> torch.Tensor:
        x = self.upsample(x)
        
        # Resize if needed
        if x.shape[2:] != skip.shape[2:]:
            x = F.interpolate(x, size=skip.shape[2:], mode="bilinear", align_corners=False)
        
        x = torch.cat([x, skip], dim=1)
        
        for res_block, attn_block in zip(self.res_blocks, self.attention_blocks):
            x = res_block(x, time_emb)
            x = attn_block(x)
        
        return x


class ConditionalUNet(nn.Module):
    """
    Conditional UNet for diffusion-based mask refinement.
    
    This UNet is conditioned on:
    - Original image
    - Coarse mask
    - Latent vector z
    - Timestep t
    
    Args:
        in_channels: Input channels (mask channels).
        out_channels: Output channels.
        condition_channels: Channels for image + coarse mask conditions.
        latent_dim: Dimension of latent vector z.
        base_channels: Base number of channels.
        channel_multipliers: Channel multiplier for each resolution level.
        num_res_blocks: Number of residual blocks per level.
        attention_resolutions: Resolutions at which to use attention.
        dropout: Dropout probability.
    """
    
    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        condition_channels: int = 2,  # image + coarse mask
        latent_dim: int = 128,
        base_channels: int = 64,
        channel_multipliers: List[int] = [1, 2, 4, 8],
        num_res_blocks: int = 2,
        attention_resolutions: List[int] = [16, 8],
        dropout: float = 0.1,
    ):
        super().__init__()
        
        self.in_channels = in_channels
        self.out_channels = out_channels
        
        # Time embedding
        time_emb_dim = base_channels * 4
        self.time_mlp = nn.Sequential(
            SinusoidalPositionEmbeddings(base_channels),
            nn.Linear(base_channels, time_emb_dim),
            nn.SiLU(),
            nn.Linear(time_emb_dim, time_emb_dim),
        )
        
        # Latent embedding
        self.latent_mlp = nn.Sequential(
            nn.Linear(latent_dim, time_emb_dim),
            nn.SiLU(),
            nn.Linear(time_emb_dim, time_emb_dim),
        )
        
        # Input convolution (noisy mask + conditions)
        total_in_channels = in_channels + condition_channels
        self.input_conv = nn.Conv2d(total_in_channels, base_channels, kernel_size=3, padding=1)
        
        # Compute channels for each level
        channels = [base_channels * m for m in channel_multipliers]
        
        # Determine where to use attention
        current_res = 256  # Assuming 256x256 input
        
        # Downsampling blocks
        self.down_blocks = nn.ModuleList()
        in_ch = base_channels
        for i, out_ch in enumerate(channels):
            use_attn = current_res in attention_resolutions
            self.down_blocks.append(
                DownBlock(
                    in_ch, out_ch, time_emb_dim,
                    num_res_blocks, use_attn, dropout
                )
            )
            in_ch = out_ch
            current_res //= 2
        
        # Middle block
        self.middle_block = nn.Sequential(
            ResBlock(channels[-1], channels[-1], time_emb_dim, dropout),
            AttentionBlock2D(channels[-1]),
            ResBlock(channels[-1], channels[-1], time_emb_dim, dropout),
        )
        
        # Upsampling blocks - mirror the downsampling
        # channels = [64, 128, 256, 512]
        # reversed = [512, 256, 128, 64]
        # We go from 512 -> 256 -> 128 -> 64 (need 4 upsamples to match 4 downsamples)
        self.up_blocks = nn.ModuleList()
        reversed_channels = list(reversed(channels))
        for i in range(len(reversed_channels) - 1):
            in_ch = reversed_channels[i]  # Current channel (from previous layer or middle)
            out_ch = reversed_channels[i + 1]  # Target output channel
            skip_ch = in_ch  # Skip connection has same channels as input
            current_res *= 2
            use_attn = current_res in attention_resolutions
            self.up_blocks.append(
                UpBlock(
                    in_ch, out_ch, skip_ch, time_emb_dim,
                    num_res_blocks, use_attn, dropout
                )
            )
        
        # Final upsample to match input resolution
        self.final_upsample = nn.Sequential(
            nn.ConvTranspose2d(channels[0], channels[0], kernel_size=2, stride=2),
            nn.GroupNorm(32, channels[0]),
            nn.SiLU(),
        )
        
        # Output convolution
        self.output_conv = nn.Sequential(
            nn.GroupNorm(32, channels[0]),
            nn.SiLU(),
            nn.Conv2d(channels[0], out_channels, kernel_size=3, padding=1),
        )
    
    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        image: torch.Tensor,
        coarse_mask: torch.Tensor,
        z: torch.Tensor,
    ) -> torch.Tensor:
        """
        Forward pass of conditional UNet.
        
        Args:
            x: Noisy mask at timestep t, shape (B, C, H, W).
            t: Timesteps, shape (B,).
            image: Original image, shape (B, 1, H, W).
            coarse_mask: Coarse segmentation mask, shape (B, 1, H, W).
            z: Latent vector, shape (B, latent_dim).
            
        Returns:
            Predicted noise or denoised output.
        """
        # Time embedding
        t_emb = self.time_mlp(t.float())
        
        # Latent embedding (add to time embedding)
        z_emb = self.latent_mlp(z)
        cond_emb = t_emb + z_emb
        
        # Concatenate input with conditions
        x = torch.cat([x, image, coarse_mask], dim=1)
        
        # Input conv
        x = self.input_conv(x)
        
        # Downsampling
        skip_connections = []
        for down_block in self.down_blocks:
            x, skip = down_block(x, cond_emb)
            skip_connections.append(skip)
        
        # Middle
        x = self.middle_block[0](x, cond_emb)
        x = self.middle_block[1](x)
        x = self.middle_block[2](x, cond_emb)
        
        # Upsampling (reverse order of skips)
        for up_block in self.up_blocks:
            skip = skip_connections.pop()
            x = up_block(x, skip, cond_emb)
        
        # Final upsample to match input resolution
        x = self.final_upsample(x)
        
        # Output
        return self.output_conv(x)


# =============================================================================
# DDPM and DDIM Samplers
# =============================================================================

class DDPMSampler:
    """
    DDPM sampling (standard diffusion sampling).
    
    Args:
        scheduler: NoiseScheduler instance.
    """
    
    def __init__(self, scheduler: NoiseScheduler):
        self.scheduler = scheduler
    
    @torch.no_grad()
    def sample(
        self,
        model: ConditionalUNet,
        shape: Tuple[int, ...],
        image: torch.Tensor,
        coarse_mask: torch.Tensor,
        z: torch.Tensor,
        device: torch.device,
    ) -> torch.Tensor:
        """
        Sample from the diffusion model using DDPM.
        
        Args:
            model: Conditional UNet model.
            shape: Shape of output (B, C, H, W).
            image: Conditioning image.
            coarse_mask: Conditioning coarse mask.
            z: Conditioning latent vector.
            device: Device to run on.
            
        Returns:
            Sampled refined mask.
        """
        # Start from pure noise
        x = torch.randn(shape, device=device)
        
        # Iterate from T to 0
        for t in reversed(range(self.scheduler.num_train_timesteps)):
            t_batch = torch.full((shape[0],), t, device=device, dtype=torch.long)
            
            # Predict noise
            noise_pred = model(x, t_batch, image, coarse_mask, z)
            
            # Get scheduler values
            alpha = self.scheduler.alphas.to(device)[t]
            alpha_cumprod = self.scheduler.alphas_cumprod.to(device)[t]
            alpha_cumprod_prev = self.scheduler.alphas_cumprod_prev.to(device)[t]
            beta = self.scheduler.betas.to(device)[t]
            
            # Compute predicted x_0
            x_0_pred = (x - torch.sqrt(1 - alpha_cumprod) * noise_pred) / torch.sqrt(alpha_cumprod)
            x_0_pred = torch.clamp(x_0_pred, -1, 1)
            
            # Compute posterior mean
            posterior_mean = (
                torch.sqrt(alpha_cumprod_prev) * beta / (1 - alpha_cumprod) * x_0_pred
                + torch.sqrt(alpha) * (1 - alpha_cumprod_prev) / (1 - alpha_cumprod) * x
            )
            
            # Add noise (except at t=0)
            if t > 0:
                noise = torch.randn_like(x)
                posterior_variance = beta * (1 - alpha_cumprod_prev) / (1 - alpha_cumprod)
                x = posterior_mean + torch.sqrt(posterior_variance) * noise
            else:
                x = posterior_mean
        
        return x


class DDIMSampler:
    """
    DDIM sampling (faster deterministic sampling).
    
    Args:
        scheduler: NoiseScheduler instance.
        num_inference_steps: Number of denoising steps (can be < training steps).
        eta: Stochasticity parameter (0 = deterministic).
    """
    
    def __init__(
        self,
        scheduler: NoiseScheduler,
        num_inference_steps: int = 50,
        eta: float = 0.0,
    ):
        self.scheduler = scheduler
        self.num_inference_steps = num_inference_steps
        self.eta = eta
        
        # Compute timestep schedule
        step_ratio = scheduler.num_train_timesteps // num_inference_steps
        self.timesteps = torch.arange(0, num_inference_steps) * step_ratio
        self.timesteps = torch.flip(self.timesteps, [0])
    
    @torch.no_grad()
    def sample(
        self,
        model: ConditionalUNet,
        shape: Tuple[int, ...],
        image: torch.Tensor,
        coarse_mask: torch.Tensor,
        z: torch.Tensor,
        device: torch.device,
    ) -> torch.Tensor:
        """
        Sample from the diffusion model using DDIM.
        
        Args:
            model: Conditional UNet model.
            shape: Shape of output (B, C, H, W).
            image: Conditioning image.
            coarse_mask: Conditioning coarse mask.
            z: Conditioning latent vector.
            device: Device to run on.
            
        Returns:
            Sampled refined mask.
        """
        # Start from pure noise
        x = torch.randn(shape, device=device)
        
        timesteps = self.timesteps.to(device)
        
        for i, t in enumerate(timesteps):
            t_batch = torch.full((shape[0],), t.item(), device=device, dtype=torch.long)
            
            # Predict noise
            noise_pred = model(x, t_batch, image, coarse_mask, z)
            
            # Get alpha values
            alpha_cumprod = self.scheduler.alphas_cumprod.to(device)[t.long()]
            
            if i + 1 < len(timesteps):
                alpha_cumprod_prev = self.scheduler.alphas_cumprod.to(device)[timesteps[i + 1].long()]
            else:
                alpha_cumprod_prev = torch.tensor(1.0, device=device)
            
            # Predict x_0
            x_0_pred = (x - torch.sqrt(1 - alpha_cumprod) * noise_pred) / torch.sqrt(alpha_cumprod)
            x_0_pred = torch.clamp(x_0_pred, -1, 1)
            
            # Compute sigma
            sigma = self.eta * torch.sqrt(
                (1 - alpha_cumprod_prev) / (1 - alpha_cumprod)
                * (1 - alpha_cumprod / alpha_cumprod_prev)
            )
            
            # Direction pointing to x_t
            dir_xt = torch.sqrt(1 - alpha_cumprod_prev - sigma ** 2) * noise_pred
            
            # DDIM update
            x = torch.sqrt(alpha_cumprod_prev) * x_0_pred + dir_xt
            
            if sigma > 0:
                x = x + sigma * torch.randn_like(x)
        
        return x


# =============================================================================
# Diffusion Refiner Module
# =============================================================================

class DiffusionRefiner(nn.Module):
    """
    Complete diffusion-based refinement module.
    
    Combines the conditional UNet, noise scheduler, and sampling methods
    for training and inference.
    
    Args:
        config: Configuration dictionary.
    """
    
    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        latent_dim: int = 128,
        base_channels: int = 64,
        channel_multipliers: List[int] = [1, 2, 4, 8],
        num_res_blocks: int = 2,
        attention_resolutions: List[int] = [16, 8],
        dropout: float = 0.1,
        num_train_timesteps: int = 1000,
        num_inference_timesteps: int = 50,
        beta_start: float = 0.0001,
        beta_end: float = 0.02,
        beta_schedule: str = "linear",
    ):
        super().__init__()
        
        # Noise scheduler
        self.scheduler = NoiseScheduler(
            num_train_timesteps=num_train_timesteps,
            beta_start=beta_start,
            beta_end=beta_end,
            beta_schedule=beta_schedule,
        )
        
        # Conditional UNet
        self.unet = ConditionalUNet(
            in_channels=in_channels,
            out_channels=out_channels,
            condition_channels=2,  # image + coarse mask
            latent_dim=latent_dim,
            base_channels=base_channels,
            channel_multipliers=channel_multipliers,
            num_res_blocks=num_res_blocks,
            attention_resolutions=attention_resolutions,
            dropout=dropout,
        )
        
        # Samplers
        self.ddpm_sampler = DDPMSampler(self.scheduler)
        self.ddim_sampler = DDIMSampler(
            self.scheduler,
            num_inference_steps=num_inference_timesteps,
        )
        
        self.num_train_timesteps = num_train_timesteps
        self.num_inference_timesteps = num_inference_timesteps
    
    def forward(
        self,
        gt_mask: torch.Tensor,
        image: torch.Tensor,
        coarse_mask: torch.Tensor,
        z: torch.Tensor,
        timesteps: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Training forward pass.
        
        Args:
            gt_mask: Ground truth refined mask, shape (B, 1, H, W).
            image: Original image, shape (B, 1, H, W).
            coarse_mask: Coarse segmentation mask, shape (B, 1, H, W).
            z: Latent vector, shape (B, latent_dim).
            timesteps: Optional timesteps (will be sampled if not provided).
            
        Returns:
            Tuple of (predicted_noise, actual_noise) for loss computation.
        """
        batch_size = gt_mask.shape[0]
        device = gt_mask.device
        
        # Sample timesteps if not provided
        if timesteps is None:
            timesteps = torch.randint(
                0, self.num_train_timesteps, (batch_size,), device=device
            )
        
        # Sample noise
        noise = torch.randn_like(gt_mask)
        
        # Add noise to ground truth
        noisy_mask = self.scheduler.add_noise(gt_mask, noise, timesteps)

        # Predict noise
        noise_pred = self.unet(noisy_mask, timesteps, image, coarse_mask, z)

        # Predict x0 (denoised mask) from predicted noise
        x0_pred = self.scheduler.predict_x0_from_noise(noisy_mask, noise_pred, timesteps)

        return noise_pred, noise, x0_pred
    
    @torch.no_grad()
    def sample(
        self,
        image: torch.Tensor,
        coarse_mask: torch.Tensor,
        z: torch.Tensor,
        method: str = "ddim",
    ) -> torch.Tensor:
        """
        Generate refined mask from conditions.
        
        Args:
            image: Original image, shape (B, 1, H, W).
            coarse_mask: Coarse segmentation mask, shape (B, 1, H, W).
            z: Latent vector, shape (B, latent_dim).
            method: Sampling method ('ddpm' or 'ddim').
            
        Returns:
            Refined segmentation mask.
        """
        shape = coarse_mask.shape
        device = coarse_mask.device
        
        if method == "ddpm":
            refined = self.ddpm_sampler.sample(
                self.unet, shape, image, coarse_mask, z, device
            )
        elif method == "ddim":
            refined = self.ddim_sampler.sample(
                self.unet, shape, image, coarse_mask, z, device
            )
        else:
            raise ValueError(f"Unknown sampling method: {method}")
        
        # Convert from noise space to probability space
        refined = torch.sigmoid(refined)
        
        return refined
    
    @classmethod
    def from_config(cls, config: Dict) -> "DiffusionRefiner":
        """Create module from configuration."""
        diffusion_config = config.get("model", {}).get("diffusion", {})
        latent_config = config.get("model", {}).get("latent_encoder", {})
        
        return cls(
            in_channels=1,
            out_channels=1,
            latent_dim=latent_config.get("latent_dim", 128),
            base_channels=diffusion_config.get("unet_channels", 64),
            channel_multipliers=diffusion_config.get("channel_multipliers", [1, 2, 4, 8]),
            num_res_blocks=diffusion_config.get("num_res_blocks", 2),
            attention_resolutions=diffusion_config.get("attention_resolutions", [16, 8]),
            dropout=diffusion_config.get("dropout", 0.1),
            num_train_timesteps=diffusion_config.get("num_train_timesteps", 1000),
            num_inference_timesteps=diffusion_config.get("num_inference_timesteps", 50),
            beta_start=diffusion_config.get("beta_start", 0.0001),
            beta_end=diffusion_config.get("beta_end", 0.02),
            beta_schedule=diffusion_config.get("beta_schedule", "linear"),
        )


if __name__ == "__main__":
    # Test diffusion refiner
    refiner = DiffusionRefiner(
        latent_dim=128,
        base_channels=32,  # Smaller for testing
        channel_multipliers=[1, 2, 4],
        num_train_timesteps=100,
        num_inference_timesteps=10,
    )
    
    # Test inputs
    batch_size = 2
    gt_mask = torch.randn(batch_size, 1, 64, 64)  # Smaller for testing
    image = torch.randn(batch_size, 1, 64, 64)
    coarse_mask = torch.randn(batch_size, 1, 64, 64)
    z = torch.randn(batch_size, 128)
    
    # Training forward
    noise_pred, noise = refiner(gt_mask, image, coarse_mask, z)
    print(f"Noise prediction shape: {noise_pred.shape}")
    print(f"Noise shape: {noise.shape}")
    
    # Sampling
    refined = refiner.sample(image, coarse_mask, z, method="ddim")
    print(f"Refined mask shape: {refined.shape}")
