"""
Contrastive Learning Module for Left Atrium Segmentation.

This module implements InfoNCE contrastive loss to enforce that:
- A2C and A4C views of the same patient form positive pairs
- Different patients form negative pairs

The contrastive loss encourages the latent encoder to learn view-invariant
representations that capture patient-specific cardiac anatomy.
"""

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class ProjectionHead(nn.Module):
    """
    Projection head for contrastive learning.
    
    Projects latent vectors to a lower-dimensional space where
    contrastive loss is computed.
    
    Args:
        in_dim: Input dimension.
        hidden_dim: Hidden layer dimension.
        out_dim: Output projection dimension.
        use_batch_norm: Whether to use batch normalization.
    """
    
    def __init__(
        self,
        in_dim: int = 128,
        hidden_dim: int = 128,
        out_dim: int = 64,
        use_batch_norm: bool = True,
    ):
        super().__init__()
        
        self.projection = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim) if use_batch_norm else nn.Identity(),
            nn.GELU(),
            nn.Linear(hidden_dim, out_dim),
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Project input vectors.
        
        Args:
            x: Input tensor of shape (B, in_dim).
            
        Returns:
            L2-normalized projection of shape (B, out_dim).
        """
        projection = self.projection(x)
        return F.normalize(projection, p=2, dim=1)


class InfoNCELoss(nn.Module):
    """
    InfoNCE contrastive loss.
    
    Computes the InfoNCE loss for contrastive learning, where positive pairs
    are A2C/A4C views from the same patient and negative pairs are views
    from different patients.
    
    Loss = -log(exp(sim(z_i, z_j)/τ) / Σ_k exp(sim(z_i, z_k)/τ))
    
    Args:
        temperature: Temperature parameter τ for scaling similarities.
    """
    
    def __init__(self, temperature: float = 0.07):
        super().__init__()
        self.temperature = temperature
    
    def forward(
        self,
        z_a2c: torch.Tensor,
        z_a4c: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute InfoNCE loss for A2C/A4C view pairs.
        
        Args:
            z_a2c: Latent vectors for A2C views, shape (B, D).
            z_a4c: Latent vectors for A4C views, shape (B, D).
            
        Returns:
            InfoNCE loss value.
        """
        batch_size = z_a2c.shape[0]
        device = z_a2c.device
        
        # L2 normalize (should already be normalized, but ensure)
        z_a2c = F.normalize(z_a2c, p=2, dim=1)
        z_a4c = F.normalize(z_a4c, p=2, dim=1)
        
        # Concatenate all vectors: [a2c_1, a2c_2, ..., a4c_1, a4c_2, ...]
        z = torch.cat([z_a2c, z_a4c], dim=0)  # (2B, D)
        
        # Compute similarity matrix
        sim_matrix = torch.mm(z, z.T) / self.temperature  # (2B, 2B)
        
        # Create positive pair mask
        # For each a2c_i, positive is a4c_i (at index i + B)
        # For each a4c_i, positive is a2c_i (at index i)
        labels = torch.cat([
            torch.arange(batch_size, 2 * batch_size),
            torch.arange(batch_size),
        ]).to(device)
        
        # Mask out self-similarities
        mask = torch.eye(2 * batch_size, dtype=torch.bool, device=device)
        sim_matrix = sim_matrix.masked_fill(mask, float('-inf'))
        
        # Compute loss using cross entropy
        loss = F.cross_entropy(sim_matrix, labels)
        
        return loss


class ContrastiveLoss(nn.Module):
    """
    Full contrastive loss module with optional hard negative mining.
    
    This module wraps InfoNCE loss with additional features like
    hard negative mining and loss weighting.
    
    Args:
        temperature: Temperature parameter for InfoNCE.
        use_hard_negatives: Whether to use hard negative mining.
        hard_negative_weight: Weight for hard negatives.
    """
    
    def __init__(
        self,
        temperature: float = 0.07,
        use_hard_negatives: bool = True,
        hard_negative_weight: float = 1.0,
    ):
        super().__init__()
        
        self.temperature = temperature
        self.use_hard_negatives = use_hard_negatives
        self.hard_negative_weight = hard_negative_weight
        
        self.info_nce = InfoNCELoss(temperature=temperature)
    
    def forward(
        self,
        z_a2c: torch.Tensor,
        z_a4c: torch.Tensor,
        return_metrics: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Dict[str, float]]]:
        """
        Compute contrastive loss.
        
        Args:
            z_a2c: Latent vectors for A2C views, shape (B, D).
            z_a4c: Latent vectors for A4C views, shape (B, D).
            return_metrics: Whether to return additional metrics.
            
        Returns:
            Loss value and optionally a dict of metrics.
        """
        loss = self.info_nce(z_a2c, z_a4c)
        
        if not return_metrics:
            return loss, None
        
        # Compute additional metrics
        with torch.no_grad():
            # Positive pair similarity
            pos_sim = F.cosine_similarity(z_a2c, z_a4c, dim=1).mean()
            
            # Negative pair similarity (between different patients)
            neg_sims = []
            for i in range(z_a2c.shape[0]):
                for j in range(z_a2c.shape[0]):
                    if i != j:
                        neg_sims.append(F.cosine_similarity(
                            z_a2c[i:i+1], z_a4c[j:j+1], dim=1
                        ))
            neg_sim = torch.cat(neg_sims).mean() if neg_sims else torch.tensor(0.0)
            
            metrics = {
                "pos_similarity": pos_sim.item(),
                "neg_similarity": neg_sim.item(),
                "sim_gap": (pos_sim - neg_sim).item(),
            }
        
        return loss, metrics
    
    @classmethod
    def from_config(cls, config: Dict) -> "ContrastiveLoss":
        """Create loss from configuration."""
        contrastive_config = config.get("model", {}).get("contrastive", {})
        return cls(
            temperature=contrastive_config.get("temperature", 0.07),
            use_hard_negatives=contrastive_config.get("use_hard_negatives", True),
        )


class NTXentLoss(nn.Module):
    """
    Normalized Temperature-scaled Cross Entropy Loss (NT-Xent).
    
    Alternative formulation of contrastive loss used in SimCLR.
    
    Args:
        temperature: Temperature parameter.
        eps: Small constant for numerical stability.
    """
    
    def __init__(self, temperature: float = 0.5, eps: float = 1e-6):
        super().__init__()
        self.temperature = temperature
        self.eps = eps
    
    def forward(
        self,
        z_i: torch.Tensor,
        z_j: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute NT-Xent loss.
        
        Args:
            z_i: First view representations, shape (B, D).
            z_j: Second view representations, shape (B, D).
            
        Returns:
            NT-Xent loss value.
        """
        batch_size = z_i.shape[0]
        device = z_i.device
        
        # L2 normalize
        z_i = F.normalize(z_i, p=2, dim=1)
        z_j = F.normalize(z_j, p=2, dim=1)
        
        # Concatenate
        z = torch.cat([z_i, z_j], dim=0)  # (2B, D)
        
        # Compute similarity matrix
        sim = torch.mm(z, z.T)  # (2B, 2B)
        
        # Scale by temperature
        sim = sim / self.temperature
        
        # Create mask to remove self-similarities
        mask = torch.eye(2 * batch_size, dtype=torch.bool, device=device)
        sim = sim.masked_fill(mask, float('-inf'))
        
        # Positive pair indices
        pos_mask = torch.zeros(2 * batch_size, 2 * batch_size, dtype=torch.bool, device=device)
        for i in range(batch_size):
            pos_mask[i, i + batch_size] = True
            pos_mask[i + batch_size, i] = True
        
        # Extract positive similarities
        pos_sim = sim[pos_mask].view(2 * batch_size, 1)
        
        # Extract negative similarities
        neg_sim = sim.masked_fill(pos_mask, float('-inf'))
        
        # Compute log softmax over negatives + positive
        logits = torch.cat([pos_sim, neg_sim], dim=1)
        labels = torch.zeros(2 * batch_size, dtype=torch.long, device=device)
        
        loss = F.cross_entropy(logits, labels)
        
        return loss


if __name__ == "__main__":
    # Test contrastive loss
    loss_fn = ContrastiveLoss(temperature=0.07)
    
    # Simulated latent vectors
    batch_size = 8
    latent_dim = 64
    
    z_a2c = torch.randn(batch_size, latent_dim)
    z_a4c = torch.randn(batch_size, latent_dim)
    
    # Make positive pairs more similar
    z_a4c = z_a2c + 0.1 * torch.randn_like(z_a2c)
    
    # L2 normalize
    z_a2c = F.normalize(z_a2c, dim=1)
    z_a4c = F.normalize(z_a4c, dim=1)
    
    # Compute loss
    loss, metrics = loss_fn(z_a2c, z_a4c, return_metrics=True)
    
    print(f"Contrastive loss: {loss.item():.4f}")
    print(f"Metrics: {metrics}")
