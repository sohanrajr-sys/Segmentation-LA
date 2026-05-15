"""
Training Script for Left Atrium Segmentation.

This module provides a complete training pipeline with:
- Mixed precision training (AMP)
- AdamW optimizer with cosine LR scheduler
- Gradient clipping
- Checkpointing
- Early stopping
- Logging (TensorBoard/WandB)
"""

import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts, OneCycleLR
from torch.utils.data import DataLoader
from tqdm import tqdm

try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False

try:
    from torch.utils.tensorboard import SummaryWriter
    TENSORBOARD_AVAILABLE = True
except ImportError:
    TENSORBOARD_AVAILABLE = False

from configs import load_config, ConfigDict
from data import get_contrastive_dataloaders
from models import LASegmentationModel
from training.losses import CombinedLoss
from utils.metrics import compute_metrics


@dataclass
class TrainingConfig:
    """Training configuration dataclass."""
    
    # Basic settings
    epochs: int = 100
    batch_size: int = 8
    num_workers: int = 4
    seed: int = 42
    
    # Optimizer
    lr: float = 1e-4
    weight_decay: float = 0.01
    
    # Scheduler
    warmup_epochs: int = 5
    min_lr: float = 1e-6
    
    # Mixed precision
    use_amp: bool = True
    
    # Gradient clipping
    clip_grad: bool = True
    max_grad_norm: float = 1.0
    
    # Checkpointing
    save_every: int = 5
    save_best: bool = True
    
    # Early stopping
    early_stopping: bool = True
    patience: int = 15
    min_delta: float = 0.001
    
    # Logging
    log_every: int = 10
    log_backend: str = "wandb"  # "wandb" or "tensorboard"
    
    # Paths
    output_dir: str = "./outputs"
    checkpoint_dir: str = "./checkpoints"
    log_dir: str = "./logs"
    
    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> "TrainingConfig":
        """Create from configuration dictionary."""
        training = config.get("training", {})
        experiment = config.get("experiment", {})
        
        return cls(
            epochs=training.get("epochs", 100),
            batch_size=training.get("batch_size", 8),
            num_workers=training.get("num_workers", 4),
            seed=experiment.get("seed", 42),
            lr=training.get("optimizer", {}).get("lr", 1e-4),
            weight_decay=training.get("optimizer", {}).get("weight_decay", 0.01),
            warmup_epochs=training.get("scheduler", {}).get("warmup_epochs", 5),
            min_lr=training.get("scheduler", {}).get("min_lr", 1e-6),
            use_amp=training.get("amp", {}).get("enabled", True),
            clip_grad=training.get("gradient_clipping", {}).get("enabled", True),
            max_grad_norm=training.get("gradient_clipping", {}).get("max_norm", 1.0),
            save_every=training.get("checkpoint", {}).get("save_every", 5),
            save_best=training.get("checkpoint", {}).get("save_best", True),
            early_stopping=training.get("early_stopping", {}).get("enabled", True),
            patience=training.get("early_stopping", {}).get("patience", 15),
            min_delta=training.get("early_stopping", {}).get("min_delta", 0.001),
            log_every=training.get("logging", {}).get("log_every", 10),
            log_backend=training.get("logging", {}).get("backend", "wandb"),
            output_dir=experiment.get("output_dir", "./outputs"),
            checkpoint_dir=experiment.get("checkpoint_dir", "./checkpoints"),
            log_dir=experiment.get("log_dir", "./logs"),
        )


class EarlyStopping:
    """Early stopping handler."""
    
    def __init__(
        self,
        patience: int = 15,
        min_delta: float = 0.001,
        mode: str = "max",
    ):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_score = None
        self.should_stop = False
    
    def __call__(self, score: float) -> bool:
        """Check if training should stop."""
        if self.best_score is None:
            self.best_score = score
        elif self._is_improvement(score):
            self.best_score = score
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
        
        return self.should_stop
    
    def _is_improvement(self, score: float) -> bool:
        """Check if score is an improvement."""
        if self.mode == "max":
            return score > self.best_score + self.min_delta
        else:
            return score < self.best_score - self.min_delta


class Logger:
    """Unified logging interface for WandB and TensorBoard."""
    
    def __init__(
        self,
        backend: str = "wandb",
        project: str = "la-segmentation",
        name: str = None,
        config: Dict = None,
        log_dir: str = "./logs",
    ):
        self.backend = backend
        self.step = 0
        
        if backend == "wandb" and WANDB_AVAILABLE:
            # Initialize wandb non-interactively when no API key is present.
            # Many clusters do not allow interactive login; default to anonymous
            # offline mode to avoid prompts. If the user has a WANDB_API_KEY set
            # in the environment, a normal online run will be used instead.
            init_kwargs = {"project": project, "name": name, "config": config}
            if os.environ.get("WANDB_API_KEY") is None and os.environ.get("WANDB_APIKEY") is None:
                # anonymous 'allow' avoids requiring login; 'offline' prevents network sync
                init_kwargs["anonymous"] = "allow"
                init_kwargs["mode"] = "offline"
            wandb.init(**init_kwargs)
            self.writer = wandb
        elif backend == "tensorboard" and TENSORBOARD_AVAILABLE:
            self.writer = SummaryWriter(log_dir=log_dir)
        else:
            self.writer = None
            print(f"Warning: {backend} not available, logging disabled")
    
    def log(self, metrics: Dict[str, float], step: Optional[int] = None):
        """Log metrics."""
        if step is not None:
            self.step = step
        
        if self.writer is None:
            return
        
        if self.backend == "wandb":
            wandb.log(metrics, step=self.step)
        else:
            for key, value in metrics.items():
                self.writer.add_scalar(key, value, self.step)
    
    def log_images(self, images: Dict[str, torch.Tensor], step: Optional[int] = None):
        """Log images."""
        if step is not None:
            self.step = step
        
        if self.writer is None:
            return
        
        if self.backend == "wandb":
            wandb_images = {
                key: wandb.Image(img.cpu().numpy())
                for key, img in images.items()
            }
            wandb.log(wandb_images, step=self.step)
        else:
            for key, img in images.items():
                self.writer.add_image(key, img, self.step)
    
    def finish(self):
        """Finish logging."""
        if self.backend == "wandb" and WANDB_AVAILABLE:
            wandb.finish()
        elif self.backend == "tensorboard" and self.writer is not None:
            self.writer.close()


class Trainer:
    """
    Training manager for Left Atrium Segmentation.
    
    Handles the complete training loop including:
    - Forward/backward passes
    - Optimization
    - Validation
    - Checkpointing
    - Logging
    
    Args:
        model: LASegmentationModel instance.
        config: Full configuration dictionary.
        train_loader: Training DataLoader.
        val_loader: Validation DataLoader.
        device: Device to train on.
    """
    
    def __init__(
        self,
        model: LASegmentationModel,
        config: Dict[str, Any],
        train_loader: DataLoader,
        val_loader: DataLoader,
        device: torch.device = None,
    ):
        self.config = config
        self.training_config = TrainingConfig.from_config(config)
        
        # Device
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.device = device
        
        # Model
        self.model = model.to(device)
        
        # Data loaders
        self.train_loader = train_loader
        self.val_loader = val_loader
        
        # Loss function
        self.loss_fn = CombinedLoss.from_config(config)
        
        # Optimizer
        self.optimizer = self._create_optimizer()
        
        # Scheduler
        self.scheduler = self._create_scheduler()
        
        # Mixed precision scaler
        self.scaler = GradScaler() if self.training_config.use_amp else None
        
        # Early stopping
        if self.training_config.early_stopping:
            self.early_stopping = EarlyStopping(
                patience=self.training_config.patience,
                min_delta=self.training_config.min_delta,
                mode="max",
            )
        else:
            self.early_stopping = None
        
        # Logger
        self.logger = Logger(
            backend=self.training_config.log_backend,
            project=config.get("training", {}).get("logging", {}).get("wandb", {}).get("project", "la-segmentation"),
            name=config.get("experiment", {}).get("name"),
            config=config,
            log_dir=self.training_config.log_dir,
        )
        
        # Create directories
        Path(self.training_config.output_dir).mkdir(parents=True, exist_ok=True)
        Path(self.training_config.checkpoint_dir).mkdir(parents=True, exist_ok=True)
        
        # Training state
        self.epoch = 0
        self.global_step = 0
        self.best_metric = 0.0
    
    def _create_optimizer(self) -> AdamW:
        """Create optimizer with parameter groups."""
        param_groups = self.model.get_optimizer_groups(
            lr=self.training_config.lr,
            weight_decay=self.training_config.weight_decay,
        )
        return AdamW(param_groups)
    
    def _create_scheduler(self):
        """Create learning rate scheduler."""
        total_steps = len(self.train_loader) * self.training_config.epochs
        warmup_steps = len(self.train_loader) * self.training_config.warmup_epochs
        
        return OneCycleLR(
            self.optimizer,
            max_lr=self.training_config.lr,
            total_steps=total_steps,
            pct_start=warmup_steps / total_steps,
            anneal_strategy="cos",
            div_factor=25.0,
            final_div_factor=1e4,
        )
    
    def train_epoch(self) -> Dict[str, float]:
        """Train for one epoch."""
        self.model.train()
        
        epoch_losses = []
        epoch_metrics = {}
        
        pbar = tqdm(
            self.train_loader,
            desc=f"Epoch {self.epoch + 1}/{self.training_config.epochs}",
        )
        
        for batch_idx, batch in enumerate(pbar):
            # Move batch to device
            batch = self._to_device(batch)
            
            # Training step
            loss, loss_dict, metrics = self._train_step(batch)
            
            epoch_losses.append(loss)
            
            # Update progress bar and show refiner/diffusion components when present
            postfix = {
                "loss": f"{loss:.4f}",
                "dice": f"{metrics.get('dice', 0):.4f}",
            }
            # common refiner/diffusion keys to surface in the progress bar
            refiner_keys = [
                "refiner_dice",
                "refiner_bce",
                "a2c_refiner_dice",
                "a4c_refiner_dice",
                "diffusion",
                "a2c_diffusion",
                "a4c_diffusion",
            ]
            for k in refiner_keys:
                if k in loss_dict:
                    try:
                        postfix[k] = f"{loss_dict[k]:.4f}"
                    except Exception:
                        postfix[k] = str(loss_dict[k])

            pbar.set_postfix(postfix)

            # Also print a concise refiner summary at logger intervals to make it
            # easy to grep in logs (won't print every single step).
            if any(k in loss_dict for k in refiner_keys) and (self.global_step % self.training_config.log_every == 0):
                ref_msgs = [f"{k}={loss_dict[k]:.4f}" for k in refiner_keys if k in loss_dict]
                print(f"[Step {self.global_step}] Refiner: {' | '.join(ref_msgs)}")
            
            # Logging
            if self.global_step % self.training_config.log_every == 0:
                self.logger.log(
                    {f"train/{k}": v for k, v in loss_dict.items()},
                    step=self.global_step,
                )
                self.logger.log(
                    {f"train/{k}": v for k, v in metrics.items()},
                    step=self.global_step,
                )
                self.logger.log(
                    {"train/lr": self.optimizer.param_groups[0]["lr"]},
                    step=self.global_step,
                )
            
            self.global_step += 1
        
        return {
            "loss": np.mean(epoch_losses),
        }
    
    def _train_step(
        self,
        batch: Dict[str, torch.Tensor],
    ) -> Tuple[float, Dict[str, float], Dict[str, float]]:
        """Single training step."""
        self.optimizer.zero_grad()
        
        # Determine if contrastive batch
        is_contrastive = "a2c_image" in batch
        
        # Mixed precision forward pass
        with autocast(enabled=self.training_config.use_amp):
            outputs = self.model.training_step(batch, is_contrastive=is_contrastive)
            loss, loss_dict = self.loss_fn(outputs, is_contrastive=is_contrastive)
        
        # Backward pass
        if self.scaler is not None:
            self.scaler.scale(loss).backward()
            
            # Gradient clipping
            if self.training_config.clip_grad:
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.training_config.max_grad_norm,
                )
            
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            loss.backward()
            
            if self.training_config.clip_grad:
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.training_config.max_grad_norm,
                )
            
            self.optimizer.step()
        
        # Update scheduler
        self.scheduler.step()
        
        # Compute metrics
        metrics = self._compute_batch_metrics(outputs, is_contrastive)
        
        return loss.item(), loss_dict, metrics
    
    def _compute_batch_metrics(
        self,
        outputs: Dict[str, torch.Tensor],
        is_contrastive: bool,
    ) -> Dict[str, float]:
        """Compute metrics for a batch."""
        metrics = {}
        
        with torch.no_grad():
            if is_contrastive:
                # A2C metrics
                if outputs.get("a2c_gt_mask") is not None:
                    a2c_pred = torch.sigmoid(outputs["a2c_coarse_logits"])
                    a2c_metrics = compute_metrics(
                        a2c_pred, outputs["a2c_gt_mask"]
                    )
                    metrics.update({f"a2c_{k}": v for k, v in a2c_metrics.items()})
                
                # A4C metrics
                if outputs.get("a4c_gt_mask") is not None:
                    a4c_pred = torch.sigmoid(outputs["a4c_coarse_logits"])
                    a4c_metrics = compute_metrics(
                        a4c_pred, outputs["a4c_gt_mask"]
                    )
                    metrics.update({f"a4c_{k}": v for k, v in a4c_metrics.items()})
                
                # Average
                metrics["dice"] = (
                    metrics.get("a2c_dice", 0) + metrics.get("a4c_dice", 0)
                ) / 2
            else:
                pred = torch.sigmoid(outputs["coarse_logits"])
                metrics = compute_metrics(pred, outputs["gt_mask"])
        
        return metrics
    
    @torch.no_grad()
    def validate(self) -> Dict[str, float]:
        """Run validation."""
        self.model.eval()
        
        all_preds = []
        all_targets = []
        total_loss = 0.0
        
        for batch in tqdm(self.val_loader, desc="Validating"):
            batch = self._to_device(batch)
            is_contrastive = "a2c_image" in batch
            
            outputs = self.model.training_step(batch, is_contrastive=is_contrastive)
            loss, _ = self.loss_fn(outputs, is_contrastive=is_contrastive)
            total_loss += loss.item()

            # Collect predictions. Use diffusion-refined x0_pred when available so
            # validation metrics reflect the refiner output (matches inference).
            if is_contrastive:
                # A2C
                if outputs.get("a2c_x0_pred") is not None:
                    a2c_pred = torch.sigmoid(outputs["a2c_x0_pred"]).cpu()
                else:
                    a2c_pred = torch.sigmoid(outputs["a2c_coarse_logits"]).cpu()

                # A4C
                if outputs.get("a4c_x0_pred") is not None:
                    a4c_pred = torch.sigmoid(outputs["a4c_x0_pred"]).cpu()
                else:
                    a4c_pred = torch.sigmoid(outputs["a4c_coarse_logits"]).cpu()

                all_preds.append(a2c_pred)
                all_preds.append(a4c_pred)

                # Targets
                if outputs.get("a2c_gt_mask") is not None:
                    all_targets.append(outputs["a2c_gt_mask"].cpu())
                if outputs.get("a4c_gt_mask") is not None:
                    all_targets.append(outputs["a4c_gt_mask"].cpu())
            else:
                if outputs.get("x0_pred") is not None:
                    single_pred = torch.sigmoid(outputs["x0_pred"]).cpu()
                else:
                    single_pred = torch.sigmoid(outputs["coarse_logits"]).cpu()

                all_preds.append(single_pred)
                all_targets.append(outputs["gt_mask"].cpu())
        
        # Compute metrics
        all_preds = torch.cat(all_preds, dim=0)
        all_targets = torch.cat(all_targets, dim=0)
        
        metrics = compute_metrics(all_preds, all_targets)
        metrics["loss"] = total_loss / len(self.val_loader)
        
        return metrics
    
    def _to_device(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        """Move batch to device."""
        result = {}
        for key, value in batch.items():
            if isinstance(value, torch.Tensor):
                result[key] = value.to(self.device)
            else:
                result[key] = value
        return result
    
    def save_checkpoint(self, filename: str, is_best: bool = False):
        """Save checkpoint."""
        checkpoint = {
            "epoch": self.epoch,
            "global_step": self.global_step,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "best_metric": self.best_metric,
            "config": self.config,
        }
        
        if self.scaler is not None:
            checkpoint["scaler_state_dict"] = self.scaler.state_dict()
        
        path = Path(self.training_config.checkpoint_dir) / filename
        torch.save(checkpoint, path)
        
        if is_best:
            best_path = Path(self.training_config.checkpoint_dir) / "best_model.pt"
            torch.save(checkpoint, best_path)
    
    def load_checkpoint(self, path: str):
        """Load checkpoint."""
        checkpoint = torch.load(path, map_location=self.device)
        
        self.epoch = checkpoint["epoch"]
        self.global_step = checkpoint["global_step"]
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        self.best_metric = checkpoint["best_metric"]
        
        if self.scaler is not None and "scaler_state_dict" in checkpoint:
            self.scaler.load_state_dict(checkpoint["scaler_state_dict"])
    
    def train(self):
        """Run full training loop."""
        print(f"Training on {self.device}")
        print(f"Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")
        
        for epoch in range(self.training_config.epochs):
            self.epoch = epoch
            
            # Training epoch
            train_metrics = self.train_epoch()
            
            # Validation
            val_metrics = self.validate()
            
            # Log epoch metrics
            self.logger.log(
                {f"epoch/train_{k}": v for k, v in train_metrics.items()},
                step=epoch,
            )
            self.logger.log(
                {f"epoch/val_{k}": v for k, v in val_metrics.items()},
                step=epoch,
            )
            
            print(
                f"Epoch {epoch + 1}/{self.training_config.epochs} - "
                f"Train Loss: {train_metrics['loss']:.4f} - "
                f"Val Loss: {val_metrics['loss']:.4f} - "
                f"Val Dice: {val_metrics.get('dice', 0):.4f}"
            )
            
            # Check for best model
            current_metric = val_metrics.get("dice", 0)
            is_best = current_metric > self.best_metric
            if is_best:
                self.best_metric = current_metric
            
            # Save checkpoint
            if (epoch + 1) % self.training_config.save_every == 0:
                self.save_checkpoint(f"checkpoint_epoch_{epoch + 1}.pt")
            
            if self.training_config.save_best and is_best:
                self.save_checkpoint("best_model.pt", is_best=True)
            
            # Early stopping
            if self.early_stopping is not None:
                if self.early_stopping(current_metric):
                    print(f"Early stopping triggered at epoch {epoch + 1}")
                    break
        
        # Save final checkpoint
        self.save_checkpoint("final_model.pt")
        
        # Finish logging
        self.logger.finish()
        
        print(f"Training complete! Best validation Dice: {self.best_metric:.4f}")


def train(config_path: str, config_overrides: Optional[Dict[str, Any]] = None):
    """
    Main training function.
    
    Args:
        config_path: Path to configuration file.
        config_overrides: Optional dictionary of config overrides.
    """
    # Load config
    config = load_config(config_path)
    
    # Apply config overrides
    if config_overrides:
        for key, value in config_overrides.items():
            # Handle nested keys like "data.root"
            keys = key.split(".")
            cfg = config
            for k in keys[:-1]:
                if k not in cfg:
                    cfg[k] = {}
                cfg = cfg[k]
            cfg[keys[-1]] = value
    
    # Set seed
    seed = config.get("experiment", {}).get("seed", 42)
    torch.manual_seed(seed)
    np.random.seed(seed)
    
    # Create data loaders
    train_loader, val_loader, _ = get_contrastive_dataloaders(config)
    
    # Create model
    model = LASegmentationModel.from_config(config)
    
    # Create trainer
    trainer = Trainer(
        model=model,
        config=config,
        train_loader=train_loader,
        val_loader=val_loader,
    )
    
    # Train
    trainer.train()


def parse_override(value: str) -> Any:
    """Parse a config override value to the appropriate type."""
    # Try to parse as bool
    if value.lower() == "true":
        return True
    if value.lower() == "false":
        return False
    
    # Try to parse as int
    try:
        return int(value)
    except ValueError:
        pass
    
    # Try to parse as float
    try:
        return float(value)
    except ValueError:
        pass
    
    # Return as string
    return value


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Train LA Segmentation Model")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/default.yaml",
        help="Path to configuration file",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Path to checkpoint to resume from",
    )
    
    # Parse known args first, then handle overrides
    args, unknown = parser.parse_known_args()
    
    # Parse config overrides from unknown args (e.g., --data.root ./CAMUS_public)
    config_overrides = {}
    i = 0
    while i < len(unknown):
        arg = unknown[i]
        if arg.startswith("--"):
            key = arg[2:]  # Remove "--"
            if i + 1 < len(unknown) and not unknown[i + 1].startswith("--"):
                value = parse_override(unknown[i + 1])
                i += 2
            else:
                value = True
                i += 1
            config_overrides[key] = value
        else:
            i += 1
    
    if config_overrides:
        print(f"Config overrides: {config_overrides}")
    
    train(args.config, config_overrides)
