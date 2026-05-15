"""
Helper script to run refiner-only training.

This script constructs the usual Trainer but then freezes the backbone
and replaces the optimizer with one that only updates the diffusion
refiner (and optionally the latent encoder). It does not rely on a
Trainer.train_refiner() helper so it works even if training/train.py
was reverted.

Usage:
  python scripts/train_refiner.py --config configs/high_dice.yaml --resume /path/to/best_model.pt --checkpoint-dir /scratch/.../checkpoints_refiner
"""

import argparse
import os
import sys
import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import OneCycleLR

# Ensure project root is on PYTHONPATH so top-level packages (configs, data, models)
# can be imported when this script is run from outside the project directory.
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from configs import load_config
from data import get_contrastive_dataloaders
from models import LASegmentationModel
from training.train import Trainer
from pathlib import Path
import subprocess


def main():
    parser = argparse.ArgumentParser(description="Train diffusion refiner only")
    parser.add_argument("--config", type=str, default="configs/high_dice.yaml", help="Path to config file")
    parser.add_argument("--resume", type=str, default=None, help="Path to backbone checkpoint to initialize from")
    parser.add_argument("--device", type=str, default=None, help="Device to run on, e.g. cuda:0 or cpu")
    parser.add_argument("--checkpoint-dir", type=str, default=None, help="Where to save refiner checkpoints (overrides config)")
    parser.add_argument("--no-early-stopping", action="store_true", help="Disable early stopping during refiner training")
    parser.add_argument("--dataset-root", type=str, default=None, help="Path to dataset root for evaluation")

    args = parser.parse_args()

    # Load config
    config = load_config(args.config)

    # Prepare data loaders
    train_loader, val_loader, _ = get_contrastive_dataloaders(config)

    # Create model
    model = LASegmentationModel.from_config(config)

    # Device selection
    if args.device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    # Create Trainer
    trainer = Trainer(
        model=model,
        config=config,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
    )

    # Optionally override checkpoint dir
    if args.checkpoint_dir is not None:
        trainer.training_config.checkpoint_dir = args.checkpoint_dir
        Path = trainer.__class__.__module__  # no-op to satisfy flake if needed

    # Load backbone weights if provided
    if args.resume is not None:
        ckpt = torch.load(args.resume, map_location=device)
        if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
            trainer.model.load_state_dict(ckpt["model_state_dict"])
            print(f"Loaded model_state_dict from {args.resume}")
        elif isinstance(ckpt, dict) and all(isinstance(v, torch.Tensor) for v in ckpt.values()):
            trainer.model.load_state_dict(ckpt)
            print(f"Loaded state_dict from {args.resume}")
        else:
            print(f"Warning: resume file {args.resume} did not appear to contain a model_state_dict")

    # Optionally disable early stopping before training
    if args.no_early_stopping:
        trainer.early_stopping = None

    # Freeze backbone and optionally latent encoder per config
    trainer.model.freeze_backbone()
    freeze_latent = config.get("training", {}).get("refiner", {}).get("freeze_latent", True)
    train_latent = config.get("training", {}).get("refiner", {}).get("train_latent", False)
    if freeze_latent and not train_latent:
        for p in trainer.model.latent_encoder.parameters():
            p.requires_grad = False

    # Build refiner-only optimizer
    params = list(trainer.model.diffusion_refiner.parameters())
    if train_latent:
        params += list(trainer.model.latent_encoder.parameters())

    refiner_lr = config.get("training", {}).get("refiner", {}).get("lr", trainer.training_config.lr)
    weight_decay = trainer.training_config.weight_decay
    # Safety checks and diagnostics: ensure backbone is frozen and optimizer only contains refiner params
    def _count_params(module):
        total = 0
        trainable = 0
        for p in module.parameters():
            total += p.numel()
            if p.requires_grad:
                trainable += p.numel()
        return total, trainable

    total_params, total_trainable = _count_params(trainer.model)
    backbone_total, backbone_trainable = _count_params(trainer.model.backbone)
    refiner_total, refiner_trainable = _count_params(trainer.model.diffusion_refiner)
    latent_total, latent_trainable = _count_params(trainer.model.latent_encoder)

    print(f"Model params total: {total_params:,}, currently trainable: {total_trainable:,}")
    print(f"Backbone params total: {backbone_total:,}, trainable: {backbone_trainable:,}")
    print(f"Refiner params total: {refiner_total:,}, trainable: {refiner_trainable:,}")
    print(f"Latent encoder params total: {latent_total:,}, trainable: {latent_trainable:,}")

    if backbone_trainable > 0:
        print("Warning: backbone has trainable parameters; forcing freeze to ensure refiner-only training.")
        for p in trainer.model.backbone.parameters():
            p.requires_grad = False

    # Recompute totals after possible forcing
    total_params, total_trainable = _count_params(trainer.model)
    print(f"After freeze: trainable params: {total_trainable:,}")

    refiner_optim = AdamW([{"params": params, "lr": refiner_lr, "weight_decay": weight_decay}])

    # Replace trainer optimizer and scheduler
    trainer.optimizer = refiner_optim
    trainer.training_config.lr = refiner_lr
    trainer.scheduler = trainer._create_scheduler()

    # Mixed precision scaler is already set on trainer

    # Training loop (reuse Trainer.train_epoch/validate for consistency)
    print(f"Starting refiner-only training on device={device}")
    for epoch in range(trainer.training_config.epochs):
        trainer.epoch = epoch
        train_metrics = trainer.train_epoch()
        val_metrics = trainer.validate()

        trainer.logger.log({f"epoch/train_{k}": v for k, v in train_metrics.items()}, step=epoch)
        trainer.logger.log({f"epoch/val_{k}": v for k, v in val_metrics.items()}, step=epoch)

        print(
            f"Epoch {epoch + 1}/{trainer.training_config.epochs} - "
            f"Train Loss: {train_metrics['loss']:.4f} - "
            f"Val Loss: {val_metrics['loss']:.4f} - "
            f"Val Dice: {val_metrics.get('dice', 0):.4f}"
        )

        # Save checkpoint per trainer.save_checkpoint behavior
        if (epoch + 1) % trainer.training_config.save_every == 0:
            trainer.save_checkpoint(f"refiner_checkpoint_epoch_{epoch + 1}.pt")

        if trainer.training_config.save_best and val_metrics.get('dice', 0) > trainer.best_metric:
            trainer.best_metric = val_metrics.get('dice', 0)
            trainer.save_checkpoint("refiner_best_model.pt", is_best=True)

        # Early stopping
        if trainer.early_stopping is not None and trainer.early_stopping(val_metrics.get('dice', 0)):
            print(f"Early stopping at epoch {epoch + 1}")
            break

    # Final save and finish
    trainer.save_checkpoint("refiner_final_model.pt")
    trainer.logger.finish()
    print(f"Refiner training complete. Best val dice: {trainer.best_metric:.4f}")

    # After training, run evaluation using the best refiner checkpoint when dataset root provided
    if args.dataset_root is not None and args.dataset_root != "":
        # Find best checkpoint saved by trainer
        ckpt_dir = trainer.training_config.checkpoint_dir
        candidates = []
        for name in ("refiner_best_model.pt", "best_model.pt"):
            p = Path(ckpt_dir) / name
            if p.exists():
                candidates.append(str(p))
        if not candidates:
            # fallback to latest .pt
            pts = sorted(Path(ckpt_dir).glob("*.pt"), key=lambda p: p.stat().st_mtime, reverse=True)
            if pts:
                candidates.append(str(pts[0]))

        if not candidates:
            print("No refiner checkpoint found for evaluation.")
            return

        best_ckpt = candidates[0]
        print(f"Running evaluation with checkpoint: {best_ckpt}")

        eval_out = Path(trainer.training_config.checkpoint_dir).parent / "eval_refiner"
        eval_out.mkdir(parents=True, exist_ok=True)

        cmd = [
            sys.executable, "-m", "evaluation.test",
            "--checkpoint", best_ckpt,
            "--config", args.config,
            "--dataset-root", args.dataset_root,
            "--tta",
            "--output-dir", str(eval_out),
        ]
        # Ensure diffusion is enabled for evaluation
        print("Running:", " ".join(cmd))
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
