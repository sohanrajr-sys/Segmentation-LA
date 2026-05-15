#!/usr/bin/env python3
"""
Download ConvNeXt-small pretrained weights.

Tries to use torchvision (preferred) to instantiate the model with
ImageNet weights. If torchvision isn't importable or fails (common on
some cluster login nodes), falls back to timm. Saves the resulting
state_dict to the specified output directory (default: TORCH_HOME/hub/checkpoints
or XDG_CACHE_HOME/torch/hub/checkpoints or ~/.cache/torch/hub/checkpoints).

Run on a login node with network access and your venv activated.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import torch


def get_default_out_dir() -> Path:
    # Respect TORCH_HOME if set (your job scripts set this on the cluster)
    torch_home = os.environ.get("TORCH_HOME")
    if torch_home:
        return Path(torch_home) / "hub" / "checkpoints"
    xdg = os.environ.get("XDG_CACHE_HOME")
    if xdg:
        return Path(xdg) / "torch" / "hub" / "checkpoints"
    return Path.home() / ".cache" / "torch" / "hub" / "checkpoints"


def save_state_dict(state_dict: dict, out_path: Path, force: bool = False) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists() and not force:
        print(f"File already exists: {out_path}\nUse --force to overwrite.")
        return
    torch.save(state_dict, out_path)
    print(f"Saved state_dict to: {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=str, default=None,
                        help="Directory to save the weights. Defaults to TORCH_HOME/hub/checkpoints or ~/.cache/torch/hub/checkpoints.")
    parser.add_argument("--name", type=str, default=None, help="Output filename (optional).")
    parser.add_argument("--force", action="store_true", help="Overwrite existing file.")
    args = parser.parse_args()

    out_dir = Path(args.out_dir) if args.out_dir else get_default_out_dir()
    out_dir = out_dir.expanduser().resolve()

    # Try torchvision first (keeps naming consistent with torchvision weights)
    state = None
    filename = args.name
    try:
        from torchvision.models import convnext_small, ConvNeXt_Small_Weights

        print("Using torchvision to instantiate convnext_small (may download weights).")
        weights = ConvNeXt_Small_Weights.IMAGENET1K_V1
        model = convnext_small(weights=weights)
        state = model.state_dict()
        if filename is None:
            filename = "convnext_small_torchvision_imagenet1k_v1.pth"
    except Exception as exc_torchvision:
        print("torchvision path failed:", exc_torchvision)
        print("Falling back to timm if available.")
        try:
            import timm

            model = timm.create_model("convnext_small", pretrained=True)
            state = model.state_dict()
            if filename is None:
                filename = "convnext_small_timm_pretrained.pth"
        except Exception as exc_timm:
            print("timm fallback failed:", exc_timm)
            print("Could not obtain pretrained convnext_small weights. Ensure either torchvision or timm is installed and you have network access from the node.")
            sys.exit(2)

    out_path = out_dir / filename
    save_state_dict(state, out_path, force=args.force)


if __name__ == "__main__":
    main()
