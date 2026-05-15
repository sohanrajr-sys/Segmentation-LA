"""
Diagnostic script to debug the train/test discrepancy.
"""

import sys
import torch
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from configs import load_config
from data.dataset import CAMUSDataset, get_patient_split
from data.augmentations import get_train_transforms, get_val_transforms
from models.convnext_unet import ConvNeXtUNet


def diagnose(checkpoint_path: str, config_path: str = "configs/default.yaml", data_root: str = "./CAMUS_public"):
    """Run diagnostics."""
    
    print("="*60)
    print("DIAGNOSTIC REPORT")
    print("="*60)
    
    # Load config
    config = load_config(config_path)
    
    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nDevice: {device}")
    
    # Load model
    model_config = config.get("model", {}).get("convnext_unet", {})
    model = ConvNeXtUNet(
        encoder_name=model_config.get("encoder_name", "convnext_small"),
        pretrained=False,
        in_channels=model_config.get("in_channels", 1),
        out_channels=model_config.get("out_channels", 1),
        decoder_channels=model_config.get("decoder_channels", [256, 128, 64, 32]),
        use_attention=model_config.get("use_attention", True),
        dropout=model_config.get("dropout", 0.1),
    )
    
    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device)
    print(f"\nCheckpoint keys: {list(checkpoint.keys())}")
    
    if "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    elif "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
    else:
        state_dict = checkpoint
    
    # Check state dict keys
    print(f"\nState dict keys (first 5): {list(state_dict.keys())[:5]}")
    
    # Check if this is a LASegmentationModel checkpoint (keys start with 'backbone.')
    if any(k.startswith("backbone.") for k in state_dict.keys()):
        print("\nDetected LASegmentationModel checkpoint, extracting backbone weights...")
        backbone_state_dict = {}
        for k, v in state_dict.items():
            if k.startswith("backbone."):
                new_key = k.replace("backbone.", "")
                backbone_state_dict[new_key] = v
        state_dict = backbone_state_dict
        print(f"Extracted {len(state_dict)} backbone weights")
        print(f"New keys (first 5): {list(state_dict.keys())[:5]}")
    
    # Remove prefix if needed
    if any(k.startswith("model.") for k in state_dict.keys()):
        print("Removing 'model.' prefix from state dict keys")
        state_dict = {k.replace("model.", ""): v for k, v in state_dict.items()}
    
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    print(f"\nLoading results:")
    print(f"  Missing keys: {len(missing)}")
    print(f"  Unexpected keys: {len(unexpected)}")
    if missing:
        print(f"  First 3 missing: {missing[:3]}")
    
    model = model.to(device)
    model.eval()
    
    # Get patient splits
    dataset_config = config.get("dataset", {})
    image_config = config.get("image", {})
    
    splits = get_patient_split(
        data_root,
        train_ratio=dataset_config.get("train_split", 0.8),
        val_ratio=dataset_config.get("val_split", 0.1),
        test_ratio=dataset_config.get("test_split", 0.1),
        seed=config.get("experiment", {}).get("seed", 42),
    )
    
    print(f"\nPatient splits:")
    print(f"  Train: {len(splits['train'])} patients")
    print(f"  Val: {len(splits['val'])} patients")
    print(f"  Test: {len(splits['test'])} patients")
    
    # Load ONE sample from TRAIN set (should give high Dice)
    print("\n" + "="*60)
    print("Testing on TRAIN sample (should give ~0.9 Dice)")
    print("="*60)
    
    train_dataset = CAMUSDataset(
        root_dir=data_root,
        split="train",
        views=["A2C", "A4C"],
        phases=["ED", "ES"],
        target_structure="LA",
        transform=None,  # No augmentation for diagnosis
        image_size=(256, 256),
        patient_ids=splits["train"][:5],  # Just first 5 patients
    )
    
    print(f"Train dataset size: {len(train_dataset)}")
    
    # Test on first sample
    sample = train_dataset[0]
    image = sample["image"].unsqueeze(0).to(device)
    mask = sample["mask"].unsqueeze(0).to(device)
    
    print(f"\nInput image stats:")
    print(f"  Shape: {image.shape}")
    print(f"  Range: [{image.min():.4f}, {image.max():.4f}]")
    print(f"  Mean: {image.mean():.4f}")
    
    print(f"\nGround truth mask stats:")
    print(f"  Shape: {mask.shape}")
    print(f"  Range: [{mask.min():.4f}, {mask.max():.4f}]")
    print(f"  Sum (LA pixels): {mask.sum():.0f}")
    print(f"  Percentage: {mask.mean()*100:.2f}%")
    
    # Predict
    with torch.no_grad():
        logits = model(image)
        pred = torch.sigmoid(logits)
    
    print(f"\nModel output (logits) stats:")
    print(f"  Shape: {logits.shape}")
    print(f"  Range: [{logits.min():.4f}, {logits.max():.4f}]")
    print(f"  Mean: {logits.mean():.4f}")
    
    print(f"\nPrediction (after sigmoid) stats:")
    print(f"  Range: [{pred.min():.4f}, {pred.max():.4f}]")
    print(f"  Mean: {pred.mean():.4f}")
    
    # Binary prediction
    pred_binary = (pred > 0.5).float()
    print(f"\nBinary prediction stats:")
    print(f"  Sum (predicted LA pixels): {pred_binary.sum():.0f}")
    print(f"  Percentage: {pred_binary.mean()*100:.2f}%")
    
    # Compute Dice
    intersection = (pred_binary * mask).sum()
    union = pred_binary.sum() + mask.sum()
    dice = (2 * intersection + 1e-6) / (union + 1e-6)
    
    print(f"\nDice on TRAIN sample: {dice:.4f}")
    
    # Now test on TEST sample
    print("\n" + "="*60)
    print("Testing on TEST sample")
    print("="*60)
    
    test_dataset = CAMUSDataset(
        root_dir=data_root,
        split="test",
        views=["A2C", "A4C"],
        phases=["ED", "ES"],
        target_structure="LA",
        transform=None,
        image_size=(256, 256),
        patient_ids=splits["test"][:5],
    )
    
    print(f"Test dataset size: {len(test_dataset)}")
    
    sample = test_dataset[0]
    image = sample["image"].unsqueeze(0).to(device)
    mask = sample["mask"].unsqueeze(0).to(device)
    
    print(f"\nInput image stats:")
    print(f"  Shape: {image.shape}")
    print(f"  Range: [{image.min():.4f}, {image.max():.4f}]")
    print(f"  Mean: {image.mean():.4f}")
    
    print(f"\nGround truth mask stats:")
    print(f"  Shape: {mask.shape}")
    print(f"  Sum (LA pixels): {mask.sum():.0f}")
    print(f"  Percentage: {mask.mean()*100:.2f}%")
    
    with torch.no_grad():
        logits = model(image)
        pred = torch.sigmoid(logits)
    
    print(f"\nPrediction stats:")
    print(f"  Range: [{pred.min():.4f}, {pred.max():.4f}]")
    print(f"  Mean: {pred.mean():.4f}")
    
    pred_binary = (pred > 0.5).float()
    print(f"\nBinary prediction:")
    print(f"  Sum: {pred_binary.sum():.0f}")
    
    intersection = (pred_binary * mask).sum()
    union = pred_binary.sum() + mask.sum()
    dice = (2 * intersection + 1e-6) / (union + 1e-6)
    
    print(f"\nDice on TEST sample: {dice:.4f}")
    
    # Check if the issue is inverted predictions
    print("\n" + "="*60)
    print("Checking for inverted predictions")
    print("="*60)
    
    pred_inverted = 1 - pred_binary
    intersection_inv = (pred_inverted * mask).sum()
    union_inv = pred_inverted.sum() + mask.sum()
    dice_inv = (2 * intersection_inv + 1e-6) / (union_inv + 1e-6)
    
    print(f"Dice with INVERTED prediction: {dice_inv:.4f}")
    
    if dice_inv > dice:
        print("\n⚠️  WARNING: Inverted prediction is BETTER!")
        print("   This suggests the model learned to predict background instead of LA")
    
    # Check different thresholds
    print("\n" + "="*60)
    print("Checking different thresholds")
    print("="*60)
    
    for thresh in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
        pred_t = (pred > thresh).float()
        inter = (pred_t * mask).sum()
        uni = pred_t.sum() + mask.sum()
        d = (2 * inter + 1e-6) / (uni + 1e-6)
        print(f"  Threshold {thresh}: Dice = {d:.4f}, Pred pixels = {pred_t.sum():.0f}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", "-c", required=True)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--data-root", default="./CAMUS_public")
    args = parser.parse_args()
    
    diagnose(args.checkpoint, args.config, args.data_root)
