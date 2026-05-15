"""
Test Pipeline for Left Atrium Segmentation.

This script evaluates a trained model on the test set and generates
comprehensive metrics, visualizations, and predictions.

Usage:
    python -m evaluation.test --checkpoint path/to/checkpoint.pth --config configs/default.yaml
    
    # With test-time augmentation
    python -m evaluation.test --checkpoint path/to/checkpoint.pth --tta
    
    # Save predictions
    python -m evaluation.test --checkpoint path/to/checkpoint.pth --save-predictions
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from configs import load_config
from data.dataset import CAMUSDataset, get_patient_split
from data.augmentations import get_val_transforms, get_preprocessing
from models.convnext_unet import ConvNeXtUNet
from models.diffusion_refiner import DiffusionRefiner
from utils.metrics import (
    dice_coefficient,
    iou_score,
    hausdorff_distance_95,
    boundary_f1_score,
    surface_distance,
)


class TestPipeline:
    """
    Comprehensive test pipeline for model evaluation.
    
    Features:
    - Multi-metric evaluation (Dice, IoU, HD95, Boundary F1)
    - Test-time augmentation (TTA)
    - Diffusion refinement
    - Per-patient and per-view analysis
    - Visualization generation
    - Prediction saving
    """
    
    def __init__(
        self,
        checkpoint_path: str,
        config_path: str = "configs/default.yaml",
        device: Optional[str] = None,
        use_diffusion: bool = True,
        use_tta: bool = False,
        save_predictions: bool = False,
        output_dir: str = "./test_results",
        threshold: float = 0.5,
        use_postprocess: bool = True,
    ):
        """
        Initialize test pipeline.
        
        Args:
            checkpoint_path: Path to model checkpoint.
            config_path: Path to config file.
            device: Device to use (auto-detect if None).
            use_diffusion: Whether to use diffusion refinement.
            use_tta: Whether to use test-time augmentation.
            save_predictions: Whether to save prediction masks.
            output_dir: Directory for outputs.
            threshold: Binarization threshold (default 0.5).
            use_postprocess: Whether to apply post-processing.
        """
        self.config = load_config(config_path)
        self.checkpoint_path = checkpoint_path
        self.use_diffusion = use_diffusion
        self.use_tta = use_tta
        self.save_predictions = save_predictions
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.threshold = threshold
        self.use_postprocess = use_postprocess
        
        # Setup device
        if device is None:
            if torch.cuda.is_available():
                self.device = torch.device("cuda")
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                self.device = torch.device("mps")
            else:
                self.device = torch.device("cpu")
        else:
            self.device = torch.device(device)
        
        print(f"Testing on device: {self.device}")
        
        # Load model (full LASegmentationModel or just backbone)
        self.model, self.full_model = self._load_model()
        self.latent_encoder = None
        self.diffusion = None
        
        # If using full model, we have access to diffusion
        if self.full_model is not None and use_diffusion:
            print("Using full LASegmentationModel with diffusion refinement")
        elif use_diffusion:
            print("Diffusion requested but full model not available, using backbone only")
        
    def _load_model(self):
        """Load trained model from checkpoint.
        
        Returns:
            Tuple of (backbone_model, full_model) where full_model may be None
        """
        # Load checkpoint
        checkpoint = torch.load(self.checkpoint_path, map_location=self.device)
        
        # Handle different checkpoint formats
        if "model_state_dict" in checkpoint:
            state_dict = checkpoint["model_state_dict"]
        elif "state_dict" in checkpoint:
            state_dict = checkpoint["state_dict"]
        else:
            state_dict = checkpoint
        
        # Check if this is a LASegmentationModel checkpoint
        is_full_model = any(k.startswith("backbone.") for k in state_dict.keys())
        full_model = None
        
        if is_full_model and self.use_diffusion:
            # Try to load full model with diffusion support
            try:
                from models.full_model import LASegmentationModel
                
                full_model = LASegmentationModel(self.config)
                missing, unexpected = full_model.load_state_dict(state_dict, strict=False)
                
                if missing:
                    print(f"  Full model missing keys: {len(missing)}")
                if unexpected:
                    print(f"  Full model unexpected keys: {len(unexpected)}")
                
                full_model = full_model.to(self.device)
                full_model.eval()
                print("Loaded full LASegmentationModel with diffusion support")
                
                # Also extract backbone for compatibility
                backbone = full_model.backbone
                
            except Exception as e:
                print(f"  Could not load full model: {e}")
                print("  Falling back to backbone only")
                full_model = None
                is_full_model = True  # Still need to extract backbone weights
        
        # Load backbone model
        if full_model is None:
            model_config = self.config.get("model", {}).get("convnext_unet", {})
            
            backbone = ConvNeXtUNet(
                encoder_name=model_config.get("encoder_name", "convnext_small"),
                pretrained=False,
                in_channels=model_config.get("in_channels", 1),
                out_channels=model_config.get("out_channels", 1),
                decoder_channels=model_config.get("decoder_channels", [256, 128, 64, 32]),
                use_attention=model_config.get("use_attention", True),
                dropout=model_config.get("dropout", 0.1),
            )
            
            if is_full_model:
                print("  Detected LASegmentationModel checkpoint, extracting backbone weights...")
                backbone_state_dict = {}
                for k, v in state_dict.items():
                    if k.startswith("backbone."):
                        new_key = k.replace("backbone.", "")
                        backbone_state_dict[new_key] = v
                state_dict = backbone_state_dict
            
            # Remove 'model.' prefix if present
            state_dict = {k.replace("model.", ""): v for k, v in state_dict.items()}
            
            missing, unexpected = backbone.load_state_dict(state_dict, strict=False)
            if missing:
                print(f"  Warning: Missing keys: {len(missing)}")
            if unexpected:
                print(f"  Warning: Unexpected keys: {len(unexpected)}")
            
            backbone = backbone.to(self.device)
            backbone.eval()
        
        print(f"Loaded model from {self.checkpoint_path}")
        if "epoch" in checkpoint:
            print(f"  Checkpoint epoch: {checkpoint['epoch']}")
        if "best_metric" in checkpoint:
            print(f"  Best validation metric: {checkpoint['best_metric']:.4f}")
        
        return backbone, full_model
    
    def _load_diffusion(self) -> Optional[DiffusionRefiner]:
        """Load diffusion refiner if available."""
        try:
            diffusion_config = self.config.get("model", {}).get("diffusion", {})
            latent_config = self.config.get("model", {}).get("latent_encoder", {})
            
            diffusion = DiffusionRefiner(
                in_channels=1,  # mask channel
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
            
            # Try to load diffusion weights from checkpoint
            checkpoint = torch.load(self.checkpoint_path, map_location=self.device)
            
            # Check different possible locations for diffusion weights
            diffusion_state_dict = None
            
            # Option 1: Separate diffusion_state_dict key
            if "diffusion_state_dict" in checkpoint:
                diffusion_state_dict = checkpoint["diffusion_state_dict"]
                print("Found diffusion weights in 'diffusion_state_dict'")
            
            # Option 2: Inside model_state_dict with 'diffusion_refiner.' prefix
            elif "model_state_dict" in checkpoint:
                model_sd = checkpoint["model_state_dict"]
                diffusion_keys = [k for k in model_sd.keys() if k.startswith("diffusion_refiner.")]
                if diffusion_keys:
                    diffusion_state_dict = {}
                    for k in diffusion_keys:
                        new_key = k.replace("diffusion_refiner.", "")
                        diffusion_state_dict[new_key] = model_sd[k]
                    print(f"Extracted {len(diffusion_state_dict)} diffusion weights from model_state_dict")
            
            if diffusion_state_dict is None:
                print("No diffusion weights found in checkpoint, skipping diffusion refinement")
                return None
            
            # Load weights
            missing, unexpected = diffusion.load_state_dict(diffusion_state_dict, strict=False)
            if missing:
                print(f"  Diffusion missing keys: {len(missing)}")
            if unexpected:
                print(f"  Diffusion unexpected keys: {len(unexpected)}")
            
            print("Loaded diffusion refiner weights successfully")
            
            diffusion = diffusion.to(self.device)
            diffusion.eval()
            return diffusion
            
        except Exception as e:
            print(f"Could not load diffusion refiner: {e}")
            return None
    
    def _get_test_dataloader(self) -> DataLoader:
        """Create test dataloader."""
        dataset_config = self.config.get("dataset", {})
        image_config = self.config.get("image", {})
        
        # Get patient splits
        root_dir = dataset_config.get("root_dir", "./CAMUS_public")
        splits = get_patient_split(
            root_dir,
            train_ratio=dataset_config.get("train_split", 0.8),
            val_ratio=dataset_config.get("val_split", 0.1),
            test_ratio=dataset_config.get("test_split", 0.1),
            seed=self.config.get("experiment", {}).get("seed", 42),
        )
        
        # Create test dataset
        test_dataset = CAMUSDataset(
            root_dir=root_dir,
            split="test",
            views=dataset_config.get("views", ["A2C", "A4C"]),
            phases=dataset_config.get("phases", ["ED", "ES"]),
            target_structure=dataset_config.get("target_structure", "LA"),
            transform=get_val_transforms(image_config),
            image_size=(image_config.get("height", 256), image_config.get("width", 256)),
            preprocess_fn=get_preprocessing(self.config),  # Apply CLAHE like training!
            patient_ids=splits["test"],
        )
        
        print(f"Test dataset: {len(test_dataset)} samples")
        print(f"Test patients: {len(splits['test'])}")
        
        test_loader = DataLoader(
            test_dataset,
            batch_size=self.config.get("evaluation", {}).get("batch_size", 16),
            shuffle=False,
            num_workers=4,
            pin_memory=True,
        )
        
        return test_loader
    
    @torch.no_grad()
    def _predict_single(
        self, 
        image: torch.Tensor,
        use_tta: bool = False,
    ) -> torch.Tensor:
        """
        Generate prediction for a single image.
        
        Args:
            image: Input image tensor (B, 1, H, W).
            use_tta: Whether to use test-time augmentation.
            
        Returns:
            Predicted mask tensor (B, 1, H, W).
        """
        # Use full model with diffusion if available
        if self.full_model is not None and self.use_diffusion:
            if not use_tta:
                # Full model forward with diffusion refinement
                pred = self.full_model(image, return_all=False)
                # Ensure it's in [0, 1] range
                if pred.max() > 1.0 or pred.min() < 0.0:
                    pred = torch.sigmoid(pred)
            else:
                # TTA with full model
                preds = []
                preds.append(self.full_model(image, return_all=False))
                
                flipped_h = torch.flip(image, dims=[3])
                pred_h = self.full_model(flipped_h, return_all=False)
                preds.append(torch.flip(pred_h, dims=[3]))
                
                flipped_v = torch.flip(image, dims=[2])
                pred_v = self.full_model(flipped_v, return_all=False)
                preds.append(torch.flip(pred_v, dims=[2]))
                
                flipped_hv = torch.flip(image, dims=[2, 3])
                pred_hv = self.full_model(flipped_hv, return_all=False)
                preds.append(torch.flip(pred_hv, dims=[2, 3]))
                
                pred = torch.stack(preds).mean(dim=0)
            
            return pred
        
        # Otherwise use backbone only
        if not use_tta:
            # Standard prediction
            logits = self.model(image)
            pred = torch.sigmoid(logits)
        else:
            # Enhanced Test-time augmentation with more transforms
            preds = []
            
            # Original
            preds.append(torch.sigmoid(self.model(image)))
            
            # Horizontal flip
            flipped_h = torch.flip(image, dims=[3])
            pred_h = torch.sigmoid(self.model(flipped_h))
            preds.append(torch.flip(pred_h, dims=[3]))
            
            # Vertical flip
            flipped_v = torch.flip(image, dims=[2])
            pred_v = torch.sigmoid(self.model(flipped_v))
            preds.append(torch.flip(pred_v, dims=[2]))
            
            # Both flips
            flipped_hv = torch.flip(image, dims=[2, 3])
            pred_hv = torch.sigmoid(self.model(flipped_hv))
            preds.append(torch.flip(pred_hv, dims=[2, 3]))
            
            # 90 degree rotation
            rotated_90 = torch.rot90(image, k=1, dims=[2, 3])
            pred_90 = torch.sigmoid(self.model(rotated_90))
            preds.append(torch.rot90(pred_90, k=-1, dims=[2, 3]))
            
            # 180 degree rotation  
            rotated_180 = torch.rot90(image, k=2, dims=[2, 3])
            pred_180 = torch.sigmoid(self.model(rotated_180))
            preds.append(torch.rot90(pred_180, k=-2, dims=[2, 3]))
            
            # 270 degree rotation
            rotated_270 = torch.rot90(image, k=3, dims=[2, 3])
            pred_270 = torch.sigmoid(self.model(rotated_270))
            preds.append(torch.rot90(pred_270, k=-3, dims=[2, 3]))
            
            # Average predictions (7 augmentations total)
            pred = torch.stack(preds).mean(dim=0)
        
        return pred
    
    def _postprocess_mask(
        self,
        mask: np.ndarray,
        threshold: float = 0.5,
        min_size: int = 100,
    ) -> np.ndarray:
        """
        Post-process predicted mask for cleaner segmentation.
        
        Args:
            mask: Probability mask in [0, 1].
            threshold: Binarization threshold.
            min_size: Minimum component size to keep.
            
        Returns:
            Post-processed binary mask.
        """
        import cv2
        from scipy import ndimage
        
        # Binarize
        binary = (mask > threshold).astype(np.uint8)
        
        # Morphological closing to fill small holes
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
        
        # Morphological opening to remove small noise
        kernel_small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel_small)
        
        # Keep only largest connected component
        labeled, num_features = ndimage.label(binary)
        if num_features > 0:
            component_sizes = ndimage.sum(binary, labeled, range(1, num_features + 1))
            largest_component = np.argmax(component_sizes) + 1
            binary = (labeled == largest_component).astype(np.uint8)
        
        return binary.astype(np.float32)
    
    def _compute_metrics(
        self,
        pred: np.ndarray,
        target: np.ndarray,
        spacing: Tuple[float, float] = (1.0, 1.0),
    ) -> Dict[str, float]:
        """
        Compute all evaluation metrics.
        
        Args:
            pred: Predicted binary mask.
            target: Ground truth binary mask.
            spacing: Pixel spacing in mm (for HD95 calculation).
            
        Returns:
            Dictionary of metric values.
        """
        metrics = {}
        
        # Dice coefficient
        metrics["dice"] = dice_coefficient(pred, target)
        
        # IoU / Jaccard
        metrics["iou"] = iou_score(pred, target)
        
        # Hausdorff Distance 95
        try:
            metrics["hd95"] = hausdorff_distance_95(pred, target, spacing)
        except Exception:
            metrics["hd95"] = float("nan")
        
        # Boundary F1
        try:
            metrics["boundary_f1"] = boundary_f1_score(pred, target)
        except Exception:
            metrics["boundary_f1"] = float("nan")
        
        # Surface distance (average)
        try:
            metrics["assd"] = surface_distance(pred, target, spacing)
        except Exception:
            metrics["assd"] = float("nan")
        
        return metrics
    
    def run(self) -> Dict:
        """
        Run full test evaluation.
        
        Returns:
            Dictionary containing all results and metrics.
        """
        print("\n" + "="*60)
        print("Starting Test Evaluation")
        print("="*60)
        
        test_loader = self._get_test_dataloader()
        
        # Storage for results
        all_metrics = []
        per_patient_metrics = {}
        per_view_metrics = {"A2C": [], "A4C": []}
        
        # Create predictions directory if saving
        if self.save_predictions:
            pred_dir = self.output_dir / "predictions"
            pred_dir.mkdir(exist_ok=True)
        
        # Evaluate
        for batch_idx, batch in enumerate(tqdm(test_loader, desc="Testing")):
            images = batch["image"].to(self.device)
            masks = batch["mask"].to(self.device)
            patient_ids = batch["patient_id"]
            views = batch["view"]
            phases = batch["phase"]
            
            # Generate predictions
            preds = self._predict_single(images, use_tta=self.use_tta)
            
            # Compute metrics for each sample
            for i in range(len(images)):
                pred_prob = preds[i, 0].cpu().numpy()
                mask_np = masks[i, 0].cpu().numpy()
                
                # Apply post-processing for cleaner segmentation
                if self.use_postprocess:
                    pred_np = self._postprocess_mask(pred_prob, threshold=self.threshold)
                else:
                    pred_np = (pred_prob > self.threshold).astype(np.float32)
                
                metrics = self._compute_metrics(pred_np, mask_np)
                metrics["patient_id"] = patient_ids[i]
                metrics["view"] = views[i]
                metrics["phase"] = phases[i]
                
                all_metrics.append(metrics)
                
                # Per-patient aggregation
                pid = patient_ids[i]
                if pid not in per_patient_metrics:
                    per_patient_metrics[pid] = []
                per_patient_metrics[pid].append(metrics)
                
                # Per-view aggregation
                per_view_metrics[views[i]].append(metrics)
                
                # Save prediction if requested
                if self.save_predictions:
                    save_path = pred_dir / f"{pid}_{views[i]}_{phases[i]}_pred.npy"
                    np.save(save_path, pred_np)
        
        # Aggregate results
        results = self._aggregate_results(all_metrics, per_patient_metrics, per_view_metrics)
        
        # Print summary
        self._print_summary(results)
        
        # Save results
        self._save_results(results)
        
        return results
    
    def _aggregate_results(
        self,
        all_metrics: List[Dict],
        per_patient_metrics: Dict,
        per_view_metrics: Dict,
    ) -> Dict:
        """Aggregate metrics into summary statistics."""
        
        def compute_stats(metrics_list: List[Dict], key: str) -> Dict:
            values = [m[key] for m in metrics_list if not np.isnan(m.get(key, float("nan")))]
            if not values:
                return {"mean": float("nan"), "std": float("nan"), "min": float("nan"), "max": float("nan")}
            return {
                "mean": float(np.mean(values)),
                "std": float(np.std(values)),
                "min": float(np.min(values)),
                "max": float(np.max(values)),
                "median": float(np.median(values)),
            }
        
        results = {
            "overall": {},
            "per_view": {},
            "per_patient": {},
            "raw_metrics": all_metrics,
        }
        
        # Overall metrics
        for metric_name in ["dice", "iou", "hd95", "boundary_f1", "assd"]:
            results["overall"][metric_name] = compute_stats(all_metrics, metric_name)
        
        # Per-view metrics
        for view, metrics in per_view_metrics.items():
            results["per_view"][view] = {}
            for metric_name in ["dice", "iou", "hd95", "boundary_f1"]:
                results["per_view"][view][metric_name] = compute_stats(metrics, metric_name)
        
        # Per-patient summary (mean dice per patient)
        patient_dice = {}
        for pid, metrics in per_patient_metrics.items():
            dice_values = [m["dice"] for m in metrics]
            patient_dice[pid] = float(np.mean(dice_values))
        results["per_patient"] = patient_dice
        
        # Count statistics
        results["statistics"] = {
            "total_samples": len(all_metrics),
            "num_patients": len(per_patient_metrics),
            "samples_per_view": {v: len(m) for v, m in per_view_metrics.items()},
        }
        
        return results
    
    def _print_summary(self, results: Dict):
        """Print evaluation summary."""
        print("\n" + "="*60)
        print("TEST RESULTS SUMMARY")
        print("="*60)
        
        overall = results["overall"]
        
        print(f"\n{'Metric':<15} {'Mean':>10} {'Std':>10} {'Min':>10} {'Max':>10}")
        print("-"*55)
        
        for metric_name in ["dice", "iou", "hd95", "boundary_f1", "assd"]:
            stats = overall[metric_name]
            print(f"{metric_name.upper():<15} {stats['mean']:>10.4f} {stats['std']:>10.4f} "
                  f"{stats['min']:>10.4f} {stats['max']:>10.4f}")
        
        print("\n" + "-"*55)
        print("Per-View Results:")
        print("-"*55)
        
        for view, metrics in results["per_view"].items():
            dice_mean = metrics["dice"]["mean"]
            iou_mean = metrics["iou"]["mean"]
            print(f"  {view}: Dice = {dice_mean:.4f}, IoU = {iou_mean:.4f}")
        
        print("\n" + "="*60)
        print(f"Total samples: {results['statistics']['total_samples']}")
        print(f"Total patients: {results['statistics']['num_patients']}")
        print("="*60)
    
    def _save_results(self, results: Dict):
        """Save results to files."""
        # Save JSON summary (without raw metrics for smaller file)
        summary = {k: v for k, v in results.items() if k != "raw_metrics"}
        summary_path = self.output_dir / "test_results_summary.json"
        with open(summary_path, "w") as f:
            json.dump(summary, f, indent=2)
        print(f"\nSaved summary to {summary_path}")
        
        # Save full results with raw metrics
        full_path = self.output_dir / "test_results_full.json"
        with open(full_path, "w") as f:
            json.dump(results, f, indent=2)
        print(f"Saved full results to {full_path}")
        
        # Save CSV for easy analysis
        csv_path = self.output_dir / "test_metrics.csv"
        with open(csv_path, "w") as f:
            f.write("patient_id,view,phase,dice,iou,hd95,boundary_f1,assd\n")
            for m in results["raw_metrics"]:
                f.write(f"{m['patient_id']},{m['view']},{m['phase']},"
                       f"{m['dice']:.4f},{m['iou']:.4f},{m.get('hd95', 'nan')},"
                       f"{m.get('boundary_f1', 'nan')},{m.get('assd', 'nan')}\n")
        print(f"Saved CSV to {csv_path}")


def main():
    parser = argparse.ArgumentParser(description="Test Left Atrium Segmentation Model")
    
    parser.add_argument(
        "--checkpoint", "-c",
        type=str,
        required=True,
        help="Path to model checkpoint",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/default.yaml",
        help="Path to config file",
    )
    parser.add_argument(
        "--dataset-root",
        type=str,
        default=None,
        help="Override dataset root directory",
    )
    parser.add_argument(
        "--output-dir", "-o",
        type=str,
        default="./test_results",
        help="Output directory for results",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device to use (cuda, cpu, mps)",
    )
    parser.add_argument(
        "--tta",
        action="store_true",
        help="Use test-time augmentation",
    )
    parser.add_argument(
        "--no-diffusion",
        action="store_true",
        help="Disable diffusion refinement",
    )
    parser.add_argument(
        "--save-predictions",
        action="store_true",
        help="Save predicted masks",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Override batch size",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Binarization threshold (default: 0.5)",
    )
    parser.add_argument(
        "--no-postprocess",
        action="store_true",
        help="Disable post-processing (morphological ops, largest component)",
    )
    
    args = parser.parse_args()
    
    # Load config and apply overrides
    config = load_config(args.config)
    
    if args.dataset_root:
        config["dataset"]["root_dir"] = args.dataset_root
    if args.batch_size:
        config["evaluation"]["batch_size"] = args.batch_size
    
    # Save modified config temporarily
    import tempfile
    import yaml
    
    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
        yaml.dump(config, f)
        temp_config_path = f.name
    
    try:
        # Run test pipeline
        pipeline = TestPipeline(
            checkpoint_path=args.checkpoint,
            config_path=temp_config_path,
            device=args.device,
            use_diffusion=not args.no_diffusion,
            use_tta=args.tta,
            save_predictions=args.save_predictions,
            output_dir=args.output_dir,
            threshold=args.threshold,
            use_postprocess=not args.no_postprocess,
        )
        
        results = pipeline.run()
        
        # Return exit code based on performance
        if results["overall"]["dice"]["mean"] >= 0.85:
            print("\n✓ Model meets quality threshold (Dice >= 0.85)")
            sys.exit(0)
        else:
            print("\n✗ Model below quality threshold (Dice < 0.85)")
            sys.exit(1)
            
    finally:
        # Cleanup temp file
        os.unlink(temp_config_path)


if __name__ == "__main__":
    main()
