"""
Evaluation Script for Left Atrium Segmentation.

This module provides comprehensive evaluation including:
- Dice score
- IoU (Intersection over Union)
- Hausdorff Distance 95 (HD95)
- Boundary F1 score
- Visualization of predictions
- Latent space visualization (t-SNE/UMAP)
"""

import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from configs import load_config
from data import get_contrastive_dataloaders
from models import LASegmentationModel
from utils.metrics import (
    compute_dice,
    compute_iou,
    compute_hd95,
    compute_boundary_f1,
    compute_all_metrics,
)
from utils.visualization import (
    save_prediction_overlay,
    visualize_latent_space,
    create_comparison_figure,
)


class Evaluator:
    """
    Evaluation manager for Left Atrium Segmentation.
    
    Handles comprehensive evaluation including:
    - Metric computation
    - Prediction generation
    - Visualization
    
    Args:
        model: Trained LASegmentationModel.
        config: Configuration dictionary.
        device: Device to run evaluation on.
    """
    
    def __init__(
        self,
        model: LASegmentationModel,
        config: Dict[str, Any],
        device: torch.device = None,
    ):
        self.model = model
        self.config = config
        
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.device = device
        
        self.model.to(device)
        self.model.eval()
        
        # Get evaluation settings
        eval_config = config.get("evaluation", {})
        self.save_predictions = eval_config.get("visualization", {}).get("save_predictions", True)
        self.save_overlays = eval_config.get("visualization", {}).get("save_overlays", True)
        self.num_vis_samples = eval_config.get("visualization", {}).get("num_samples", 20)
        self.visualize_latent = eval_config.get("visualization", {}).get("latent_space", {}).get("enabled", True)
        self.latent_method = eval_config.get("visualization", {}).get("latent_space", {}).get("method", "tsne")
        
        # Output directory
        self.output_dir = Path(config.get("experiment", {}).get("output_dir", "./outputs"))
        self.output_dir.mkdir(parents=True, exist_ok=True)
    
    @torch.no_grad()
    def evaluate(
        self,
        dataloader: DataLoader,
        save_visualizations: bool = True,
    ) -> Dict[str, float]:
        """
        Run full evaluation on a dataset.
        
        Args:
            dataloader: DataLoader for evaluation data.
            save_visualizations: Whether to save prediction visualizations.
            
        Returns:
            Dictionary of evaluation metrics.
        """
        all_metrics = {
            "dice": [],
            "iou": [],
            "hd95": [],
            "boundary_f1": [],
        }
        
        all_preds = []
        all_targets = []
        all_images = []
        all_latents = []
        all_metadata = []
        
        for batch_idx, batch in enumerate(tqdm(dataloader, desc="Evaluating")):
            # Move to device
            batch = self._to_device(batch)
            
            # Check if contrastive batch
            is_contrastive = "a2c_image" in batch
            
            if is_contrastive:
                # Evaluate A2C
                a2c_results = self._evaluate_single(
                    batch["a2c_image"],
                    batch["a2c_mask"],
                )
                for key in all_metrics:
                    all_metrics[key].extend(a2c_results["metrics"][key])
                
                all_preds.extend(a2c_results["predictions"])
                all_targets.extend(a2c_results["targets"])
                all_images.extend(a2c_results["images"])
                all_latents.extend(a2c_results["latents"])
                
                for i in range(len(batch["patient_id"])):
                    all_metadata.append({
                        "patient_id": batch["patient_id"][i],
                        "view": "A2C",
                        "phase": batch["phase"][i],
                    })
                
                # Evaluate A4C
                a4c_results = self._evaluate_single(
                    batch["a4c_image"],
                    batch["a4c_mask"],
                )
                for key in all_metrics:
                    all_metrics[key].extend(a4c_results["metrics"][key])
                
                all_preds.extend(a4c_results["predictions"])
                all_targets.extend(a4c_results["targets"])
                all_images.extend(a4c_results["images"])
                all_latents.extend(a4c_results["latents"])
                
                for i in range(len(batch["patient_id"])):
                    all_metadata.append({
                        "patient_id": batch["patient_id"][i],
                        "view": "A4C",
                        "phase": batch["phase"][i],
                    })
            else:
                results = self._evaluate_single(
                    batch["image"],
                    batch["mask"],
                )
                for key in all_metrics:
                    all_metrics[key].extend(results["metrics"][key])
                
                all_preds.extend(results["predictions"])
                all_targets.extend(results["targets"])
                all_images.extend(results["images"])
                all_latents.extend(results["latents"])
                
                for i in range(len(batch["patient_id"])):
                    all_metadata.append({
                        "patient_id": batch["patient_id"][i],
                        "view": batch["view"][i],
                        "phase": batch["phase"][i],
                    })
        
        # Compute final metrics
        final_metrics = {
            key: {
                "mean": float(np.mean(values)),
                "std": float(np.std(values)),
                "min": float(np.min(values)),
                "max": float(np.max(values)),
            }
            for key, values in all_metrics.items()
            if len(values) > 0
        }
        
        # Save results
        if save_visualizations:
            self._save_visualizations(
                all_images,
                all_preds,
                all_targets,
                all_latents,
                all_metadata,
            )
        
        return final_metrics
    
    def _evaluate_single(
        self,
        images: torch.Tensor,
        masks: torch.Tensor,
    ) -> Dict[str, Any]:
        """Evaluate a batch of single-view images."""
        # Get predictions
        refined_preds, coarse_preds = self.model.predict(
            images,
            use_diffusion=True,
            return_coarse=True,
        )
        
        # Get latent vectors
        latents = self.model.get_latent(images)
        
        # Binarize predictions
        preds_binary = (refined_preds > 0.5).float()
        
        # Compute metrics for each sample
        batch_metrics = {"dice": [], "iou": [], "hd95": [], "boundary_f1": []}
        
        for i in range(images.shape[0]):
            pred = preds_binary[i, 0].cpu().numpy()
            target = masks[i, 0].cpu().numpy()
            
            batch_metrics["dice"].append(compute_dice(pred, target))
            batch_metrics["iou"].append(compute_iou(pred, target))
            batch_metrics["hd95"].append(compute_hd95(pred, target))
            batch_metrics["boundary_f1"].append(compute_boundary_f1(pred, target))
        
        return {
            "metrics": batch_metrics,
            "predictions": [refined_preds[i].cpu() for i in range(images.shape[0])],
            "targets": [masks[i].cpu() for i in range(images.shape[0])],
            "images": [images[i].cpu() for i in range(images.shape[0])],
            "latents": [latents[i].cpu() for i in range(images.shape[0])],
        }
    
    def _save_visualizations(
        self,
        images: List[torch.Tensor],
        predictions: List[torch.Tensor],
        targets: List[torch.Tensor],
        latents: List[torch.Tensor],
        metadata: List[Dict],
    ):
        """Save prediction visualizations."""
        vis_dir = self.output_dir / "visualizations"
        vis_dir.mkdir(parents=True, exist_ok=True)
        
        # Save prediction overlays
        if self.save_overlays:
            overlay_dir = vis_dir / "overlays"
            overlay_dir.mkdir(parents=True, exist_ok=True)
            
            num_to_save = min(self.num_vis_samples, len(images))
            
            for i in range(num_to_save):
                meta = metadata[i]
                filename = f"{meta['patient_id']}_{meta['view']}_{meta['phase']}.png"
                
                save_prediction_overlay(
                    image=images[i],
                    prediction=predictions[i],
                    target=targets[i],
                    save_path=overlay_dir / filename,
                )
        
        # Save latent space visualization
        if self.visualize_latent:
            latent_matrix = torch.stack(latents, dim=0).numpy()
            labels = [f"{m['patient_id']}_{m['view']}" for m in metadata]
            views = [m['view'] for m in metadata]
            
            visualize_latent_space(
                latents=latent_matrix,
                labels=labels,
                colors=views,
                method=self.latent_method,
                save_path=vis_dir / "latent_space.png",
            )
    
    def _to_device(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        """Move batch to device."""
        result = {}
        for key, value in batch.items():
            if isinstance(value, torch.Tensor):
                result[key] = value.to(self.device)
            else:
                result[key] = value
        return result
    
    def generate_predictions(
        self,
        dataloader: DataLoader,
        output_dir: Optional[str] = None,
    ) -> List[Dict]:
        """
        Generate and save predictions for a dataset.
        
        Args:
            dataloader: DataLoader for data.
            output_dir: Directory to save predictions.
            
        Returns:
            List of prediction dictionaries.
        """
        if output_dir is None:
            output_dir = self.output_dir / "predictions"
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        all_predictions = []
        
        for batch in tqdm(dataloader, desc="Generating predictions"):
            batch = self._to_device(batch)
            is_contrastive = "a2c_image" in batch
            
            if is_contrastive:
                # A2C predictions
                a2c_preds = self.model.predict(batch["a2c_image"], use_diffusion=True)
                for i in range(len(batch["patient_id"])):
                    pred_dict = {
                        "patient_id": batch["patient_id"][i],
                        "view": "A2C",
                        "phase": batch["phase"][i],
                        "prediction": a2c_preds[i].cpu().numpy(),
                    }
                    all_predictions.append(pred_dict)
                    
                    # Save
                    filename = f"{pred_dict['patient_id']}_A2C_{pred_dict['phase']}_pred.npy"
                    np.save(output_dir / filename, pred_dict["prediction"])
                
                # A4C predictions
                a4c_preds = self.model.predict(batch["a4c_image"], use_diffusion=True)
                for i in range(len(batch["patient_id"])):
                    pred_dict = {
                        "patient_id": batch["patient_id"][i],
                        "view": "A4C",
                        "phase": batch["phase"][i],
                        "prediction": a4c_preds[i].cpu().numpy(),
                    }
                    all_predictions.append(pred_dict)
                    
                    filename = f"{pred_dict['patient_id']}_A4C_{pred_dict['phase']}_pred.npy"
                    np.save(output_dir / filename, pred_dict["prediction"])
            else:
                preds = self.model.predict(batch["image"], use_diffusion=True)
                for i in range(len(batch["patient_id"])):
                    pred_dict = {
                        "patient_id": batch["patient_id"][i],
                        "view": batch["view"][i],
                        "phase": batch["phase"][i],
                        "prediction": preds[i].cpu().numpy(),
                    }
                    all_predictions.append(pred_dict)
                    
                    filename = f"{pred_dict['patient_id']}_{pred_dict['view']}_{pred_dict['phase']}_pred.npy"
                    np.save(output_dir / filename, pred_dict["prediction"])
        
        return all_predictions


def evaluate_model(
    checkpoint_path: str,
    config_path: str,
    output_dir: Optional[str] = None,
) -> Dict[str, float]:
    """
    Evaluate a trained model.
    
    Args:
        checkpoint_path: Path to model checkpoint.
        config_path: Path to configuration file.
        output_dir: Optional output directory for results.
        
    Returns:
        Dictionary of evaluation metrics.
    """
    # Load config
    config = load_config(config_path)
    
    if output_dir:
        config["experiment"]["output_dir"] = output_dir
    
    # Load model
    model = LASegmentationModel.from_checkpoint(checkpoint_path, config)
    
    # Get test dataloader
    _, _, test_loader = get_contrastive_dataloaders(config)
    
    # Create evaluator
    evaluator = Evaluator(model=model, config=config)
    
    # Run evaluation
    metrics = evaluator.evaluate(test_loader)
    
    # Print results
    print("\nEvaluation Results:")
    print("=" * 50)
    for metric_name, metric_values in metrics.items():
        print(f"{metric_name.upper()}:")
        print(f"  Mean: {metric_values['mean']:.4f} ± {metric_values['std']:.4f}")
        print(f"  Range: [{metric_values['min']:.4f}, {metric_values['max']:.4f}]")
    print("=" * 50)
    
    # Save metrics
    output_path = Path(config.get("experiment", {}).get("output_dir", "./outputs"))
    output_path.mkdir(parents=True, exist_ok=True)
    
    import json
    with open(output_path / "evaluation_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    
    return metrics


def generate_predictions(
    checkpoint_path: str,
    config_path: str,
    output_dir: str,
) -> List[Dict]:
    """
    Generate predictions using a trained model.
    
    Args:
        checkpoint_path: Path to model checkpoint.
        config_path: Path to configuration file.
        output_dir: Output directory for predictions.
        
    Returns:
        List of prediction dictionaries.
    """
    config = load_config(config_path)
    model = LASegmentationModel.from_checkpoint(checkpoint_path, config)
    
    _, _, test_loader = get_contrastive_dataloaders(config)
    
    evaluator = Evaluator(model=model, config=config)
    
    return evaluator.generate_predictions(test_loader, output_dir)


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Evaluate LA Segmentation Model")
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to model checkpoint",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/default.yaml",
        help="Path to configuration file",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output directory for results",
    )
    
    args = parser.parse_args()
    
    evaluate_model(args.checkpoint, args.config, args.output)
