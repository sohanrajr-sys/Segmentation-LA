"""
Visualization Utilities for Left Atrium Segmentation.

This module provides visualization functions:
- Prediction overlays on images
- Latent space visualization (t-SNE/UMAP)
- Training curve plots
- Comparison figures
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import torch


def save_prediction_overlay(
    image: Union[np.ndarray, torch.Tensor],
    prediction: Union[np.ndarray, torch.Tensor],
    target: Union[np.ndarray, torch.Tensor],
    save_path: Union[str, Path],
    alpha: float = 0.5,
    figsize: Tuple[int, int] = (15, 5),
    pred_color: str = "red",
    target_color: str = "green",
):
    """
    Save overlay visualization of prediction and ground truth on image.
    
    Creates a figure with three panels:
    1. Original image
    2. Image with prediction overlay
    3. Image with ground truth overlay
    
    Args:
        image: Input image (C, H, W) or (H, W).
        prediction: Predicted mask (C, H, W) or (H, W).
        target: Ground truth mask (C, H, W) or (H, W).
        save_path: Path to save the figure.
        alpha: Transparency for overlay.
        figsize: Figure size.
        pred_color: Color for prediction overlay.
        target_color: Color for ground truth overlay.
    """
    # Convert to numpy
    if isinstance(image, torch.Tensor):
        image = image.cpu().numpy()
    if isinstance(prediction, torch.Tensor):
        prediction = prediction.cpu().numpy()
    if isinstance(target, torch.Tensor):
        target = target.cpu().numpy()
    
    # Squeeze if needed
    if image.ndim == 3 and image.shape[0] == 1:
        image = image.squeeze(0)
    if prediction.ndim == 3:
        prediction = prediction.squeeze(0)
    if target.ndim == 3:
        target = target.squeeze(0)
    
    # Normalize image to [0, 1]
    if image.max() > 1:
        image = image / 255.0
    
    # Binarize masks
    prediction = (prediction > 0.5).astype(np.float32)
    target = target.astype(np.float32)
    
    # Create figure
    fig, axes = plt.subplots(1, 4, figsize=figsize)
    
    # Original image
    axes[0].imshow(image, cmap="gray")
    axes[0].set_title("Original Image")
    axes[0].axis("off")
    
    # Image with prediction
    axes[1].imshow(image, cmap="gray")
    axes[1].imshow(prediction, cmap="Reds", alpha=alpha * prediction)
    axes[1].set_title("Prediction")
    axes[1].axis("off")
    
    # Image with ground truth
    axes[2].imshow(image, cmap="gray")
    axes[2].imshow(target, cmap="Greens", alpha=alpha * target)
    axes[2].set_title("Ground Truth")
    axes[2].axis("off")
    
    # Overlay comparison
    axes[3].imshow(image, cmap="gray")
    
    # Create RGB overlay
    overlay = np.zeros((*image.shape, 3))
    
    # True positives (green)
    tp = (prediction > 0) & (target > 0)
    overlay[tp] = [0, 1, 0]
    
    # False positives (red)
    fp = (prediction > 0) & (target == 0)
    overlay[fp] = [1, 0, 0]
    
    # False negatives (blue)
    fn = (prediction == 0) & (target > 0)
    overlay[fn] = [0, 0, 1]
    
    mask = tp | fp | fn
    axes[3].imshow(overlay, alpha=alpha * mask.astype(float))
    axes[3].set_title("Comparison\n(Green: TP, Red: FP, Blue: FN)")
    axes[3].axis("off")
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def visualize_latent_space(
    latents: np.ndarray,
    labels: Optional[List[str]] = None,
    colors: Optional[List[str]] = None,
    method: str = "tsne",
    save_path: Optional[Union[str, Path]] = None,
    figsize: Tuple[int, int] = (10, 10),
    perplexity: int = 30,
    n_neighbors: int = 15,
):
    """
    Visualize latent space using t-SNE or UMAP.
    
    Args:
        latents: Latent vectors of shape (N, D).
        labels: Optional labels for each point.
        colors: Optional color group for each point (e.g., view type).
        method: Dimensionality reduction method ('tsne' or 'umap').
        save_path: Path to save the figure.
        figsize: Figure size.
        perplexity: t-SNE perplexity parameter.
        n_neighbors: UMAP n_neighbors parameter.
    """
    if isinstance(latents, torch.Tensor):
        latents = latents.cpu().numpy()
    
    # Dimensionality reduction
    if method == "tsne":
        from sklearn.manifold import TSNE
        reducer = TSNE(
            n_components=2,
            perplexity=min(perplexity, len(latents) - 1),
            random_state=42,
        )
        embeddings = reducer.fit_transform(latents)
    elif method == "umap":
        try:
            import umap
            reducer = umap.UMAP(
                n_components=2,
                n_neighbors=min(n_neighbors, len(latents) - 1),
                random_state=42,
            )
            embeddings = reducer.fit_transform(latents)
        except ImportError:
            print("UMAP not installed, falling back to t-SNE")
            from sklearn.manifold import TSNE
            reducer = TSNE(n_components=2, random_state=42)
            embeddings = reducer.fit_transform(latents)
    else:
        raise ValueError(f"Unknown method: {method}")
    
    # Create figure
    fig, ax = plt.subplots(figsize=figsize)
    
    # Plot points
    if colors is not None:
        # Group by color
        unique_colors = list(set(colors))
        color_map = plt.cm.get_cmap("tab10", len(unique_colors))
        
        for i, color_name in enumerate(unique_colors):
            mask = [c == color_name for c in colors]
            ax.scatter(
                embeddings[mask, 0],
                embeddings[mask, 1],
                c=[color_map(i)],
                label=color_name,
                alpha=0.7,
                s=50,
            )
        ax.legend()
    else:
        ax.scatter(embeddings[:, 0], embeddings[:, 1], alpha=0.7, s=50)
    
    ax.set_title(f"Latent Space ({method.upper()})")
    ax.set_xlabel("Component 1")
    ax.set_ylabel("Component 2")
    
    plt.tight_layout()
    
    if save_path is not None:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    
    plt.close()
    
    return embeddings


def create_comparison_figure(
    images: List[np.ndarray],
    titles: List[str],
    save_path: Union[str, Path],
    figsize: Optional[Tuple[int, int]] = None,
    cmaps: Optional[List[str]] = None,
):
    """
    Create a comparison figure with multiple images.
    
    Args:
        images: List of images to display.
        titles: Titles for each image.
        save_path: Path to save the figure.
        figsize: Optional figure size.
        cmaps: Optional colormaps for each image.
    """
    n = len(images)
    
    if figsize is None:
        figsize = (4 * n, 4)
    
    if cmaps is None:
        cmaps = ["gray"] * n
    
    fig, axes = plt.subplots(1, n, figsize=figsize)
    
    if n == 1:
        axes = [axes]
    
    for ax, img, title, cmap in zip(axes, images, titles, cmaps):
        if isinstance(img, torch.Tensor):
            img = img.cpu().numpy()
        
        if img.ndim == 3 and img.shape[0] in [1, 3]:
            img = img.transpose(1, 2, 0)
        if img.ndim == 3 and img.shape[2] == 1:
            img = img.squeeze(2)
        
        ax.imshow(img, cmap=cmap)
        ax.set_title(title)
        ax.axis("off")
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_training_curves(
    history: Dict[str, List[float]],
    save_path: Union[str, Path],
    figsize: Tuple[int, int] = (12, 8),
):
    """
    Plot training curves from training history.
    
    Args:
        history: Dictionary with metric names as keys and lists of values.
        save_path: Path to save the figure.
        figsize: Figure size.
    """
    n_metrics = len(history)
    n_cols = min(3, n_metrics)
    n_rows = (n_metrics + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
    
    if n_metrics == 1:
        axes = np.array([[axes]])
    elif n_rows == 1:
        axes = axes.reshape(1, -1)
    
    for idx, (name, values) in enumerate(history.items()):
        row = idx // n_cols
        col = idx % n_cols
        ax = axes[row, col]
        
        ax.plot(values)
        ax.set_title(name)
        ax.set_xlabel("Epoch")
        ax.set_ylabel(name)
        ax.grid(True, alpha=0.3)
    
    # Hide empty subplots
    for idx in range(n_metrics, n_rows * n_cols):
        row = idx // n_cols
        col = idx % n_cols
        axes[row, col].axis("off")
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def create_segmentation_grid(
    samples: List[Dict[str, np.ndarray]],
    save_path: Union[str, Path],
    max_samples: int = 16,
    figsize_per_sample: Tuple[float, float] = (3, 3),
):
    """
    Create a grid of segmentation results.
    
    Args:
        samples: List of dicts with 'image', 'prediction', 'target' keys.
        save_path: Path to save the figure.
        max_samples: Maximum number of samples to show.
        figsize_per_sample: Size per sample in the grid.
    """
    n_samples = min(len(samples), max_samples)
    n_cols = min(4, n_samples)
    n_rows = (n_samples + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=(figsize_per_sample[0] * n_cols, figsize_per_sample[1] * n_rows),
    )
    
    if n_samples == 1:
        axes = np.array([[axes]])
    elif n_rows == 1:
        axes = axes.reshape(1, -1)
    
    for idx in range(n_samples):
        row = idx // n_cols
        col = idx % n_cols
        ax = axes[row, col]
        
        sample = samples[idx]
        image = sample["image"]
        pred = sample["prediction"]
        target = sample["target"]
        
        if isinstance(image, torch.Tensor):
            image = image.cpu().numpy()
        if isinstance(pred, torch.Tensor):
            pred = pred.cpu().numpy()
        if isinstance(target, torch.Tensor):
            target = target.cpu().numpy()
        
        # Squeeze
        if image.ndim == 3:
            image = image.squeeze()
        if pred.ndim == 3:
            pred = pred.squeeze()
        if target.ndim == 3:
            target = target.squeeze()
        
        # Display
        ax.imshow(image, cmap="gray")
        ax.contour(pred > 0.5, colors="red", linewidths=1)
        ax.contour(target > 0.5, colors="green", linewidths=1)
        
        # Compute Dice for title
        from utils.metrics import compute_dice
        dice = compute_dice(pred, target)
        ax.set_title(f"Dice: {dice:.3f}")
        ax.axis("off")
    
    # Hide empty subplots
    for idx in range(n_samples, n_rows * n_cols):
        row = idx // n_cols
        col = idx % n_cols
        axes[row, col].axis("off")
    
    # Add legend
    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], color="red", linewidth=2, label="Prediction"),
        Line2D([0], [0], color="green", linewidth=2, label="Ground Truth"),
    ]
    fig.legend(handles=legend_elements, loc="upper right")
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    # Test visualization functions
    import numpy as np
    
    # Create sample data
    np.random.seed(42)
    
    image = np.random.rand(256, 256)
    pred = np.zeros((256, 256))
    pred[50:200, 50:200] = 1
    target = np.zeros((256, 256))
    target[60:190, 60:190] = 1
    
    # Test prediction overlay
    save_prediction_overlay(
        image, pred, target,
        save_path="test_overlay.png"
    )
    print("Saved test_overlay.png")
    
    # Test latent space visualization
    latents = np.random.randn(100, 128)
    colors = ["A2C"] * 50 + ["A4C"] * 50
    
    visualize_latent_space(
        latents, colors=colors,
        method="tsne",
        save_path="test_latent.png"
    )
    print("Saved test_latent.png")
