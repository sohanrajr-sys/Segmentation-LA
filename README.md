# Left Atrium Segmentation Pipeline

A complete, modular, production-ready deep learning pipeline for **Left Atrium (LA) segmentation** on the **CAMUS dataset** (echocardiography).

## 🎯 Features

- **ConvNeXt-UNet Architecture**: ImageNet pretrained ConvNeXt encoder with custom UNet decoder and attention gates
- **Contrastive Learning**: InfoNCE loss for A2C/A4C view alignment in latent space
- **Diffusion Refinement**: DDPM training with DDIM sampling for mask refinement
- **Comprehensive Augmentations**: Ultrasound-specific augmentations including speckle noise, intensity shifts, and shadows
- **Mixed Precision Training**: AMP support for faster training
- **Flexible Configuration**: YAML-based config system
- **Experiment Tracking**: WandB and TensorBoard support
- **Production-Ready**: Checkpointing, early stopping, gradient clipping, logging

## 📁 Project Structure

```
Segmentation-LA/
├── configs/
│   ├── __init__.py          # Config loading utilities
│   └── default.yaml          # Default configuration
├── data/
│   ├── __init__.py          # Data module exports
│   ├── augmentations.py     # Ultrasound augmentations
│   ├── dataloader.py        # DataLoader utilities
│   └── dataset.py           # CAMUS dataset classes
├── models/
│   ├── __init__.py          # Model exports
│   ├── contrastive_loss.py  # InfoNCE contrastive loss
│   ├── convnext_unet.py     # ConvNeXt encoder + UNet decoder
│   ├── diffusion_refiner.py # DDPM/DDIM diffusion model
│   ├── full_model.py        # Integrated LA segmentation model
│   └── latent_encoder.py    # Latent space encoder
├── training/
│   ├── __init__.py          # Training module exports
│   ├── augmentations.py     # Re-export from data
│   ├── losses.py            # Loss functions (Dice, BCE, Focal, Boundary)
│   └── train.py             # Training loop with Trainer class
├── evaluation/
│   ├── __init__.py          # Evaluation exports
│   └── evaluate.py          # Evaluation with metrics & visualization
├── utils/
│   ├── __init__.py          # Utils exports
│   ├── metrics.py           # Dice, IoU, HD95, Boundary F1
│   └── visualization.py     # Plotting and visualization
├── scripts/
│   ├── train_refiner.py     # Standalone diffusion refiner training
│   └── download_convnext_small.py  # Pretrained weight download helper
├── analyze_results.py       # Results analysis and comparison
├── compare_train_test.py    # Train/test distribution comparison
├── debug_dataset.py         # Dataset debugging utilities
├── diagnose.py              # Pipeline diagnostics
├── job.slurm                # SLURM job: full training + eval (HPC)
├── job_refiner.slurm        # SLURM job: refiner-only training (HPC)
├── README.md                # This file
└── requirements.txt         # Python dependencies
```

## 🛠️ Installation

### 1. Clone the repository

```bash
git clone https://github.com/sohanrajr-sys/Segmentation-LA.git
cd Segmentation-LA
```

### 2. Create a virtual environment

```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Download the CAMUS dataset

Download from: https://www.creatis.insa-lyon.fr/Challenge/camus/

Extract to a directory (e.g., `/path/to/CAMUS_public/`).

## 🚀 Quick Start

### Training

```bash
# Train with default configuration
python -m training.train --config configs/default.yaml

# Train with custom data path
python -m training.train --config configs/default.yaml \
    --data.root /path/to/CAMUS_public

# Train with GPU
python -m training.train --config configs/default.yaml \
    --training.device cuda

# Train with mixed precision
python -m training.train --config configs/default.yaml \
    --training.mixed_precision true
```

### Evaluation

```bash
# Evaluate a trained model
python -m evaluation.evaluate \
    --checkpoint outputs/experiment/checkpoints/best_model.pth \
    --config configs/default.yaml \
    --data.root /path/to/CAMUS_public \
    --output evaluation_results/
```

### Using the Model in Python

```python
import torch
from configs import load_config
from models import LASegmentationModel
from data import get_dataloaders

# Load configuration
config = load_config("configs/default.yaml")

# Create model
model = LASegmentationModel(config)
model = model.to("cuda")

# Load checkpoint
checkpoint = torch.load("outputs/experiment/checkpoints/best_model.pth")
model.load_state_dict(checkpoint["model_state_dict"])

# Get data loaders
train_loader, val_loader, test_loader = get_dataloaders(config)

# Inference
model.eval()
with torch.no_grad():
    for batch in test_loader:
        images = batch["image"].to("cuda")
        predictions = model.predict(images)
        # predictions["segmentation"]: (B, 1, H, W)
        # predictions["latent"]: (B, D)
```

## ⚙️ Configuration

All hyperparameters are controlled via YAML configuration files. See `configs/default.yaml` for all available options.

### Key Configuration Options

```yaml
# Dataset
dataset:
  root: "/path/to/CAMUS_public"
  views: ["A2C", "A4C"]
  phases: ["ED", "ES"]
  target_class: 1  # Left Atrium

# Image settings
image:
  height: 256
  width: 256
  channels: 1

# Model architecture
model:
  encoder:
    backbone: "convnext_small"  # convnext_tiny, convnext_small, convnext_base
    pretrained: true
  decoder:
    channels: [256, 128, 64, 32]
    use_attention: true
  latent:
    dim: 128
    normalize: true
  diffusion:
    enabled: true
    timesteps: 1000
    sampling_steps: 50

# Loss weights
loss:
  segmentation:
    dice_weight: 1.0
    bce_weight: 0.5
    focal_weight: 0.5
    boundary_weight: 0.2
  contrastive:
    weight: 0.1
    temperature: 0.07
  diffusion:
    weight: 0.1

# Training
training:
  epochs: 100
  batch_size: 8
  learning_rate: 1.0e-4
  optimizer: "adamw"
  scheduler: "cosine"
  mixed_precision: true
  gradient_clip: 1.0
  early_stopping:
    patience: 20
    min_delta: 0.001
```

## 📊 Metrics

The pipeline computes the following metrics:

| Metric | Description |
|--------|-------------|
| **Dice Score** | Overlap coefficient between prediction and ground truth |
| **IoU (Jaccard)** | Intersection over Union |
| **HD95** | 95th percentile Hausdorff Distance |
| **Boundary F1** | F1 score for boundary accuracy |

## 🏗️ Model Architecture

### ConvNeXt-UNet

```
Input Image (1, H, W)
        ↓
┌─────────────────────────────────────┐
│     ConvNeXt Encoder (Pretrained)   │
│  ┌─────┐ ┌─────┐ ┌─────┐ ┌─────┐   │
│  │ S1  │→│ S2  │→│ S3  │→│ S4  │   │
│  └──┬──┘ └──┬──┘ └──┬──┘ └──┬──┘   │
│     │       │       │       │       │
└─────┼───────┼───────┼───────┼───────┘
      │       │       │       ↓
      │       │       │   ┌───────┐
      │       │       └──→│ D1+Att│
      │       │           └───┬───┘
      │       │               ↓
      │       │           ┌───────┐
      │       └──────────→│ D2+Att│
      │                   └───┬───┘
      │                       ↓
      │                   ┌───────┐
      └──────────────────→│ D3+Att│
                          └───┬───┘
                              ↓
                         ┌────────┐
                         │ Output │ (1, H, W)
                         └────────┘
```

### Latent Space + Contrastive Learning

The latent encoder projects the bottleneck features to a normalized latent space. During training, A2C/A4C view pairs from the same patient are pulled together using InfoNCE loss.

### Diffusion Refinement

The diffusion refiner uses a conditional U-Net to iteratively denoise segmentation masks, improving boundary accuracy. DDPM is used for training, and DDIM enables fast sampling at inference.

## 📈 Experiment Tracking

### Weights & Biases

```bash
# Login to W&B
wandb login

# Enable W&B logging in config
training:
  logging:
    use_wandb: true
    wandb_project: "la-segmentation"
```

### TensorBoard

```bash
# Enable TensorBoard
training:
  logging:
    use_tensorboard: true

# View logs
tensorboard --logdir outputs/experiment/logs
```

## 🧪 Development

### Running Tests

```bash
# Test data loading
python -c "from data import CAMUSDataset; print('Data module OK')"

# Test model
python -c "from models import LASegmentationModel; print('Model module OK')"

# Test metrics
python utils/metrics.py

# Test visualization
python utils/visualization.py
```

### Code Style

This project follows PEP 8 style guidelines. Use the following tools:

```bash
# Format code
black .

# Check linting
flake8 .

# Type checking
mypy .
```

## 🖥️ HPC / SLURM Usage

For TAMU HPRC (Grace/Terra) or other SLURM clusters:

```bash
# Full training + evaluation pipeline
sbatch job.slurm

# Refiner-only training (resume from existing checkpoint)
sbatch job_refiner.slurm
```

Set `PROJECT_DIR`, `DATASET_DIR`, and `VENV_PATH` inside each script before submitting. Place `convnext_small_local.pth` in the project root if the cluster has no internet access — the job scripts will copy it into the Torch cache automatically.

## 📝 Citation

If you use this code in your research, please cite:

```bibtex
@software{la_segmentation_2026,
  title={Left Atrium Segmentation Pipeline},
  author={Sohan Raj Rajanna},
  year={2026},
  url={https://github.com/sohanrajr-sys/Segmentation-LA}
}
```

### Related Papers

- **ConvNeXt**: Liu et al., "A ConvNet for the 2020s", CVPR 2022
- **CAMUS Dataset**: Leclerc et al., "Deep Learning for Segmentation using an Open Large-Scale Dataset in 2D Echocardiography", IEEE TMI 2019
- **InfoNCE**: van den Oord et al., "Representation Learning with Contrastive Predictive Coding", 2018
- **DDPM**: Ho et al., "Denoising Diffusion Probabilistic Models", NeurIPS 2020
- **DDIM**: Song et al., "Denoising Diffusion Implicit Models", ICLR 2021

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📧 Contact

For questions or issues, please open an issue on GitHub or contact [sohanrajr@tamu.edu](mailto:sohanrajr@tamu.edu).
