#!/bin/bash
#SBATCH --job-name=la_refiner
#SBATCH --output=logs/la_refiner_%j.out
#SBATCH --error=logs/la_refiner_%j.err
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=00:15:00

set -euo pipefail
echo "Starting refiner job $SLURM_JOB_ID on $(hostname)"

############################
### PATHS / USER EDITS    ###
############################

# Project layout (match main job.slurm)
PROJECT_DIR=$SCRATCH/Segmentation-LA/Segmentation-LA
DATASET_DIR=$SCRATCH/Segmentation-LA/Segmentation-LA/CAMUS_public
CHECKPOINT_ROOT=$SCRATCH/Segmentation-LA/Segmentation-LA/checkpoints_refiner

# Default resume checkpoint (can be overridden below or by editing file)
RESUME_CHECKPOINT="/scratch/user/sohanrajr/Segmentation-LA/Segmentation-LA/checkpoints_high_dice/best_model.pt"
CONFIG_FILE="configs/high_dice.yaml"

# Virtualenv path (edit if different)
VENV_PATH=$PROJECT_DIR/.venv

############################
### ENVIRONMENT SETUP     ###
############################

if [ ! -f "$VENV_PATH/bin/activate" ]; then
  echo "ERROR: .venv not found at $VENV_PATH"
  echo "Create it on the login node first and install requirements:" 
  echo "  python3 -m venv $VENV_PATH"
  echo "  source $VENV_PATH/bin/activate && pip install -r requirements.txt"
  exit 1
fi

module purge || true
module load CUDA/12.1 || module load cuda/12.1 || true

# Activate venv
source "$VENV_PATH/bin/activate"
echo "Activated venv: $VENV_PATH"
echo "Python: $(which python) — $(python --version)"

# Set torch cache to scratch (match job.slurm)
export TORCH_HOME=/scratch/user/sohanrajr/.cache/torch
export XDG_CACHE_HOME=/scratch/user/sohanrajr/.cache
mkdir -p "$TORCH_HOME/hub/checkpoints"
chmod -R u+rwX "/scratch/user/sohanrajr/.cache" || true

# Look for pretrained convnext_small torchvision weight file and copy into TORCH cache if present
EXPECTED_WEIGHT_FILENAME="convnext_small_torchvision_imagenet1k_v1.pth"
echo "Looking for pretrained weights: $EXPECTED_WEIGHT_FILENAME"

# Candidate locations to check
CANDIDATES=(
  "$TORCH_HOME/hub/checkpoints/$EXPECTED_WEIGHT_FILENAME"
  "$XDG_CACHE_HOME/torch/hub/checkpoints/$EXPECTED_WEIGHT_FILENAME"
  "$HOME/.cache/torch/hub/checkpoints/$EXPECTED_WEIGHT_FILENAME"
  "$PROJECT_DIR/$EXPECTED_WEIGHT_FILENAME"
)

FOUND=""
for p in "${CANDIDATES[@]}"; do
  if [ -f "$p" ]; then
    FOUND="$p"
    echo "Found pretrained weights at: $p"
    break
  fi
done

if [ -n "$FOUND" ]; then
  # Copy into canonical TORCH_HOME/hub/checkpoints if not already there
  DEST="$TORCH_HOME/hub/checkpoints/$EXPECTED_WEIGHT_FILENAME"
  if [ "$FOUND" != "$DEST" ]; then
    echo "Copying pretrained weights to $DEST"
    cp -v "$FOUND" "$DEST" || (echo "Failed to copy weights from $FOUND to $DEST" && exit 1)
    chmod u+rw "$DEST"
  else
    echo "Pretrained weights already in TORCH cache: $DEST"
  fi
  TORCHVISION_BLOB_NAME="convnext_small-0c510722.pth"
  DEST2="$TORCH_HOME/hub/checkpoints/$TORCHVISION_BLOB_NAME"
  if [ ! -f "$DEST2" ]; then
    echo "Also copying to torchvision expected filename: $DEST2"
    cp -v "$FOUND" "$DEST2" || (echo "Failed to copy weights to $DEST2" && exit 1)
    chmod u+rw "$DEST2"
  else
    echo "Torchvision expected blob already present: $DEST2"
  fi
else
  echo "Pretrained weights $EXPECTED_WEIGHT_FILENAME not found in common locations. Proceeding without copying."
fi

python - << 'EOF'
import torch
print('Torch version:', torch.__version__)
print('CUDA available:', torch.cuda.is_available())
EOF

############################
### PREP DIRECTORIES      ###
############################

JOB_CKPT_DIR=${CHECKPOINT_ROOT}/${SLURM_JOB_ID}
mkdir -p "$JOB_CKPT_DIR"
mkdir -p "$PROJECT_DIR/logs"

echo "Project dir: $PROJECT_DIR"
echo "Refiner checkpoints: $JOB_CKPT_DIR"

cd "$PROJECT_DIR"

echo "Git commit: $(git rev-parse --short HEAD 2>/dev/null || echo 'N/A')"

############################
### RESUME CHECKPOINT     ###
############################

# If the user left the placeholder, try to pick the best model from checkpoints_high_dice
if [ "$RESUME_CHECKPOINT" = "/scratch/user/sohanrajr/Segmentation-LA/Segmentation-LA/checkpoints_high_dice/best_model.pt" ] || [ -z "$RESUME_CHECKPOINT" ]; then
  ALT_CKPT_DIR="$PROJECT_DIR/checkpoints_high_dice"
  if [ -f "$ALT_CKPT_DIR/best_model.pt" ]; then
    RESUME_CHECKPOINT="$ALT_CKPT_DIR/best_model.pt"
  else
    RESUME_CHECKPOINT=$(ls -t "$ALT_CKPT_DIR"/*.pt 2>/dev/null | head -n 1 || true)
  fi
fi

if [ -z "$RESUME_CHECKPOINT" ]; then
  echo "No resume checkpoint found (set RESUME_CHECKPOINT in this file or place a checkpoint in $PROJECT_DIR/checkpoints_high_dice)."
  exit 2
fi

echo "Using resume checkpoint: $RESUME_CHECKPOINT"

############################
### RUN REFINE-ONLY TRAIN  ###
############################

LOG_FILE="$PROJECT_DIR/logs/train_refiner_${SLURM_JOB_ID}.log"

echo "Starting refiner-only training (logs -> $LOG_FILE)"
python -u scripts/train_refiner.py \
  --config "$CONFIG_FILE" \
  --resume "$RESUME_CHECKPOINT" \
  --checkpoint-dir "$JOB_CKPT_DIR" \
  --no-early-stopping \
  --dataset-root "$DATASET_DIR" \
  2>&1 | tee "$LOG_FILE"

echo "Refiner job complete. Logs: $LOG_FILE"
