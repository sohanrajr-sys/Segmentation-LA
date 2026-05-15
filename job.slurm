#!/bin/bash
#SBATCH --job-name=la_seg_diffusion
#SBATCH --output=slurm-%j.out
#SBATCH --error=slurm-%j.err
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=00:15:00
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=sohanrajr@tamu.edu

set -euo pipefail
echo "Starting job $SLURM_JOB_ID on $(hostname)"
echo "Node list: $SLURM_NODELIST"

############################
### PATHS YOU MUST SET   ###
############################

PROJECT_DIR=$SCRATCH/Segmentation-LA/Segmentation-LA
DATASET_DIR=$SCRATCH/Segmentation-LA/Segmentation-LA/CAMUS_public
CHECKPOINT_ROOT=$SCRATCH/Segmentation-LA/Segmentation-LA/checkpoints

# Your NEW .venv path
VENV_PATH=$PROJECT_DIR/.venv

############################
### CHECK ENVIRONMENT     ###
############################

if [ ! -f "$VENV_PATH/bin/activate" ]; then
  echo "ERROR: .venv not found at $VENV_PATH"
  echo "You MUST create it on the login node first:"
  echo "  python3 -m venv .venv"
  echo "  source .venv/bin/activate"
  echo "  pip install -r requirements.txt"
  exit 1
fi

############################
### LOAD MODULES          ###
############################

module purge || true
module load CUDA/12.1 || module load cuda/12.1 || true

# Activate your venv
source "$VENV_PATH/bin/activate"
echo "Activated venv: $VENV_PATH"
echo "Python: $(which python) — $(python --version)"

# Verify torch works BEFORE running training
# Ensure torch cache is on scratch (faster and larger); set TORCH_HOME/XDG cache
export TORCH_HOME=/scratch/user/sohanrajr/.cache/torch
export XDG_CACHE_HOME=/scratch/user/sohanrajr/.cache
mkdir -p "$TORCH_HOME/hub/checkpoints"
chmod -R u+rwX "/scratch/user/sohanrajr/.cache" || true

# Look for pretrained convnext_small torchvision weight file and copy into TORCH cache if present
EXPECTED_WEIGHT_FILENAME="convnext_small_torchvision_imagenet1k_v1.pth"
ALT_LOCAL_NAME="convnext_small_local.pth"
echo "Looking for pretrained weights: $EXPECTED_WEIGHT_FILENAME or $ALT_LOCAL_NAME"

# Candidate locations to check
CANDIDATES=(
  "$TORCH_HOME/hub/checkpoints/$EXPECTED_WEIGHT_FILENAME"
  "$XDG_CACHE_HOME/torch/hub/checkpoints/$EXPECTED_WEIGHT_FILENAME"
  "$HOME/.cache/torch/hub/checkpoints/$EXPECTED_WEIGHT_FILENAME"
  "$PROJECT_DIR/$EXPECTED_WEIGHT_FILENAME"
  "$PROJECT_DIR/$ALT_LOCAL_NAME"
)

FOUND=""
TORCHVISION_BLOB_NAME="convnext_small-0c510722.pth"
for p in "${CANDIDATES[@]}"; do
  if [ -f "$p" ]; then
    FOUND="$p"
    echo "Found pretrained weights at: $p"
    break
  fi
done

if [ -n "$FOUND" ]; then
  DEST="$TORCH_HOME/hub/checkpoints/$EXPECTED_WEIGHT_FILENAME"
  # If found is local alternative (convnext_small_local.pth), still copy to the expected name
  if [ "$FOUND" != "$DEST" ]; then
    echo "Copying pretrained weights to $DEST"
    cp -v "$FOUND" "$DEST" || (echo "Failed to copy weights from $FOUND to $DEST" && exit 1)
    chmod u+rw "$DEST"
  else
    echo "Pretrained weights already in TORCH cache: $DEST"
  fi
  # Also ensure torchvision's expected basename exists (download uses this filename)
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
print("Torch version:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
EOF

############################
### PREP DIRECTORIES      ###
############################

JOB_CKPT_DIR=${CHECKPOINT_ROOT}/${SLURM_JOB_ID}
mkdir -p "$JOB_CKPT_DIR"
mkdir -p "$PROJECT_DIR/logs"

echo "Project dir: $PROJECT_DIR"
echo "Checkpoints: $JOB_CKPT_DIR"

cd "$PROJECT_DIR"

echo "Git commit: $(git rev-parse --short HEAD 2>/dev/null || echo 'N/A')"

############################
### TRAINING              ###
############################

echo "Starting training with diffusion enabled"
python -u -m training.train \
  --config configs/high_dice.yaml \
  --output_dir "$JOB_CKPT_DIR" \
  --model.diffusion.enabled false \
  --loss.diffusion.enabled false \
  2>&1 | tee "$PROJECT_DIR/logs/train_${SLURM_JOB_ID}.log"

############################
### CHECKPOINT SELECTION ###
############################

BEST_CKPT=""
BEST_CKPT=""
# First look in the job-specific checkpoint dir (preferred)
if [ -f "$JOB_CKPT_DIR/best_model.pt" ]; then
  BEST_CKPT="$JOB_CKPT_DIR/best_model.pt"
else
  BEST_CKPT=$(ls -t "$JOB_CKPT_DIR"/*.pt 2>/dev/null | head -n 1 || true)
fi

# Fallback: some runs save to the config-specific folder `checkpoints_high_dice`
ALT_CKPT_DIR="$PROJECT_DIR/checkpoints_high_dice"
if [ -z "$BEST_CKPT" ]; then
  if [ -f "$ALT_CKPT_DIR/best_model.pt" ]; then
    BEST_CKPT="$ALT_CKPT_DIR/best_model.pt"
  else
    BEST_CKPT=$(ls -t "$ALT_CKPT_DIR"/*.pt 2>/dev/null | head -n 1 || true)
  fi
fi

if [ -z "$BEST_CKPT" ]; then
  echo "No checkpoint found in $JOB_CKPT_DIR or $ALT_CKPT_DIR - aborting evaluation"
  exit 2
fi

echo "Using checkpoint: $BEST_CKPT"

############################
### EVALUATION (NO DIFF) ###
############################

EVAL_OUT_NO_DIFF="$PROJECT_DIR/logs/eval_no_diff_${SLURM_JOB_ID}"
mkdir -p "$EVAL_OUT_NO_DIFF"

echo "Evaluating without diffusion"
python -u -m evaluation.test \
  --checkpoint "$BEST_CKPT" \
  --config configs/high_dice.yaml \
  --dataset-root "$DATASET_DIR" \
  --no-diffusion \
  --tta \
  --output-dir "$EVAL_OUT_NO_DIFF" \
  2>&1 | tee "$EVAL_OUT_NO_DIFF/eval_no_diff.log"

############################
### EVALUATION (WITH DIFF) ###
############################

EVAL_OUT_WITH_DIFF="$PROJECT_DIR/logs/eval_with_diff_${SLURM_JOB_ID}"
mkdir -p "$EVAL_OUT_WITH_DIFF"



echo "Job $SLURM_JOB_ID complete"
echo "Logs: $PROJECT_DIR/logs/"
echo "Checkpoint dir: $JOB_CKPT_DIR"
