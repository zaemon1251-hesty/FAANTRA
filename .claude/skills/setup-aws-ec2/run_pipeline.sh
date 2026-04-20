#!/bin/bash
# FAANTRA: Data download + preprocessing + training pipeline
# Run this from ~/faantra on the EC2 instance after setup_instance.sh

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/../../.." && pwd)"

echo "========================================="
echo "FAANTRA Pipeline"
echo "========================================="
echo "Project dir: $PROJECT_DIR"

# Activate venv
source "$PROJECT_DIR/venv/bin/activate"

# ----------------------------------------
# Step 1: Download and extract dataset
# ----------------------------------------
echo ""
echo "[Step 1] Downloading BAA dataset (224p, train+val+test)..."
echo "  Using SOCCERNET_PASSWORD from environment"

if [ -z "$SOCCERNET_PASSWORD" ]; then
    echo "ERROR: SOCCERNET_PASSWORD is not set"
    echo "  export SOCCERNET_PASSWORD=your_password"
    exit 1
fi

DATA_DIR="$PROJECT_DIR/data/soccernetballanticipation"

# Download splits sequentially to minimize peak disk usage
for SPLIT in train valid test; do
    echo ""
    echo "  Downloading and extracting: $SPLIT"
    python3 "$PROJECT_DIR/setup_dataset_BAA.py" \
        --download-key "$SOCCERNET_PASSWORD" \
        --download-path "$DATA_DIR" \
        --frame-size 224p \
        --one-split "$SPLIT" \
        --delete-videos \
        --ignore-challenge \
        --cpus "$(nproc)"
    echo "  ✓ $SPLIT done ($(du -sh "$DATA_DIR/224p/$SPLIT" 2>/dev/null | cut -f1) used)"
done

echo ""
echo "[Step 1] Dataset ready. Disk usage:"
df -h "$PROJECT_DIR"

# ----------------------------------------
# Step 2: Prepare dataset store (first run)
# ----------------------------------------
echo ""
echo "[Step 2] Preparing dataset store (store_mode=store)..."

CONFIG_STORE="$PROJECT_DIR/config/SoccerNetBall/EC2-Config-BAA-224p-store.json"
CONFIG_LOAD="$PROJECT_DIR/config/SoccerNetBall/EC2-Config-BAA-224p.json"

# Patch frame_dir and store_dir into the load config → create store config
python3 - <<PYEOF
import json, os

load_path = "$CONFIG_LOAD"
store_path = "$CONFIG_STORE"

with open(load_path) as f:
    cfg = json.load(f)

cfg["store_mode"] = "store"
cfg["frame_dir"] = "$DATA_DIR/224p"
cfg["save_dir"] = "$PROJECT_DIR/save"
cfg["store_dir"] = "$DATA_DIR/224p"

with open(store_path, "w") as f:
    json.dump(cfg, f, indent=4)

print(f"Store config written to {store_path}")
PYEOF

WANDB_MODE=disabled python3 "$PROJECT_DIR/main.py" "$CONFIG_STORE" faantra_224p || true
# NOTE: store_mode exits after storing, so non-zero exit is expected

echo "✓ Dataset store complete"

# ----------------------------------------
# Step 3: Training
# ----------------------------------------
echo ""
echo "[Step 3] Starting training (store_mode=load)..."
echo "  Logs will be written to training.log"

nohup env WANDB_MODE=disabled python3 "$PROJECT_DIR/main.py" "$CONFIG_LOAD" faantra_224p \
    > "$PROJECT_DIR/training.log" 2>&1 &
TRAIN_PID=$!

echo "  Training PID: $TRAIN_PID"
echo "  Monitor with: tail -f $PROJECT_DIR/training.log"
echo "  Monitor GPU:  watch -n 5 nvidia-smi"
echo ""
echo "  Training running in background."
echo "  Instance will NOT auto-stop. When training completes, stop manually:"
echo "    aws ec2 stop-instances --instance-ids \$FAANTRA_INSTANCE_ID --region \$FAANTRA_REGION"
echo ""

# Wait for training and auto-stop
wait $TRAIN_PID
TRAIN_EXIT=$?

if [ $TRAIN_EXIT -eq 0 ]; then
    echo "✓ Training complete!"
    echo ""
    echo "Checkpoints: $PROJECT_DIR/save/"
    echo "Training log: $PROJECT_DIR/training.log"
    echo ""
    echo "Stopping instance in 60 seconds... (Ctrl+C to cancel)"
    sleep 60
    INSTANCE_ID=$(curl -s http://169.254.169.254/latest/meta-data/instance-id)
    REGION=$(curl -s http://169.254.169.254/latest/meta-data/placement/region)
    aws ec2 stop-instances --instance-ids "$INSTANCE_ID" --region "$REGION"
else
    echo "ERROR: Training failed (exit code $TRAIN_EXIT)"
    echo "  Check logs: tail -100 $PROJECT_DIR/training.log"
    echo "  Instance kept running for debugging"
fi
