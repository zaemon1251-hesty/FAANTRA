#!/bin/bash
# FAANTRA Exp4: Temporal Architecture (ED-SGP-Mixer) トレーニング
# EC2インスタンス上で実行（setup_instance.sh 完了後）
#
# 変更点（Exp1bとの比較）:
#   temporal_arch: "none" → "ed_sgp_mixer"
#   T-DEEDの時系列モジュールを有効化（Transformerの前段に追加）
#   clip_len=128, pred_perc=0.25, obs_perc=[0.5] はExp1bと同じ

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/../../.." && pwd)"
cd "$PROJECT_DIR"

echo "========================================="
echo "FAANTRA Exp4: Temporal Architecture (ED-SGP-Mixer)"
echo "========================================="
echo "Project dir: $PROJECT_DIR"

source "$PROJECT_DIR/venv/bin/activate"

DATA_DIR="$PROJECT_DIR/data/soccernetballanticipation"
CONFIG_LOAD="$PROJECT_DIR/config/SoccerNetBall/EC2-Config-BAA-224p-exp4.json"
CONFIG_STORE="$PROJECT_DIR/config/SoccerNetBall/EC2-Config-BAA-224p-exp4-store.json"
MODEL_NAME="faantra_exp4_edsgp"

# ----------------------------------------
# Step 1: train/val フレーム確認（なければダウンロード）
# ----------------------------------------
echo ""
echo "[Step 1] Checking train/val frames..."

if [ -z "$SOCCERNET_PASSWORD" ]; then
    source ~/.bashrc_faantra 2>/dev/null || true
fi
if [ -z "$SOCCERNET_PASSWORD" ]; then
    echo "ERROR: SOCCERNET_PASSWORD is not set"
    echo "  Set it via: export SOCCERNET_PASSWORD=... or save to ~/.bashrc_faantra"
    exit 1
fi

for SPLIT in train valid; do
    if [ ! -d "$DATA_DIR/224p/$SPLIT" ] || [ -z "$(ls -A $DATA_DIR/224p/$SPLIT 2>/dev/null)" ]; then
        echo "  Downloading: $SPLIT"
        python3 "$PROJECT_DIR/setup_dataset_BAA.py" \
            --download-key "$SOCCERNET_PASSWORD" \
            --download-path "$DATA_DIR" \
            --frame-size 224p \
            --one-split "$SPLIT" \
            --delete-videos \
            --ignore-challenge \
            --cpus "$(nproc)"
    else
        echo "  OK: $SPLIT already exists"
    fi
done

echo "[Step 1] Frames ready."
df -h "$PROJECT_DIR"

# ----------------------------------------
# Step 2: store_mode=store でメタデータ生成
# Exp1b/Exp2 と同じ clip_len=128 なので既存storeを再利用できる場合あり
# temporal_arch の変更はstoreに影響しないため再生成は不要だが、
# MODEL_NAME が異なるので保険のため実行する
# ----------------------------------------
echo ""
echo "[Step 2] Generating dataset store (clip_len=128, temporal_arch=ed_sgp_mixer)..."

python3 - <<PYEOF
import json

load_path = "$CONFIG_LOAD"
store_path = "$CONFIG_STORE"

with open(load_path) as f:
    cfg = json.load(f)

cfg["store_mode"] = "store"

with open(store_path, "w") as f:
    json.dump(cfg, f, indent=4)

print(f"Store config written to {store_path}")
PYEOF

WANDB_MODE=disabled python3 "$PROJECT_DIR/main.py" "$CONFIG_STORE" "$MODEL_NAME" || true

echo "OK: Store complete"

# ----------------------------------------
# Step 3: トレーニング
# ----------------------------------------
echo ""
echo "[Step 3] Starting training (ED-SGP-Mixer)..."
echo "  Note: ED-SGP-Mixer adds temporal feature extraction before the Transformer."
echo "  This may increase GPU memory usage and training time."
echo "  Log: $PROJECT_DIR/exp4_training.log"

WANDB_MODE=disabled python3 "$PROJECT_DIR/main.py" "$CONFIG_LOAD" "$MODEL_NAME" \
    > "$PROJECT_DIR/exp4_training.log" 2>&1

echo "OK: Training complete!"
echo ""
echo "Checkpoint: $PROJECT_DIR/save/$MODEL_NAME/transformer/best_checkpoint.ckpt"
echo "Log:        $PROJECT_DIR/exp4_training.log"
