#!/bin/bash
# FAANTRA Exp3: Joint Training (BAA + BAS) トレーニング
# EC2インスタンス上で実行（setup_instance.sh 完了後）
#
# 変更点（Exp1bとの比較）:
#   use_jointtrain: true
#   BASデータ（soccernetball / spotting-ball-2024）を追加学習データとして使用
#   clip_len=128, pred_perc=0.25, obs_perc=[0.5] はExp1bと同じ
#
# ディスク要件:
#   BAA 224p (train+val): ~100GB
#   BAS 224p (train+val): ~100GB
#   合計 ~200GB + OS/コード/チェックポイント
#   インスタンス作成時に VOLUME_SIZE=300 以上を推奨:
#     VOLUME_SIZE=300 bash .claude/skills/setup-aws-ec2/create_gpu_instance.sh

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/../../.." && pwd)"
cd "$PROJECT_DIR"

echo "========================================="
echo "FAANTRA Exp3: Joint Training (BAA + BAS)"
echo "========================================="
echo "Project dir: $PROJECT_DIR"

source "$PROJECT_DIR/venv/bin/activate"

BAA_DATA_DIR="$PROJECT_DIR/data/soccernetballanticipation"
BAS_DATA_DIR="$PROJECT_DIR/data/soccernetball"
CONFIG_LOAD="$PROJECT_DIR/config/SoccerNetBall/EC2-Config-BAA-224p-exp3.json"
CONFIG_STORE="$PROJECT_DIR/config/SoccerNetBall/EC2-Config-BAA-224p-exp3-store.json"
MODEL_NAME="faantra_exp3_joint"

# ----------------------------------------
# Step 1: ディスク空き容量チェック
# ----------------------------------------
echo ""
echo "[Step 1] Disk space check..."
df -h "$PROJECT_DIR"
AVAILABLE_GB=$(df "$PROJECT_DIR" | awk 'NR==2 {print int($4 / 1024 / 1024)}')
if [ "$AVAILABLE_GB" -lt 150 ]; then
    echo "WARNING: Less than 150GB available (${AVAILABLE_GB}GB). May run out of disk."
    echo "  Recommended: Create instance with VOLUME_SIZE=300"
    echo "  Continuing anyway..."
fi

# ----------------------------------------
# Step 2: BAA train/val フレームのダウンロード
# ----------------------------------------
echo ""
echo "[Step 2] Checking BAA (soccernetballanticipation) train/val frames..."

if [ -z "$SOCCERNET_PASSWORD" ]; then
    source ~/.bashrc_faantra 2>/dev/null || true
fi
if [ -z "$SOCCERNET_PASSWORD" ]; then
    echo "ERROR: SOCCERNET_PASSWORD is not set"
    echo "  Set it via: export SOCCERNET_PASSWORD=... or save to ~/.bashrc_faantra"
    exit 1
fi

for SPLIT in train valid; do
    if [ ! -d "$BAA_DATA_DIR/224p/$SPLIT" ] || [ -z "$(ls -A $BAA_DATA_DIR/224p/$SPLIT 2>/dev/null)" ]; then
        echo "  Downloading BAA: $SPLIT"
        python3 "$PROJECT_DIR/setup_dataset_BAA.py" \
            --download-key "$SOCCERNET_PASSWORD" \
            --download-path "$BAA_DATA_DIR" \
            --frame-size 224p \
            --one-split "$SPLIT" \
            --delete-videos \
            --ignore-challenge \
            --cpus "$(nproc)"
    else
        echo "  OK: BAA $SPLIT already exists"
    fi
done

echo "[Step 2] BAA frames ready. Disk usage:"
df -h "$PROJECT_DIR"

# ----------------------------------------
# Step 3: BAS train/val フレームのダウンロード
# ----------------------------------------
echo ""
echo "[Step 3] Downloading BAS (spotting-ball-2024) train/val frames..."

for SPLIT in train valid; do
    BAS_SPLIT_DIR="$BAS_DATA_DIR/spotting-ball-2024"
    # BASのsplitはtrain/validではなくtrain/val (setup_dataset_BAS.pyが処理)
    if [ ! -d "$BAS_SPLIT_DIR" ] || [ -z "$(find $BAS_SPLIT_DIR -name 'frame*.jpg' 2>/dev/null | head -1)" ]; then
        echo "  Downloading BAS: $SPLIT"
        python3 "$PROJECT_DIR/setup_dataset_BAS.py" \
            --download-key "$SOCCERNET_PASSWORD" \
            --download-path "$BAS_DATA_DIR" \
            --frame-size 224p \
            --one-split "$SPLIT" \
            --delete-videos \
            --cpus "$(nproc)"
    else
        echo "  OK: BAS $SPLIT appears to exist"
    fi
done

echo "[Step 3] BAS frames ready. Disk usage:"
df -h "$PROJECT_DIR"

# ----------------------------------------
# Step 4: store_mode=store でメタデータ生成（BAA + BAS 両方）
# main.py が jointtrain ブロックを読んで BAS のstoreも自動生成する
# ----------------------------------------
echo ""
echo "[Step 4] Generating dataset store (BAA + BAS)..."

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
# Step 5: トレーニング
# ----------------------------------------
echo ""
echo "[Step 5] Starting joint training..."
echo "  Log: $PROJECT_DIR/exp3_training.log"

WANDB_MODE=disabled python3 "$PROJECT_DIR/main.py" "$CONFIG_LOAD" "$MODEL_NAME" \
    > "$PROJECT_DIR/exp3_training.log" 2>&1

echo "OK: Training complete!"
echo ""
echo "Checkpoint: $PROJECT_DIR/save/$MODEL_NAME/transformer/best_checkpoint.ckpt"
echo "Log:        $PROJECT_DIR/exp3_training.log"
