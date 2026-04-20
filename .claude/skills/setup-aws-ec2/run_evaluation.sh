#!/bin/bash
# FAANTRA: 評価のみ実行するパイプライン
# EC2インスタンス上で実行（setup_instance.sh 完了後）

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/../../.." && pwd)"

echo "========================================="
echo "FAANTRA Evaluation Pipeline"
echo "========================================="
echo "Project dir: $PROJECT_DIR"

source "$PROJECT_DIR/venv/bin/activate"

if [ -z "$SOCCERNET_PASSWORD" ]; then
    echo "ERROR: SOCCERNET_PASSWORD is not set"
    exit 1
fi

DATA_DIR="$PROJECT_DIR/data/soccernetballanticipation"
CONFIG="$PROJECT_DIR/config/SoccerNetBall/EC2-Config-BAA-224p.json"
CHECKPOINT="$PROJECT_DIR/save/faantra_224pmodel/transformer/best_checkpoint.ckpt"

# ----------------------------------------
# Step 1: val + test フレームのみダウンロード
# ----------------------------------------
echo ""
echo "[Step 1] Downloading val + test splits (224p)..."

for SPLIT in valid test; do
    echo ""
    echo "  Downloading: $SPLIT"
    python3 "$PROJECT_DIR/setup_dataset_BAA.py" \
        --download-key "$SOCCERNET_PASSWORD" \
        --download-path "$DATA_DIR" \
        --frame-size 224p \
        --one-split "$SPLIT" \
        --delete-videos \
        --ignore-challenge \
        --cpus "$(nproc)"
    echo "  ✓ $SPLIT done"
done

echo ""
echo "[Step 1] Dataset ready. Disk usage:"
df -h "$PROJECT_DIR"

# ----------------------------------------
# Step 2: val 評価
# ----------------------------------------
echo ""
echo "[Step 2] Evaluating on val split..."

python3 "$PROJECT_DIR/test.py" \
    "$CONFIG" \
    "$CHECKPOINT" \
    faantra_224p_eval \
    -s val \
    2>&1 | tee "$PROJECT_DIR/eval_val.log"

echo "✓ Val evaluation complete → eval_val.log"

# ----------------------------------------
# Step 3: test 評価
# ----------------------------------------
echo ""
echo "[Step 3] Evaluating on test split..."

python3 "$PROJECT_DIR/test.py" \
    "$CONFIG" \
    "$CHECKPOINT" \
    faantra_224p_eval \
    -s test \
    2>&1 | tee "$PROJECT_DIR/eval_test.log"

echo "✓ Test evaluation complete → eval_test.log"

echo ""
echo "========================================="
echo "Evaluation complete!"
echo "========================================="
echo ""
echo "Results:"
echo "  Val:  $PROJECT_DIR/eval_val.log"
echo "  Test: $PROJECT_DIR/eval_test.log"
