#!/bin/bash
# FAANTRA: Challenge split 推論 + 提出用zip生成
# EC2インスタンス上で実行（setup_instance.sh 完了後）
#
# 使い方:
#   export SOCCERNET_PASSWORD=your_nda_key
#   bash .claude/skills/setup-aws-ec2/run_challenge.sh

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/../../.." && pwd)"

echo "========================================="
echo "FAANTRA Challenge Submission Pipeline"
echo "========================================="
echo "Project dir: $PROJECT_DIR"

source "$PROJECT_DIR/venv/bin/activate"

if [ -z "$SOCCERNET_PASSWORD" ]; then
    echo "ERROR: SOCCERNET_PASSWORD is not set"
    echo "  export SOCCERNET_PASSWORD=your_nda_key"
    exit 1
fi

DATA_DIR="$PROJECT_DIR/data/soccernetballanticipation"
CONFIG="$PROJECT_DIR/config/SoccerNetBall/EC2-Config-BAA-224p.json"
CHECKPOINT="$PROJECT_DIR/save/faantra_224pmodel/transformer/best_checkpoint.ckpt"
PREDS_DIR="$PROJECT_DIR/save/faantra_224pmodel/transformer/preds/challenge"
SUBMISSION_ZIP="$PROJECT_DIR/challenge_submission.zip"

# ----------------------------------------
# Step 1: challenge フレームのダウンロード
# ----------------------------------------
echo ""
echo "[Step 1] Downloading challenge split (224p, ~27GB)..."

python3 "$PROJECT_DIR/setup_dataset_BAA.py" \
    --download-key "$SOCCERNET_PASSWORD" \
    --download-path "$DATA_DIR" \
    --frame-size 224p \
    --one-split challenge \
    --delete-videos \
    --cpus "$(nproc)"

echo "✓ Challenge frames ready"
echo "  Disk usage: $(du -sh "$DATA_DIR/224p/challenge" 2>/dev/null | cut -f1)"

# ----------------------------------------
# Step 2: 推論（challenge split）
# ----------------------------------------
echo ""
echo "[Step 2] Running inference on challenge split..."

WANDB_MODE=disabled python3 "$PROJECT_DIR/test.py" \
    "$CONFIG" \
    "$CHECKPOINT" \
    faantra_224p_challenge \
    -s challenge \
    2>&1 | tee "$PROJECT_DIR/challenge_inference.log"

echo "✓ Inference complete → challenge_inference.log"

# ----------------------------------------
# Step 3: 提出用zip生成
# ----------------------------------------
echo ""
echo "[Step 3] Creating submission zip..."

if [ ! -d "$PREDS_DIR" ]; then
    echo "ERROR: Prediction directory not found: $PREDS_DIR"
    echo "  Inference may have failed. Check challenge_inference.log"
    exit 1
fi

cd "$PREDS_DIR"
zip -r "$SUBMISSION_ZIP" .
cd "$PROJECT_DIR"

echo "✓ Submission zip created: $SUBMISSION_ZIP"
echo "  Size: $(du -sh "$SUBMISSION_ZIP" | cut -f1)"

echo ""
echo "========================================="
echo "Done! Next steps:"
echo "========================================="
echo ""
echo "1. ローカルにダウンロード:"
echo "   scp -i ~/.ssh/faantra-training-key.pem \\"
echo "     ubuntu@\$EC2_IP:$SUBMISSION_ZIP \\"
echo "     ~/Downloads/challenge_submission.zip"
echo ""
echo "2. Codabenchにアップロード:"
echo "   Challenge set: https://www.codabench.org/competitions/10867/"
echo "   Test set:      https://www.codabench.org/competitions/10861/"
echo ""
