#!/bin/bash
# ローカルで実行: チェックポイント・ログをダウンロードしてインスタンスを削除する

set -e

source ~/.aws_faantra_instance_info.sh 2>/dev/null || true

INSTANCE_ID="${1:-$FAANTRA_INSTANCE_ID}"
REGION="${2:-${FAANTRA_REGION:-ap-northeast-1}}"
KEY_FILE="${3:-${FAANTRA_KEY_FILE:-~/.ssh/faantra-training-key.pem}}"
LOCAL_SAVE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)/save"

if [ -z "$INSTANCE_ID" ]; then
    echo "Usage: $0 <instance-id> [region] [key-file]"
    exit 1
fi

# インスタンスのIPを取得
INSTANCE_IP=$(aws ec2 describe-instances \
    --instance-ids "$INSTANCE_ID" \
    --region "$REGION" \
    --query 'Reservations[0].Instances[0].PublicIpAddress' \
    --output text)

echo "========================================="
echo "FAANTRA: Download & Terminate"
echo "========================================="
echo "Instance: $INSTANCE_ID ($INSTANCE_IP)"
echo "Local save dir: $LOCAL_SAVE_DIR"
echo ""

# チェックポイントをダウンロード
echo "[1/3] Downloading checkpoints and training log..."
mkdir -p "$LOCAL_SAVE_DIR"
rsync -avz --progress \
    -e "ssh -i $KEY_FILE -o StrictHostKeyChecking=no" \
    ubuntu@${INSTANCE_IP}:~/faantra/save/ \
    "$LOCAL_SAVE_DIR/"

# *.log をすべてダウンロード（実験ごとにファイル名が異なるため）
echo ""
echo "[2/3] Downloading training logs (*.log)..."
ssh -i "$KEY_FILE" -o StrictHostKeyChecking=no ubuntu@${INSTANCE_IP} \
    "ls ~/faantra/*.log 2>/dev/null || echo '(no log files found)'"
rsync -avz --progress \
    -e "ssh -i $KEY_FILE -o StrictHostKeyChecking=no" \
    --include="*.log" --exclude="*" \
    ubuntu@${INSTANCE_IP}:~/faantra/ \
    "$LOCAL_SAVE_DIR/" 2>/dev/null \
    && echo "✓ logs saved to $LOCAL_SAVE_DIR/" \
    || echo "⚠ no log files found (training may not have completed)"

# インスタンス削除
echo ""
echo "[3/3] Terminating instance $INSTANCE_ID..."
aws ec2 terminate-instances \
    --instance-ids "$INSTANCE_ID" \
    --region "$REGION" \
    --query 'TerminatingInstances[0].CurrentState.Name' \
    --output text

echo ""
echo "========================================="
echo "Done!"
echo "========================================="
echo ""
echo "Results saved to: $LOCAL_SAVE_DIR/"
echo "  best_checkpoint.ckpt  ← 推論・評価に使う"
echo "  training.log          ← mAP等の学習ログ"
