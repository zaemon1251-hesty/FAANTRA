#!/bin/bash
# EC2学習 watchdog: GPUがアイドルになったら自動でダウンロード & terminate
#
# 使い方（ローカルで実行）:
#   bash .claude/skills/setup-aws-ec2/watchdog.sh [instance-id] [region] [key-file]
#
# または ~/.aws_faantra_instance_info.sh が存在する場合は引数不要:
#   bash .claude/skills/setup-aws-ec2/watchdog.sh

set -e

source ~/.aws_faantra_instance_info.sh 2>/dev/null || true

INSTANCE_ID="${1:-$FAANTRA_INSTANCE_ID}"
REGION="${2:-${FAANTRA_REGION:-ap-northeast-1}}"
KEY_FILE="${3:-${FAANTRA_KEY_FILE:-~/.ssh/faantra-training-key.pem}}"

# アイドル判定: GPU使用率がこの値以下をN回連続で検出したら終了とみなす
IDLE_THRESHOLD_PCT=5       # GPU使用率 (%)
IDLE_COUNT_LIMIT=3         # 連続アイドル検出回数 (×CHECK_INTERVAL_MIN 分)
CHECK_INTERVAL_MIN=5       # チェック間隔 (分)

if [ -z "$INSTANCE_ID" ]; then
    echo "Usage: $0 <instance-id> [region] [key-file]"
    exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOG_FILE="$(cd "$SCRIPT_DIR/../../.." && pwd)/watchdog.log"

log() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$LOG_FILE"
}

get_instance_ip() {
    aws ec2 describe-instances \
        --instance-ids "$INSTANCE_ID" \
        --region "$REGION" \
        --query 'Reservations[0].Instances[0].PublicIpAddress' \
        --output text 2>/dev/null
}

get_gpu_util() {
    local ip="$1"
    ssh -i "$KEY_FILE" -o StrictHostKeyChecking=no -o ConnectTimeout=10 ubuntu@"$ip" \
        "nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits 2>/dev/null" 2>/dev/null \
        || echo "999"   # SSH失敗時は「ビジー」とみなしてスキップ
}

# run_exp*.sh / main.py / setup_dataset_BAA.py のいずれかが動いていれば "busy"
is_training_process_running() {
    local ip="$1"
    ssh -i "$KEY_FILE" -o StrictHostKeyChecking=no -o ConnectTimeout=10 ubuntu@"$ip" \
        "pgrep -f 'run_exp|main\.py|setup_dataset' > /dev/null 2>&1 && echo yes || echo no" 2>/dev/null \
        || echo "yes"   # SSH失敗時はビジーとみなす
}

log "Watchdog 開始: instance=$INSTANCE_ID"
log "設定: GPU<${IDLE_THRESHOLD_PCT}% が ${IDLE_COUNT_LIMIT}回連続 → 自動terminate"
log "チェック間隔: ${CHECK_INTERVAL_MIN}分"
log "ログ: $LOG_FILE"

idle_count=0

while true; do
    # インスタンス状態確認
    STATE=$(aws ec2 describe-instances \
        --instance-ids "$INSTANCE_ID" \
        --region "$REGION" \
        --query 'Reservations[0].Instances[0].State.Name' \
        --output text 2>/dev/null)

    if [ "$STATE" != "running" ]; then
        log "インスタンスが running でない (state=$STATE)。Watchdog 終了。"
        exit 0
    fi

    INSTANCE_IP=$(get_instance_ip)
    GPU_UTIL=$(get_gpu_util "$INSTANCE_IP")

    PROC_RUNNING=$(is_training_process_running "$INSTANCE_IP")

    if [ "$GPU_UTIL" = "999" ]; then
        log "SSH接続失敗 (IP=$INSTANCE_IP)。スキップ。"
        idle_count=0
    elif [ "$PROC_RUNNING" = "yes" ]; then
        # プロセスが動いている間はGPU使用率に関わらずアイドルカウントしない
        # (ダウンロード・store生成はGPU=0%だが正常稼働中)
        log "プロセス実行中 (GPU=${GPU_UTIL}%) → 待機"
        idle_count=0
    elif [ "$GPU_UTIL" -le "$IDLE_THRESHOLD_PCT" ]; then
        # プロセスもなく GPU もアイドル → 終了とみなしてカウント
        idle_count=$((idle_count + 1))
        log "プロセスなし + GPU アイドル: ${GPU_UTIL}% (${idle_count}/${IDLE_COUNT_LIMIT}回)"

        if [ "$idle_count" -ge "$IDLE_COUNT_LIMIT" ]; then
            log "アイドル ${IDLE_COUNT_LIMIT}回連続 → 学習終了とみなしてダウンロード & terminate"
            bash "$SCRIPT_DIR/download_and_terminate.sh" "$INSTANCE_ID" "$REGION" "$KEY_FILE"
            log "Watchdog 完了。"
            exit 0
        fi
    else
        if [ "$idle_count" -gt 0 ]; then
            log "GPU 復帰: ${GPU_UTIL}% → アイドルカウンタリセット"
        else
            log "GPU 使用中: ${GPU_UTIL}%"
        fi
        idle_count=0
    fi

    sleep $((CHECK_INTERVAL_MIN * 60))
done
