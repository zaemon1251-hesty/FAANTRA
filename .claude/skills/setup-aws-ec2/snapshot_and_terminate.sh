#!/bin/bash
# ローカルで実行するスクリプト
# インスタンスが停止したらスナップショットを作成してインスタンスを削除する

set -e

INSTANCE_ID="${1:-$(source ~/.aws_faantra_instance_info.sh 2>/dev/null && echo $FAANTRA_INSTANCE_ID)}"
REGION="${2:-ap-northeast-1}"
DESCRIPTION="${3:-faantra-frames-and-checkpoint}"

if [ -z "$INSTANCE_ID" ]; then
    echo "Usage: $0 <instance-id> [region] [snapshot-description]"
    exit 1
fi

echo "========================================="
echo "FAANTRA: Snapshot & Terminate"
echo "========================================="
echo "Instance: $INSTANCE_ID"
echo "Region:   $REGION"
echo ""
echo "Monitoring instance state every 5 minutes..."
echo "(Pipeline runs training then stops the instance automatically)"
echo ""

# インスタンスが stopped になるまで待つ
while true; do
    STATE=$(aws ec2 describe-instances \
        --instance-ids "$INSTANCE_ID" \
        --region "$REGION" \
        --query 'Reservations[0].Instances[0].State.Name' \
        --output text)

    TIMESTAMP=$(date '+%Y-%m-%d %H:%M:%S')
    echo "[$TIMESTAMP] Instance state: $STATE"

    if [ "$STATE" = "stopped" ]; then
        echo ""
        echo "✓ Instance stopped. Starting snapshot process..."
        break
    elif [ "$STATE" = "terminated" ]; then
        echo "Instance already terminated. Exiting."
        exit 0
    fi

    sleep 300  # 5分ごとに確認
done

# EBSボリュームIDを取得
VOLUME_ID=$(aws ec2 describe-instances \
    --instance-ids "$INSTANCE_ID" \
    --region "$REGION" \
    --query 'Reservations[0].Instances[0].BlockDeviceMappings[0].Ebs.VolumeId' \
    --output text)

echo "Volume ID: $VOLUME_ID"

# スナップショット作成
echo "Creating snapshot..."
SNAPSHOT_ID=$(aws ec2 create-snapshot \
    --volume-id "$VOLUME_ID" \
    --description "$DESCRIPTION" \
    --tag-specifications "ResourceType=snapshot,Tags=[{Key=Name,Value=faantra-snapshot},{Key=Project,Value=faantra}]" \
    --region "$REGION" \
    --query 'SnapshotId' \
    --output text)

echo "Snapshot ID: $SNAPSHOT_ID"
echo "Waiting for snapshot to complete (may take 10-30 minutes)..."

# スナップショット完了まで待機
while true; do
    SNAP_STATE=$(aws ec2 describe-snapshots \
        --snapshot-ids "$SNAPSHOT_ID" \
        --region "$REGION" \
        --query 'Snapshots[0].{State:State,Progress:Progress}' \
        --output text)

    TIMESTAMP=$(date '+%Y-%m-%d %H:%M:%S')
    echo "[$TIMESTAMP] Snapshot: $SNAP_STATE"

    if echo "$SNAP_STATE" | grep -q "completed"; then
        echo ""
        echo "✓ Snapshot completed!"
        break
    fi

    sleep 60
done

# インスタンス削除
echo ""
echo "Terminating instance $INSTANCE_ID..."
aws ec2 terminate-instances \
    --instance-ids "$INSTANCE_ID" \
    --region "$REGION"

echo ""
echo "========================================="
echo "Done!"
echo "========================================="
echo ""
echo "Snapshot ID: $SNAPSHOT_ID"
echo "  (保存済み。次回復元時は以下で新しいEBSを作成)"
echo ""
echo "復元コマンド:"
echo "  aws ec2 create-volume \\"
echo "    --snapshot-id $SNAPSHOT_ID \\"
echo "    --availability-zone ap-northeast-1a \\"
echo "    --volume-type gp3 \\"
echo "    --region $REGION"
echo ""
echo "月額コスト: 約\$$(aws ec2 describe-snapshots --snapshot-ids $SNAPSHOT_ID --region $REGION --query 'Snapshots[0].VolumeSize' --output text | awk '{printf "%.1f", $1 * 0.05}')/月 (スナップショット保管料)"
